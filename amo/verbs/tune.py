"""tune <model> --candidate N --host H: bounded serving-knob search by successive halving.

Search space: config/knobs.yaml (PART B owns it) for the candidate's engine, else the small built-in default
below (and the record says which). Accepted knobs.yaml shapes:

    engines:
      vllm:
        max_num_seqs: [64, 128, 256]                # a list, or
        max_num_batched_tokens: {values: [4096, 8192]}

Every value combination (capped by --max-configs, deterministic order) becomes a variant of the candidate's
engine_kwargs. Round r runs each surviving variant once (one server start + one closed-loop probe of
duration base x 2^r at --concurrency), ranks by output tokens/s among variants whose probe had no failures and
met --ttft-p99-ms if given, and keeps the top half. Stops at one variant or --max-rounds. Each evaluation is a
fresh server start, so a variant costs roughly start-up + probe time; the dry run prints that estimate.

Writes runs/<batch>/<slug>/tune/<id>.json with every evaluation and the winner's engine_kwargs. The winner is a
proposal for `bench`; nothing here is a published number.
"""
from __future__ import annotations

import copy
import datetime as dt
import itertools
from pathlib import Path

import yaml

from .. import engines, execution, paths
from . import fail, out

BUILTIN = {
    "vllm": {"max_num_seqs": [64, 128, 256], "max_num_batched_tokens": [4096, 8192, 16384]},
    "sglang": {"max_running_requests": [64, 128, 256], "chunked_prefill_size": [4096, 8192]},
    "trtllm": {"max_batch_size": [64, 128, 256], "max_num_tokens": [4096, 8192]},
    "atom": {"max_num_seqs": [64, 128, 256], "max_num_batched_tokens": [4096, 8192]},
}


def register(sub):
    p = sub.add_parser("tune", help="successive-halving knob search for a candidate")
    p.add_argument("slug")
    p.add_argument("--candidate", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--base-duration", type=float, default=45.0, help="probe seconds in round 0 (doubles per round)")
    p.add_argument("--input-tokens", type=int, default=512)
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--max-configs", type=int, default=12)
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--ttft-p99-ms", type=float, default=None)
    p.add_argument("--startup-estimate-s", type=float, default=None, help="for the dry-run cost estimate")
    p.add_argument("--allow-users-box", action="store_true")
    p.set_defaults(fn=cmd_tune)


def search_space(engine: str, knobs_path: Path | None = None) -> tuple[dict[str, list], str]:
    """Tunable knobs for an engine: config/knobs.yaml entries with explicit values, MINUS anything that changes
    numerics (`requires_quality_gate`: kv dtype, quantization; those are candidate-level choices behind the
    quality gate) and anything without a verified flag in amo/engines.py (never silently dropped later)."""
    knobs_path = knobs_path or paths.config_dir() / "knobs.yaml"
    table = engines.TABLES.get(engine, {})
    if knobs_path.exists():
        data = yaml.safe_load(knobs_path.read_text()) or {}
        sect = (data.get("engines") or data).get(engine)
        if sect:
            space, skipped = {}, []
            for k, v in sect.items():
                meta = v if isinstance(v, dict) else {}
                vals = meta.get("values") if meta else v
                if not (isinstance(vals, list) and vals):
                    continue
                if meta.get("requires_quality_gate"):
                    skipped.append(f"{k} (changes numerics)")
                    continue
                if k not in table:
                    skipped.append(f"{k} (no verified flag)")
                    continue
                space[k] = [x for x in vals if x is not None]
            if space:
                return space, f"{knobs_path}" + (f"; skipped: {', '.join(skipped)}" if skipped else "")
    return BUILTIN[engine], "built-in default (config/knobs.yaml absent or has no entry for this engine)"


def variants(base: dict, space: dict[str, list], max_configs: int) -> list[dict]:
    """One knob at a time around the candidate (knobs in config order), after two copies of the candidate itself:
    `-t0` and `-t0rep` measure the noise floor. Capped at max_configs, the cap stated by the caller."""
    def mk(kw, vid):
        v = copy.deepcopy(base)
        v["engine_kwargs"] = kw
        v["id"] = vid
        engines.kwarg_args(v["engine"], v["engine_kwargs"])   # fail now on an unknown knob, not mid-run
        return v
    out_ = [mk(dict(base["engine_kwargs"]), f"{base['id']}-t0"), mk(dict(base["engine_kwargs"]), f"{base['id']}-t0rep")]
    moe = bool((base.get("parallelism") or {}).get("ep"))
    # round-robin over knobs (first value of every knob, then the second, ...) so a small cap still touches
    # every knob instead of exhausting the first one; values the flag table rejects are skipped
    todo = {k: [x for x in vals if base["engine_kwargs"].get(k) != x] for k, vals in space.items()
            if moe or k not in ("enable_eplb", "eplb_config", "ep_num_redundant_experts")}
    i, depth = 1, max((len(v) for v in todo.values()), default=0)
    for d in range(depth):
        for k, vals in todo.items():
            if d >= len(vals) or len(out_) >= max_configs:
                continue
            try:
                out_.append(mk({**base["engine_kwargs"], k: vals[d]}, f"{base['id']}-t{i}"))
                i += 1
            except engines.CandidateError:
                if k not in engines.TABLES.get(base["engine"], {}):
                    raise                     # an unknown knob is a configuration error, not a value to skip
    return out_


def score(ev: dict, ttft_limit: float | None) -> float | None:
    pr = (ev.get("probe") or {})
    if not ev.get("ok") or pr.get("failures", 1) or not pr.get("requests"):
        return None
    if ttft_limit is not None and (pr.get("ttft_p99_ms") or 1e18) > ttft_limit:
        return None
    return pr.get("output_tok_per_s")


def plan_rounds(n: int, max_rounds: int) -> list[int]:
    rounds, k = [], n
    for _ in range(max_rounds):
        rounds.append(k)
        if k <= 1:
            break
        k = max(1, k // 2)
    return rounds


def cmd_tune(args) -> int:
    if not getattr(args, "batch", None):
        return fail(args, "--batch is required")
    slug = paths.slug(args.slug)
    cand = execution.load_candidate(args.batch, slug, args.candidate)
    host = execution.resolve_host(args.host)
    cand = execution.with_model_path(cand, args.batch, slug, host)
    space, source = search_space(cand["engine"])
    try:
        vs = variants(cand, space, args.max_configs)
    except engines.CandidateError as e:
        return fail(args, f"refused: {e}", rc=2)
    rounds = plan_rounds(len(vs), args.max_rounds)
    startup = args.startup_estimate_s
    if startup is None:
        lp = paths.model_dir(args.batch, slug) / "launch" / f"{cand['id']}.json"
        startup = ((paths.read_json(lp).get("phases_s") or {}).get("health_ok") if lp.exists() else None) or 120.0
    est_s = sum(k * (startup + args.base_duration * 2 ** r + 30) for r, k in enumerate(rounds))
    plan = {"variants": len(vs), "rounds": rounds, "space": space, "space_source": source,
            "estimated_gpu_minutes": round(est_s / 60, 1), "startup_estimate_s": startup}
    if not args.execute:
        print(f"# DRY RUN: tune {slug}/{cand['id']} on {host.name}: {len(vs)} variants, rounds {rounds}, "
              f"~{plan['estimated_gpu_minutes']} GPU-minutes (start-up {startup} s each). Space from {source}:")
        for k, v in space.items():
            print(f"#   {k}: {v}")
        return out(args, "dry run", plan) if args.json else 0
    env_rec = execution.env_record(host, cand["engine"])
    if env_rec is None or not env_rec.get("ok"):
        return fail(args, f"no working env for {cand['engine']} on {host.name}; run `env create` first", rc=2)
    t0_variant = next(v for v in vs if v["id"] == f"{cand['id']}-t0")
    evals, alive = [], vs
    for r, _ in enumerate(rounds):
        dur = args.base_duration * 2 ** r
        last_round = r + 1 >= len(rounds)
        # the probe gets longer each round, so a later round's absolute score is not comparable to round 0's
        # (seen for real: round 2's survivors all jumped by about the same amount over round 0, a probe-length
        # artifact, not the knob) -- re-measure the untuned candidate at the FINAL round's own duration too,
        # so the final gain is ever computed between same-duration numbers, never round 0 vs a later round
        eval_set = list(alive) + ([t0_variant] if last_round and r > 0 else [])
        scored = []
        for v in eval_set:
            rdir = execution.remote_out_dir(host, args.batch, slug, "tune", str(cand["id"]), f"r{r}-{v['id']}")
            spec = execution.probe_spec(v, host, env_rec, rdir, tag=f"{slug}-{v['id']}",
                                        probes=[{"concurrency": args.concurrency, "duration_s": dur,
                                                 "input_tokens": args.input_tokens, "output_tokens": args.output_tokens}])
            local = paths.model_dir(args.batch, slug) / "tune" / str(cand["id"]) / f"r{r}-{v['id']}"
            res = execution.run_probe(host, spec, local, timeout_s=1800 + dur * 2, allow_users_box=args.allow_users_box)
            rr = res["result"] or {}
            ev = {"round": r, "variant": v["id"], "engine_kwargs": v["engine_kwargs"], "ok": bool(rr.get("ok")),
                  "health_s": (rr.get("phases_s") or {}).get("health_ok"), "probe": (rr.get("probes") or [None])[0],
                  "error": rr.get("error")}
            ev["score"] = score(ev, args.ttft_p99_ms)
            evals.append(ev)
            scored.append((ev["score"], v))
        ranked = [v for s, v in sorted(((s, v) for s, v in scored if s is not None), key=lambda t: -t[0])]
        if not ranked:
            break
        if r == 0:
            # the candidate's own copy only serves the noise floor; it never competes past round 0
            ranked = [v for v in ranked if not v["id"].endswith("-t0rep")]
        if last_round and r > 0:
            ranked = [v for v in ranked if v["id"] != t0_variant["id"]]   # the final-round baseline re-run never competes
        alive = ranked[: max(1, len(ranked) // 2)] if r + 1 < len(rounds) else ranked[:1]
        if len(alive) == 1 and r + 1 >= len(rounds):
            break
    winner = alive[0] if evals and any(e["score"] is not None for e in evals) else None
    r0 = {e["variant"]: e["score"] for e in evals if e["round"] == 0}
    a, b = r0.get(f"{cand['id']}-t0"), r0.get(f"{cand['id']}-t0rep")
    noise = abs(a - b) / ((a + b) / 2) if a and b else None
    win_evals = [e for e in evals if winner and e["variant"] == winner["id"] and e["score"] is not None]
    # successive halving re-measures a surviving variant with a longer probe each round specifically to screen
    # out noise -- so the winner's gain must come from its LAST (longest, most-confirmed) round, never the best
    # of several noisy draws. That same final round also carries a fresh same-duration baseline re-run (added
    # above) when it isn't round 0, so the gain is never computed between two different probe lengths.
    final_round = max((e["round"] for e in win_evals), default=0)
    win_score = max((e["score"] for e in win_evals if e["round"] == final_round), default=None)
    base_final = max((e["score"] for e in evals if e["variant"] == f"{cand['id']}-t0" and e["round"] == final_round
                       and e["score"] is not None), default=None)
    base_score = base_final if base_final is not None else max(
        (e["score"] for e in evals if e["variant"] == f"{cand['id']}-t0" and e["score"]), default=None)
    gain = (win_score / base_score - 1) if (win_score and base_score) else None
    if winner and winner["id"] != f"{cand['id']}-t0" and (gain is None or noise is None or gain <= noise):
        decision = (f"kept the candidate's own settings: best variant {winner['id']} gained "
                    f"{'unknown' if gain is None else f'{gain:.1%}'}, not above the noise floor "
                    f"{'unknown' if noise is None else f'{noise:.1%}'}")
        winner = next(v for v in vs if v["id"] == f"{cand['id']}-t0")
    else:
        decision = "winner beats the candidate by more than the noise floor" if winner and winner["id"] != f"{cand['id']}-t0" else "the candidate's own settings won"
    rec = {"candidate_id": cand["id"], "host": host.name, "at": dt.datetime.now(dt.timezone.utc).isoformat(), **plan,
           "objective": "output tokens/s at fixed concurrency, zero failures" + (f", TTFT p99 <= {args.ttft_p99_ms} ms" if args.ttft_p99_ms else ""),
           "probe": {"concurrency": args.concurrency, "base_duration_s": args.base_duration,
                     "input_tokens": args.input_tokens, "output_tokens": args.output_tokens,
                     "note": "prompts are random words; input_tokens counts words, not tokenizer tokens"},
           "evaluations": evals, "noise_floor": noise, "gain_over_candidate": gain, "decision": decision if evals else None,
           "winner": ({"id": winner["id"], "engine_kwargs": winner["engine_kwargs"]} if winner else None)}
    paths.write_json(paths.model_dir(args.batch, slug) / "tune" / f"{cand['id']}.json", rec)
    line = (f"tune {slug}/{cand['id']}: {len(evals)} evaluations, winner " +
            (f"{winner['id']} {winner['engine_kwargs']}" if winner else "NONE (every variant failed or missed the limit)"))
    return out(args, line, rec, rc=0 if winner else 1)
