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
    knobs_path = knobs_path or paths.config_dir() / "knobs.yaml"
    if knobs_path.exists():
        data = yaml.safe_load(knobs_path.read_text()) or {}
        sect = (data.get("engines") or data).get(engine)
        if sect:
            space = {}
            for k, v in sect.items():
                vals = v.get("values") if isinstance(v, dict) else v
                if isinstance(vals, list) and vals:
                    space[k] = vals
            if space:
                return space, str(knobs_path)
    return BUILTIN[engine], "built-in default (config/knobs.yaml absent or has no entry for this engine)"


def variants(base: dict, space: dict[str, list], max_configs: int) -> list[dict]:
    keys = sorted(space)
    combos = list(itertools.product(*(space[k] for k in keys)))[:max_configs]
    out_ = []
    for i, combo in enumerate(combos):
        v = copy.deepcopy(base)
        v["engine_kwargs"] = {**base["engine_kwargs"], **dict(zip(keys, combo))}
        v["id"] = f"{base['id']}-t{i}"
        engines.kwarg_args(v["engine"], v["engine_kwargs"])   # fail now on an unknown knob, not mid-run
        out_.append(v)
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
    evals, alive = [], vs
    for r, _ in enumerate(rounds):
        dur = args.base_duration * 2 ** r
        scored = []
        for v in alive:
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
        alive = ranked[: max(1, len(ranked) // 2)] if r + 1 < len(rounds) else ranked[:1]
        if len(alive) == 1 and r + 1 >= len(rounds):
            break
    winner = alive[0] if evals and any(e["score"] is not None for e in evals) else None
    rec = {"candidate_id": cand["id"], "host": host.name, "at": dt.datetime.now(dt.timezone.utc).isoformat(), **plan,
           "objective": "output tokens/s at fixed concurrency, zero failures" + (f", TTFT p99 <= {args.ttft_p99_ms} ms" if args.ttft_p99_ms else ""),
           "probe": {"concurrency": args.concurrency, "base_duration_s": args.base_duration,
                     "input_tokens": args.input_tokens, "output_tokens": args.output_tokens,
                     "note": "prompts are random words; input_tokens counts words, not tokenizer tokens"},
           "evaluations": evals, "winner": ({"id": winner["id"], "engine_kwargs": winner["engine_kwargs"]} if winner else None)}
    paths.write_json(paths.model_dir(args.batch, slug) / "tune" / f"{cand['id']}.json", rec)
    line = (f"tune {slug}/{cand['id']}: {len(evals)} evaluations, winner " +
            (f"{winner['id']} {winner['engine_kwargs']}" if winner else "NONE (every variant failed or missed the limit)"))
    return out(args, line, rec, rc=0 if winner else 1)
