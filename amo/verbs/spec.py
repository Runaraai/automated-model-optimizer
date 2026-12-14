"""spec plan <model> | spec measure <model> --candidate N --host H: speculative decoding (MTP, EAGLE-3, n-gram).

Speculative decoding trades extra GPU work per step (a draft proposes k tokens, the target verifies them in one
pass) for fewer target steps per output token. It helps when decode is latency-bound (low concurrency) and
usually hurts once the GPU is busy (high concurrency), so it is decided per concurrency from measurements,
never assumed.

`plan` (CPU, no GPU) writes runs/<batch>/<slug>/spec.json: the options that apply to this model, per engine.
  - mtp:    the checkpoint carries MTP / next-n layers (profile.json mtp_layers_excluded > 0). No extra weights.
  - eagle3: an EAGLE-3 draft model trained for THIS target (pass --draft repo[@rev]; pinned to a sha here). Its
            weights and its KV cache come out of the target's memory: the option records the draft's bytes.
  - ngram:  prompt lookup, no draft model. Only pays off when outputs copy from the prompt (RAG, code edits).
Flag names come from the engines' docs; `measure` starts the server, so a flag the pinned engine does not accept
fails there and is recorded, never dropped.

`measure` (GPU) runs the tuned candidate (tune/<N>.json winner, else the candidate) and each option of its
engine at every --ladder concurrency, one server start per configuration, and writes spec/<N>.json: tokens/s and
latency per concurrency, the gain over the tuned baseline, the noise floor (from tune/<N>.json, else the baseline
run twice) and the decision: keep an option only where its gain beats the noise floor, with the concurrencies
where it wins. The kept option is what `bench --arms speculative` serves. Speculative decoding needs the quality
gate (verification kernels and batch shapes differ from plain decode) and is not mapped by the app (app gap).
"""
from __future__ import annotations

import copy
import datetime as dt
import json

from .. import engines, execution, hf_api, paths
from . import fail, out

DRAFT_PATH = "{draft_path}"        # replaced by <hf_cache>/<draft repo> on the host at measure / bench time


def register(sub):
    p = sub.add_parser("spec", help="speculative decoding: plan options (CPU), measure them against the tuned config (GPU)")
    ss = p.add_subparsers(dest="spec_cmd", required=True)
    pl = ss.add_parser("plan", help="list the speculative options that apply to a model -> spec.json")
    pl.add_argument("slug")
    pl.add_argument("--draft", action="append", default=[], metavar="REPO[@REV]", help="an EAGLE-3 draft trained for this model")
    pl.add_argument("--k", default="2,4", help="draft tokens per step to try (num_speculative_tokens)")
    pl.add_argument("--no-ngram", action="store_true")
    pl.set_defaults(fn=cmd_plan)
    m = ss.add_parser("measure", help="measure each option against the tuned candidate at a concurrency ladder")
    m.add_argument("slug")
    m.add_argument("--candidate", required=True)
    m.add_argument("--host", required=True)
    m.add_argument("--options", help="comma-separated option ids from spec.json (default: all for this engine)")
    m.add_argument("--ladder", default="1,4,16,64")
    m.add_argument("--duration", type=float, default=60.0, help="seconds per concurrency level")
    m.add_argument("--input-tokens", type=int, default=512)
    m.add_argument("--output-tokens", type=int, default=256)
    m.add_argument("--max-model-len", type=int, default=None,
                   help="context limit for the baseline AND every option (a draft's weights and KV come out of the target's "
                        "KV budget: on 1x H100 a 3 GB draft leaves too little for 40960 tokens)")
    m.add_argument("--allow-users-box", action="store_true")
    m.set_defaults(fn=cmd_measure)


# ------------------------------------------------------------------------------------------------ options
def overlay(engine: str, method: str, k: int, draft: dict | None = None) -> dict:
    """engine_kwargs to add to a candidate for one speculative option."""
    if engine == "vllm":
        cfg = {"method": method, "num_speculative_tokens": k}
        if method == "eagle3":
            cfg["model"] = DRAFT_PATH
        if method == "ngram":
            cfg.update(prompt_lookup_max=4, prompt_lookup_min=2)
        return {"speculative_config": cfg}
    if engine == "sglang":
        algo = {"mtp": "EAGLE", "eagle3": "EAGLE3", "ngram": "NGRAM"}[method]   # SGLang serves MTP heads as EAGLE
        kw = {"speculative_algorithm": algo, "speculative_num_steps": k, "speculative_eagle_topk": 1,
              "speculative_num_draft_tokens": k + 1}
        if method == "eagle3":
            kw["speculative_draft_model_path"] = DRAFT_PATH
            if draft and draft.get("revision"):
                kw["speculative_draft_model_revision"] = draft["revision"]
        if method == "ngram":
            kw = {"speculative_algorithm": algo, "speculative_num_draft_tokens": k + 1}
        return kw
    raise ValueError(f"no speculative mapping for engine {engine}")


def plan_options(profile: dict, engines_: list[str], drafts: list[dict], ks: list[int], ngram: bool) -> list[dict]:
    methods: list[tuple[str, dict | None, str]] = []
    if (profile.get("mtp_layers_excluded") or 0) > 0:
        methods.append(("mtp", None, f"checkpoint has {profile['mtp_layers_excluded']} MTP layer(s): no extra weights"))
    for d in drafts:
        methods.append(("eagle3", d, f"EAGLE-3 draft {d['repo']}@{d['revision'][:12]}, {d.get('bytes') or '?'} bytes of weights"))
    if ngram:
        methods.append(("ngram", None, "prompt lookup, no draft: helps only when outputs copy the prompt (rag, code)"))
    opts = []
    for eng in engines_:
        if eng not in ("vllm", "sglang"):
            continue
        for method, draft, why in methods:
            for k in ks:
                tag = f"-{paths.slug(draft['repo'])[:24]}" if draft else ""     # two drafts must not share an id
                opts.append({"id": f"{eng}-{method}{tag}-k{k}", "engine": eng, "method": method, "k": k,
                             "draft": draft, "engine_kwargs": overlay(eng, method, k, draft), "why": why,
                             "requires_quality_gate": True, "app_mapped": False,
                             "memory_bytes_extra": (draft or {}).get("bytes") or 0})
    return opts


def _draft(spec: str) -> dict:
    repo, _, rev = spec.partition("@")
    r = hf_api.resolve(repo, rev or None)
    return {"repo": repo, "revision": r["revision"], "architectures": r.get("architectures"),
            "bytes": r.get("safetensors_total_bytes")}


def cmd_plan(args) -> int:
    if not getattr(args, "batch", None):
        return fail(args, "--batch is required")
    slug = paths.slug(args.slug)
    d = paths.model_dir(args.batch, slug)
    prof_p, cand_p = d / "profile.json", d / "candidates.json"
    if not prof_p.exists() or not cand_p.exists():
        return fail(args, f"{slug}: needs profile.json and candidates.json (run intake and candidates first)")
    profile = paths.read_json(prof_p)
    cands = paths.read_json(cand_p)
    cands = cands.get("candidates", cands) if isinstance(cands, dict) else cands
    try:
        drafts = [_draft(s) for s in args.draft]
    except Exception as e:  # noqa: BLE001 - an unresolvable draft is a refusal with the Hub's text
        return fail(args, f"cannot resolve draft: {e}")
    ks = [int(x) for x in args.k.split(",") if x]
    opts = plan_options(profile, sorted({c["engine"] for c in cands}), drafts, ks, not args.no_ngram)
    rec = {"slug": slug, "at": dt.datetime.now(dt.timezone.utc).isoformat(), "mtp_layers": profile.get("mtp_layers_excluded") or 0,
           "drafts": drafts, "options": opts,
           "notes": ["decided per concurrency by `spec measure`; usually wins at low concurrency only",
                     "every option needs the quality gate and is an app gap (speculative flags are not in the app's tables)"]}
    paths.write_json(d / "spec.json", rec)
    return out(args, f"spec plan {slug}: {len(opts)} option(s) ({', '.join(sorted({o['method'] for o in opts})) or 'none'})", rec)


# ------------------------------------------------------------------------------------------------ measure
def with_draft_path(kwargs: dict, draft: dict | None, host) -> dict:
    if not draft:
        return kwargs
    path = f"{host.hf_cache.rstrip('/')}/{draft['repo']}"
    return json.loads(json.dumps(kwargs).replace(DRAFT_PATH, path))


def tuned(cand: dict, batch: str, slug: str) -> tuple[dict, float | None, str]:
    tp = paths.model_dir(batch, slug) / "tune" / f"{cand['id']}.json"
    if tp.exists():
        rec = paths.read_json(tp)
        w = rec.get("winner") or {}
        if w.get("engine_kwargs"):
            return {**cand, "engine_kwargs": w["engine_kwargs"]}, rec.get("noise_floor"), f"tune/{cand['id']}.json winner"
    return cand, None, "the candidate (no tune record)"


def decide(base: dict[int, float | None], opt: dict[int, float | None], noise: float | None) -> dict:
    gains = {c: (opt[c] / base[c] - 1) if base.get(c) and opt.get(c) else None for c in opt}
    floor = noise if noise is not None else 0.05
    wins = sorted(c for c, g in gains.items() if g is not None and g > floor)
    return {"gain_by_concurrency": gains, "noise_floor_used": floor, "wins_at": wins, "keep": bool(wins)}


def cmd_measure(args) -> int:
    if not getattr(args, "batch", None):
        return fail(args, "--batch is required")
    slug = paths.slug(args.slug)
    d = paths.model_dir(args.batch, slug)
    if not (d / "spec.json").exists():
        return fail(args, f"{slug}: no spec.json (run `spec plan` first)")
    plan = paths.read_json(d / "spec.json")
    cand0 = execution.load_candidate(args.batch, slug, args.candidate)
    host = execution.resolve_host(args.host)
    cand0 = execution.with_model_path(cand0, args.batch, slug, host)
    base, noise, base_src = tuned(cand0, args.batch, slug)
    if args.max_model_len:
        key = {"vllm": "max_model_len", "sglang": "context_length"}.get(base["engine"])
        base = {**base, "engine_kwargs": {**base["engine_kwargs"], key: args.max_model_len}}
        base_src += f", context limited to {args.max_model_len} tokens for every configuration"
    wanted = set(args.options.split(",")) if args.options else None
    opts = [o for o in plan["options"] if o["engine"] == base["engine"] and (wanted is None or o["id"] in wanted)]
    if not opts:
        return out(args, f"spec {slug}/{base['id']}: no speculative option for {base['engine']}; nothing to measure",
                   {"options": 0}, rc=0)
    ladder = [int(x) for x in args.ladder.split(",") if x]
    configs = [("baseline", base)] + ([("baseline-rep", base)] if noise is None else [])
    for o in opts:
        v = copy.deepcopy(base)
        v["engine_kwargs"] = {**base["engine_kwargs"], **with_draft_path(o["engine_kwargs"], o.get("draft"), host)}
        v["id"] = f"{base['id']}-{o['id']}"
        try:
            engines.kwarg_args(v["engine"], v["engine_kwargs"])
        except engines.CandidateError as e:
            return fail(args, f"refused: {o['id']}: {e}", rc=2)
        configs.append((o["id"], v))
    est_min = round(len(configs) * (150 + len(ladder) * (args.duration + 20)) / 60, 1)
    if not args.execute:
        print(f"# DRY RUN: spec {slug}/{base['id']} on {host.name}: baseline = {base_src}; {len(configs)} server starts x "
              f"ladder {ladder} x {args.duration:g} s, ~{est_min} GPU-minutes")
        for name, _ in configs[1:]:
            print(f"#   {name}")
        return out(args, "dry run", {"configs": [n for n, _ in configs], "estimated_gpu_minutes": est_min}) if args.json else 0
    env_rec = execution.env_record(host, base["engine"])
    if env_rec is None or not env_rec.get("ok"):
        return fail(args, f"no working env for {base['engine']} on {host.name}; run `env create` first", rc=2)
    probes = [{"concurrency": c, "duration_s": args.duration, "input_tokens": args.input_tokens,
               "output_tokens": args.output_tokens} for c in ladder]
    runs = {}
    for name, v in configs:
        rdir = execution.remote_out_dir(host, args.batch, slug, "spec", str(base["id"]), name)
        spec = execution.probe_spec(v, host, env_rec, rdir, tag=f"{slug}-spec-{name}", probes=probes)
        res = execution.run_probe(host, spec, d / "spec" / str(base["id"]) / name,
                                  timeout_s=1800 + len(ladder) * (args.duration + 60), allow_users_box=args.allow_users_box)
        rr = res["result"] or {}
        by_c = {}
        for p in rr.get("probes") or []:
            ok = p.get("requests") and not p.get("failures")
            by_c[int(p["concurrency"])] = {"output_tok_per_s": p.get("output_tok_per_s") if ok else None,
                                           "e2e_p50_ms": p.get("e2e_p50_ms"), "ttft_p99_ms": p.get("ttft_p99_ms"),
                                           "failures": p.get("failures")}
        runs[name] = {"ok": bool(rr.get("ok")), "error": rr.get("error"), "engine_kwargs": v["engine_kwargs"], "by_concurrency": by_c}
    tps = lambda name: {c: (runs[name]["by_concurrency"].get(c) or {}).get("output_tok_per_s") for c in ladder}  # noqa: E731
    if noise is None and "baseline-rep" in runs:
        diffs = [abs(a - b) / ((a + b) / 2) for a, b in zip(tps("baseline").values(), tps("baseline-rep").values()) if a and b]
        noise = max(diffs) if diffs else None
    results = []
    for o in opts:
        dec = decide(tps("baseline"), tps(o["id"]), noise)
        results.append({"option": o["id"], "method": o["method"], "k": o["k"], **dec,
                        "error": runs[o["id"]]["error"] if not runs[o["id"]]["ok"] else None})
    kept = [r for r in results if r["keep"]]
    best = max(kept, key=lambda r: max(g for g in r["gain_by_concurrency"].values() if g is not None), default=None)
    rec = {"candidate_id": base["id"], "host": host.name, "at": dt.datetime.now(dt.timezone.utc).isoformat(),
           "baseline": base_src, "ladder": ladder, "duration_s": args.duration, "noise_floor": noise,
           "runs": runs, "results": results,
           "winner": ({"option": best["option"], "wins_at": best["wins_at"],
                       "engine_kwargs": runs[best["option"]]["engine_kwargs"]} if best else None),
           "decision": (f"keep {best['option']} at concurrency {best['wins_at']}" if best
                        else "no option beat the tuned baseline by more than the noise floor at any concurrency"),
           "requires_quality_gate": bool(best), "app_gap": bool(best)}
    paths.write_json(d / "spec" / f"{base['id']}.json", rec)
    return out(args, f"spec {slug}/{base['id']}: {rec['decision']}", rec)
