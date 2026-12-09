"""bench <model> --candidate N --host H: the before/after measurement (DESIGN.md "Before and after").

Three arm kinds, same session, same host, same model files and GPUs:

  baseline        vLLM at its pinned version, defaults only: `vllm serve <model> --tensor-parallel-size N`.
  engine-default  every other engine that appears in this model's candidates.json, with its own defaults.
  optimised       the chosen candidate (--candidate): engine, version, parallelism, kernel flags, tuned knobs.

For EACH workload (layer4-m0's chat, rag, batch presets) each arm runs a closed-loop concurrency ladder
1, 4, 16, 32, 64, 128 (+256), at least max(200, 10 x c) requests per level after a warm-up. A level whose
c x (prompt + history + output tokens) exceeds the server's reported KV capacity is recorded `unsupported` with
that reason. Per level: output tok/s, req/s, TTFT p50/p99, TPOT p50/p90, ITL p99, e2e p50/p99, failures, GPU
memory. Then open-loop points for the planner at 25/60/90/100/110 % of the best ladder request rate (>= 1000
requests at >= 90 %).

Measurement reuses layer4-m0's Server/workloads/client/metrics through remote_scripts/ladder.py, run inside each
arm's engine environment (runs/_envs/<host>/<engine>.json from `env create`). layer4-m0 and layer2 must be on the
host under {workdir} (`--sync-code` copies their code, no results/). layer4-m0's Server has no TRT-LLM engine,
so a trtllm arm starts `trtllm-serve` itself (ladder.py CmdServer) and drives it with the same client.
Baseline and engine-default arms run on the SAME GPU count as the optimised candidate (TP over all of them),
so a DP x2 or TP x2 candidate is compared at equal GPUs; run.json records `gpus`, `host` and `session_id`.

Output (PART B's layout): runs/<batch>/<slug>/bench/<cand>/<card>/m0/<engine>/<model>/<precision>/<workload>/<arm>/run.json
plus runs/<batch>/<slug>/bench/<cand>.json (the arm plan, what ran, what was unsupported and why).
"""
from __future__ import annotations

import datetime as dt
import json
import shlex
import tempfile
from pathlib import Path

from .. import config, engines, envs, execution, paths, remote
from . import fail, out

LADDER = (1, 4, 16, 32, 64, 128, 256)
WORKLOADS = ("chat", "rag", "batch")
OPEN_FRACTIONS = (0.25, 0.60, 0.90, 1.00, 1.10)
LAYERS_ROOT = Path.home()
LADDER_SRC = Path(__file__).resolve().parent.parent / "remote_scripts" / "ladder.py"
# layer4-m0 workload presets (input + history + output tokens), for the wall-time estimate and the KV check
PRESET_TOKENS = {"chat": (512, 2048, 256), "rag": (2048, 0, 128), "batch": (1024, 0, 256), "rag-32k": (32768, 0, 128)}
# assumptions for the dry-run time estimate only (stated in the plan; real numbers come from the run)
EST_TTFT_S, EST_TPOT_S, EST_STARTUP_S = 0.3, 0.025, 180.0


def register(sub):
    p = sub.add_parser("bench", help="before/after: baseline, engine defaults, optimised x workloads x concurrency ladder")
    p.add_argument("slug")
    p.add_argument("--candidate", required=True, help="the optimised candidate (id or index)")
    p.add_argument("--host", required=True)
    p.add_argument("--model-key", help="name used in result paths (default: the slug)")
    p.add_argument("--workloads", default=",".join(WORKLOADS))
    p.add_argument("--ladder", default=",".join(map(str, LADDER)))
    p.add_argument("--arms", default="baseline,engine-default,optimised")
    p.add_argument("--min-requests", type=int, default=200)
    p.add_argument("--per-concurrency", type=int, default=10)
    p.add_argument("--no-open-loop", action="store_true")
    p.add_argument("--sync-code", action="store_true", help="rsync layer4-m0 and layer2 code (no results/) to the host first")
    p.add_argument("--allow-users-box", action="store_true")
    p.add_argument("--timeout", type=float, default=12 * 3600)
    p.set_defaults(fn=cmd_bench)


def _all_candidates(batch: str, slug: str) -> list[dict]:
    data = paths.read_json(paths.model_dir(batch, slug) / "candidates.json")
    return data.get("candidates", data) if isinstance(data, dict) else data


def server_config(arm: str, engine: str, cand: dict) -> dict:
    """layer4.server.ServerConfig fields for an arm. Defaults mean: nothing but the model and its GPU count."""
    tp = int((cand.get("parallelism") or {}).get("tp", 1))
    m = cand["model"]
    if arm != "optimised":
        # defaults on the SAME GPU count as the optimised candidate (equal-GPU comparison): TP over all of them
        n = engines.gpu_count(cand)
        return {"engine": engine, "model": m.get("path") or m["repo"], "revision": None,
                "tensor_parallel_size": n if n > 1 else None}
    base = {"engine": engine, "model": m.get("path") or m["repo"], "revision": None,
            "tensor_parallel_size": tp if tp > 1 else None}
    par = engines._parallel_args(engine, cand["parallelism"])[2:]          # tp goes through tensor_parallel_size
    return {**base, "extra_args": par + engines.kwarg_args(engine, cand["engine_kwargs"]),
            "engine_env": engines.engine_env(cand)}


def plan_arms(cand: dict, all_cands: list[dict], wanted: list[str]) -> list[dict]:
    arms = []
    vendor = cand["vendor"]
    if "baseline" in wanted:
        try:
            pin = config.choose_pin("vllm", vendor, require_verified=False)
            arms.append({"arm": "baseline", "engine": "vllm", "version": str(pin["version"])})
        except config.PinError as e:
            arms.append({"arm": "baseline", "engine": "vllm", "unsupported": str(e)})
    if "engine-default" in wanted:
        for eng in sorted({c["engine"] for c in all_cands if c["engine"] != "vllm"}):
            arms.append({"arm": "engine-default", "engine": eng,
                         "version": next(str(c["version"]) for c in all_cands if c["engine"] == eng)})
    if "optimised" in wanted:
        arms.append({"arm": "optimised", "engine": cand["engine"], "version": str(cand["version"])})
    return arms


def trtllm_cmd(arm: str, cand: dict, port: int) -> list[str]:
    """trtllm-serve argv for a TRT-LLM arm: defaults (model + TP over the candidate's GPUs) or the full candidate."""
    if arm == "optimised" and cand["engine"] == "trtllm":
        return engines.serve_argv(cand, port)
    n = engines.gpu_count(cand)
    c = {**cand, "engine": "trtllm", "engine_kwargs": {}, "parallelism": {"tp": n, "pp": 1, "dp": 1}}
    return engines.serve_argv(c, port)


def estimate_arm_s(workloads_: list[str], ladder: list[int], min_req: int, per_c: int, open_loop: bool) -> float:
    total = 0.0
    for w in workloads_:
        _, _, out_tok = PRESET_TOKENS.get(w, (1024, 0, 256))
        total += EST_STARTUP_S + 30
        for c in ladder:
            n = max(min_req, per_c * c)
            e2e = EST_TTFT_S + out_tok * EST_TPOT_S * (1 + c / 64)      # decode slows as the batch grows
            total += n / c * e2e
        if open_loop:
            total += 5 * 120
    return total


def cmd_bench(args) -> int:
    if not getattr(args, "batch", None):
        return fail(args, "--batch is required")
    slug = paths.slug(args.slug)
    cand = execution.load_candidate(args.batch, slug, args.candidate)
    all_c = _all_candidates(args.batch, slug)
    host = execution.resolve_host(args.host)
    cand = execution.with_model_path(cand, args.batch, slug, host)
    wl = [w for w in args.workloads.split(",") if w]
    ladder = [int(x) for x in args.ladder.split(",") if x]
    arms = plan_arms(cand, all_c, [a for a in args.arms.split(",") if a])
    card = cand.get("card") or host.card or "unknown-card"
    model_key = args.model_key or slug
    wd = host.workdir.rstrip("/")
    out_root_remote = f"{wd}/runs/{args.batch}/{slug}/bench/{cand['id']}/{card}/m0"
    est = estimate_arm_s(wl, ladder, args.min_requests, args.per_concurrency, not args.no_open_loop)
    for a in arms:
        a["estimated_wall_min"] = None if a.get("unsupported") else round(est / 60, 1)
        a["result_dir"] = f"bench/{cand['id']}/{card}/m0/{a['engine']}/{model_key}/{cand.get('precision', 'bf16')}/<workload>/{a['arm']}"
    plan = {"candidate": cand["id"], "host": host.name, "card": card, "workloads": wl, "ladder": ladder,
            "requests_per_level": {c: max(args.min_requests, args.per_concurrency * c) for c in ladder},
            "open_loop_fractions": [] if args.no_open_loop else list(OPEN_FRACTIONS), "arms": arms,
            "estimate_assumptions": f"start-up {EST_STARTUP_S:.0f} s per workload server, TTFT {EST_TTFT_S} s, "
                                    f"TPOT {EST_TPOT_S * 1000:.0f} ms x (1 + c/64), open loop ~10 min per workload"}
    if not args.execute:
        print(f"# DRY RUN: bench {slug}/{cand['id']} on {host.name} ({card}); workloads {wl}; ladder {ladder}")
        print("# requests per level: " + ", ".join(f"c={c}: {n}" for c, n in plan["requests_per_level"].items()))
        for a in arms:
            if a.get("unsupported"):
                print(f"#   {a['arm']:15s} {a['engine']:7s} UNSUPPORTED: {a['unsupported']}")
            else:
                cfg = server_config(a["arm"], a["engine"], cand)
                print(f"#   {a['arm']:15s} {a['engine']:7s} {a['version']:24s} ~{a['estimated_wall_min']} min  "
                      f"extra flags: {' '.join(cfg.get('extra_args') or []) or '(none: engine defaults)'}")
        print(f"# estimate assumptions: {plan['estimate_assumptions']}")
        return out(args, "dry run", plan) if args.json else 0
    if args.sync_code:
        for repo in ("layer4-m0", "layer2"):
            remote.run(host, f"mkdir -p {shlex.quote(wd)}/{repo}", timeout_s=60, allow_users_box=args.allow_users_box)
            r = remote.put(host, f"{LAYERS_ROOT / repo}/", f"{wd}/{repo}/", allow_users_box=args.allow_users_box,
                           excludes=["results/", ".git/", "__pycache__/", "*.tar.gz"])
            if r.rc:
                return fail(args, f"sync of {repo} failed: {r.stderr[-300:]}")
    tools = f"{wd}/tools"
    session_id = f"{host.name}-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    remote.run(host, f"mkdir -p {shlex.quote(tools)} {shlex.quote(out_root_remote)}", timeout_s=60, allow_users_box=args.allow_users_box)
    remote.put(host, str(LADDER_SRC), f"{tools}/ladder.py", allow_users_box=args.allow_users_box)
    for a in arms:
        if a.get("unsupported"):
            continue
        env_rec = execution.env_record(host, a["engine"])
        if env_rec is None or not env_rec.get("ok"):
            a["unsupported"] = f"no working {a['engine']} env on {host.name} (run `env create {a['engine']}`)"
            continue
        spec = {"arm": a["arm"], "engine": a["engine"], "model_key": model_key, "precision": cand.get("precision", "bf16"),
                "server": server_config(a["arm"], a["engine"], cand), "workloads": wl, "ladder": ladder,
                "server_cmd": trtllm_cmd(a["arm"], cand, 8731) if a["engine"] == "trtllm" else None,
                "gpus": engines.gpu_count(cand), "host": host.name, "session_id": session_id,
                "min_requests": args.min_requests, "per_concurrency": args.per_concurrency,
                "open_loop_fractions": [] if args.no_open_loop else list(OPEN_FRACTIONS), "open_loop_min_requests": 1000,
                "out_root": out_root_remote, "port": 8731,
                "gpu_query": cand["vendor"] if cand["vendor"] in ("nvidia", "amd") else None}
        rspec = f"{out_root_remote}/spec-{a['arm']}-{a['engine']}.json"
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "spec.json"
            sp.write_text(json.dumps(spec))
            remote.put(host, str(sp), rspec, allow_users_box=args.allow_users_box)
        inner = (f"cd {shlex.quote(wd)}/layer4-m0 && export PYTHONPATH={shlex.quote(wd)}/layer4-m0:{shlex.quote(wd)}/layer2 && "
                 f"python3 {shlex.quote(tools)}/ladder.py {shlex.quote(rspec)}")
        if env_rec.get("runtime") in ("docker", "podman"):
            prefix = envs.container_prefix(env_rec["runtime"], cand["vendor"], env_rec["image"], host, env=spec["server"].get("engine_env"))
            script = " ".join(shlex.quote(w) for w in prefix) + " bash -lc " + shlex.quote(inner)
        else:
            script = f"source {shlex.quote(env_rec.get('venv') or '')}/bin/activate && {inner}"
        script = (f"test -d {shlex.quote(wd)}/layer4-m0 && test -d {shlex.quote(wd)}/layer2 || "
                  f"{{ echo 'layer4-m0/layer2 missing on host (use --sync-code)'; echo RUNARA_STATE=missing-code; exit 4; }}\n{script}")
        res = remote.run(host, script, timeout_s=args.timeout, allow_users_box=args.allow_users_box)
        a.update(state=res.state, rc=res.rc, duration_s=round(res.duration_s, 1),
                 workload_results=[json.loads(ln[len("AMO_ARM "):]) for ln in res.stdout.splitlines() if ln.startswith("AMO_ARM ")],
                 stderr_tail=res.stderr[-1500:])
    local = paths.model_dir(args.batch, slug) / "bench" / str(cand["id"])
    remote.get(host, f"{wd}/runs/{args.batch}/{slug}/bench/{cand['id']}/", str(local) + "/", allow_users_box=args.allow_users_box)
    run_jsons = sorted(str(p.relative_to(local)) for p in local.rglob("run.json")) if local.exists() else []
    rec = {**plan, "at": dt.datetime.now(dt.timezone.utc).isoformat(), "run_json": run_jsons,
           "session": f"{host.name} {dt.date.today().isoformat()}"}
    paths.write_json(paths.model_dir(args.batch, slug) / "bench" / f"{cand['id']}.json", rec)
    ran = [a for a in arms if a.get("state") == "done"]
    line = (f"bench {slug}/{cand['id']}: {len(ran)}/{len(arms)} arms ran, {len(run_jsons)} run.json; unsupported: "
            + (", ".join(f"{a['arm']}/{a['engine']}" for a in arms if a.get("unsupported")) or "none"))
    return out(args, line, rec, rc=0 if ran and all(a.get("state") in ("done", None) for a in arms) else 1)
