"""quality <model> --candidate N --host H: does the optimised candidate still produce the same answers?

Two server starts on the same host: the candidate, and its DEFAULT ARM (same engine, model, parallelism and
context cap, every other engine_kwarg removed = engine defaults). On each, the 16 fixed prompts below are
completed greedily (temperature 0) TWICE, which measures run-to-run noise: greedy outputs are not
bit-reproducible on GPUs (on 2026-11-24 a kernel agreed with ITSELF on only 32/40 greedy outputs).

Metric: word-prefix agreement between two outputs = shared leading words / longer output's words, averaged over
prompts. Pass when:
  1. every output is non-empty, and
  2. agreement(candidate, default) >= min(self-agreement of candidate, of default) - --tolerance (default 0.15).
Optional --lm-eval TASK (e.g. gsm8k) runs lm-eval against both servers (if `lm_eval` exists in the image) with
--lm-eval-limit samples; then also: candidate score >= default score - --lm-eval-tolerance (default 0.02).

Writes runs/<batch>/<slug>/quality/<id>.json. A fail is a result, not an error to retry away.
"""
from __future__ import annotations

import copy
import datetime as dt
import re
from pathlib import Path
import statistics

from .. import execution, paths
from . import fail, out

PROMPTS = [
    "The capital of Australia is",
    "Explain in one sentence why the sky is blue.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Translate to French: The weather is nice today.",
    "Q: A train travels 120 km in 1.5 hours. What is its average speed in km/h?\nA:",
    "List the first five prime numbers:",
    "Write a haiku about autumn leaves.",
    "SELECT name, COUNT(*) FROM orders GROUP BY",
    "The chemical symbol for gold is",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "Q: If x + 3 = 10, what is x?\nA:",
    "The three primary colors are",
    "In Python, the difference between a list and a tuple is",
    "Name a mammal that can fly:",
    "The year the first person walked on the Moon was",
    "Complete the sequence: 2, 4, 8, 16,",
]
# kept in the default arm: they decide what is loaded and how text is tokenized, not the numerics being judged
KEEP_IN_DEFAULT = {"max_model_len", "context_length", "max_seq_len", "trust_remote_code", "revision", "dtype", "quantization",
                   "tokenizer", "tokenizer_path", "language_model_only", "disable_multimodal"}


def register(sub):
    p = sub.add_parser("quality", help="greedy-agreement quality gate: candidate vs its default arm")
    p.add_argument("slug")
    p.add_argument("--candidate", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--tolerance", type=float, default=0.15)
    p.add_argument("--speculative", action="store_true",
                   help="check the candidate WITH the speculative option `spec measure` kept (writes quality/<id>-spec.json)")
    p.add_argument("--lm-eval", help="lm-eval task name, e.g. gsm8k (needs lm_eval inside the engine env)")
    p.add_argument("--lm-eval-limit", type=int, default=200)
    p.add_argument("--lm-eval-tolerance", type=float, default=0.02)
    p.add_argument("--allow-users-box", action="store_true")
    p.set_defaults(fn=cmd_quality)


def default_arm(cand: dict) -> dict:
    d = copy.deepcopy(cand)
    d["id"] = f"{cand['id']}-default"
    d["engine_kwargs"] = {k: v for k, v in cand["engine_kwargs"].items() if k in KEEP_IN_DEFAULT}
    return d


def agreement(a: str, b: str) -> float:
    wa, wb = a.split(), b.split()
    if not wa and not wb:
        return 1.0
    n = 0
    for x, y in zip(wa, wb):
        if x != y:
            break
        n += 1
    return n / max(len(wa), len(wb))


def mean_agreement(xs: list[str], ys: list[str]) -> float:
    return round(statistics.fmean(agreement(a, b) for a, b in zip(xs, ys)), 4) if xs and ys else 0.0


def lm_eval_cmd(task: str, limit: int, port: int, env_rec: dict | None = None, tokenizer: str | None = None) -> list[str]:
    """lm-eval runs from the engine's own venv (env create puts nothing on the probe's PATH); a container env
    keeps the bare name."""
    exe = "lm_eval"
    if env_rec and (env_rec.get("venv") or env_rec.get("python")):
        venv = env_rec.get("venv") or str(Path(env_rec["python"]).parent.parent)
        exe = f"{venv}/bin/lm_eval"
    return [exe, "--model", "local-completions", "--tasks", task, "--limit", str(limit),
            "--model_args", f"model=m,base_url=http://127.0.0.1:{port}/v1/completions,num_concurrent=8,tokenized_requests=False"
            + (f",tokenizer={tokenizer}" if tokenizer else "")]   # the served name `m` is not a repo lm-eval can load


def parse_lm_eval(stdout: str) -> float | None:
    """First score in lm-eval's results table (exact_match / acc), as a fraction."""
    for ln in stdout.splitlines():
        if "|" in ln and re.search(r"\b(exact_match|acc)\b", ln):
            nums = re.findall(r"\|\s*(0?\.\d+|1\.0+)\s*\|", ln)
            if nums:
                return float(nums[0])
    return None


def judge(cand_runs, def_runs, tol, lm=None, lm_tol=0.02) -> dict:
    all_out = [t for runs in (cand_runs, def_runs) for r in runs for t in r]
    nonempty = all(bool(t.strip()) for t in all_out) and bool(all_out)
    self_c = mean_agreement(cand_runs[0], cand_runs[1]) if len(cand_runs) > 1 else None
    self_d = mean_agreement(def_runs[0], def_runs[1]) if len(def_runs) > 1 else None
    cross = mean_agreement(cand_runs[0], def_runs[0])
    floor = round(min(x for x in (self_c, self_d) if x is not None) - tol, 4) if (self_c is not None or self_d is not None) else 1 - tol
    checks = {"nonempty": nonempty, "agreement": cross >= floor}
    res = {"self_agreement_candidate": self_c, "self_agreement_default": self_d, "cross_agreement": cross,
           "floor": floor, "tolerance": tol}
    if lm is not None:
        c, d = lm
        res["lm_eval"] = {"candidate": c, "default": d, "tolerance": lm_tol}
        checks["lm_eval"] = c is not None and d is not None and c >= d - lm_tol
    res["checks"] = checks
    res["pass"] = all(checks.values())
    res["passed"] = res["pass"]          # the key PART B's stages read
    return res


def cmd_quality(args) -> int:
    if not getattr(args, "batch", None):
        return fail(args, "--batch is required")
    slug = paths.slug(args.slug)
    cand = execution.load_candidate(args.batch, slug, args.candidate)
    host = execution.resolve_host(args.host)
    cand = execution.with_model_path(cand, args.batch, slug, host)
    base = default_arm(cand)
    if args.speculative:
        from amo.verbs.bench import with_spec
        spec_cand = with_spec(cand, args.batch, slug)
        if spec_cand is None:
            return fail(args, f"spec/{cand['id']}.json kept no speculative option; nothing to check", rc=2)
        cand = {**spec_cand, "id": f"{cand['id']}-spec"}
    greedy = {"prompts": PROMPTS, "max_tokens": args.max_tokens, "repeats": 2}
    port = execution.DEFAULT_PORT
    while_up = [lm_eval_cmd(args.lm_eval, args.lm_eval_limit, port, execution.env_record(host, cand["engine"]),
                             cand["engine_kwargs"].get("tokenizer") or cand["engine_kwargs"].get("tokenizer_path")
                             or cand["model"].get("path") or cand["model"].get("repo"))] if args.lm_eval else []
    plan = {"candidate": cand["id"], "default_arm_kwargs": base["engine_kwargs"], "prompts": len(PROMPTS),
            "repeats": 2, "max_tokens": args.max_tokens, "lm_eval": while_up[0] if while_up else None}
    if not args.execute:
        print(f"# DRY RUN: quality {slug}/{cand['id']} on {host.name}: 2 server starts (candidate, default arm "
              f"{base['engine_kwargs']}), {len(PROMPTS)} prompts x 2 greedy repeats" + (f", lm-eval {args.lm_eval}" if args.lm_eval else ""))
        return out(args, "dry run", plan) if args.json else 0
    env_rec = execution.env_record(host, cand["engine"])
    if env_rec is None or not env_rec.get("ok"):
        return fail(args, f"no working env for {cand['engine']} on {host.name}; run `env create` first", rc=2)
    results = {}
    for label, c in (("candidate", cand), ("default", base)):
        rdir = execution.remote_out_dir(host, args.batch, slug, "quality", str(cand["id"]), label)
        spec = execution.probe_spec(c, host, env_rec, rdir, port=port, tag=f"{slug}-{c['id']}-q", greedy=greedy, while_up=while_up)
        local = paths.model_dir(args.batch, slug) / "quality" / str(cand["id"]) / label
        results[label] = execution.run_probe(host, spec, local, timeout_s=7200, allow_users_box=args.allow_users_box)
    rc_, rd_ = results["candidate"]["result"] or {}, results["default"]["result"] or {}
    if not (rc_.get("greedy") and rd_.get("greedy")):
        rec = {**plan, "pass": False, "passed": False, "error": rc_.get("error") or rd_.get("error") or "a server did not answer"}
    else:
        lm = None
        if args.lm_eval:
            lm = tuple(parse_lm_eval(((r.get("while_up") or [{}])[0]).get("stdout_tail", "")) for r in (rc_, rd_))
        rec = {**plan, **judge(rc_["greedy"]["runs"], rd_["greedy"]["runs"], args.tolerance, lm, args.lm_eval_tolerance)}
    rec.update(host=host.name, at=dt.datetime.now(dt.timezone.utc).isoformat())
    paths.write_json(paths.model_dir(args.batch, slug) / "quality" / f"{cand['id']}.json", rec)
    line = (f"quality {slug}/{cand['id']}: {'PASS' if rec['pass'] else 'FAIL'}"
            + (f" (cross {rec.get('cross_agreement')} vs floor {rec.get('floor')})" if "cross_agreement" in rec else f" ({rec.get('error')})"))
    return out(args, line, rec, rc=0 if rec["pass"] else 1)
