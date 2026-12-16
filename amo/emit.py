"""`emit`: catalog options for the app, built only from measured run files.

Measurements are read by ../layer4-m0's own loader (layer4.plan.load_options + catalog), the
same code that builds the app's M0 catalog today, so an onboarded option is shaped exactly
like the existing ones. `bench` must therefore write layer4-m0's layout under
  runs/<batch>/<model>/bench/<candidate>/<card>/m0/<engine>/<model>/<precision>/<workload>/<arm>/run.json
(or failed.json), with <card> the app's card id.

Refusals (each listed in the output with its reason, never silently dropped):
  * engines the app's loader rejects (convex/optimizerM0Catalog.ts validGroup): trtllm today;
    atom outside MI325X/MI350X/MI355X + qwen3-30b-a3b + bf16
  * engines layer4-m0's loader does not read (it reads vllm and sglang)
  * workloads outside the app's M0_WORKLOADS
  * an option whose candidate needed the quality gate (fp8 KV, a precision other than the
    checkpoint's) without quality/<candidate>.json saying passed: true
  * a run with no points and no recorded failure
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from ._compat import read_json, write_json
from .cards import vendor_of
from .paths import sibling_dir

LAYER4_M0 = sibling_dir("layer4-m0")
APP_ENGINES = ("vllm", "sglang", "atom", "vllm_tpu", "sgl_jax", "vllm_neuron")
APP_ARMS = ("default", "default-fp8kv", "capped", "capped-fp8kv", "selected")
APP_WORKLOADS = ("chat", "rag", "batch", "chat-32k", "rag-32k", "batch-32k")
ATOM_ALLOWED = ({"amd-mi325x", "amd-mi350x", "amd-mi355x"}, "qwen3-30b-a3b", "bf16")
# Keys every option in the app's catalog carries (all 597 options in m0-multivendor-catalog.json).
REQUIRED_KEYS = ("arm", "card", "engine", "engine_version", "failed", "fp8_kv", "input_share", "input_share_source",
                 "kernels", "kv_cache_dtype", "label", "launch", "max_model_len", "model", "notes", "points",
                 "precision", "workload")
OPTIONAL_KEYS = ("vendor", "chips", "serving_argv", "repository", "revision", "software", "environment",
                 "provenance", "tuning_scope", "warnings")
POINT_KEYS = ("kind", "load", "request_per_s", "output_tok_per_s", "ttft_p50_ms", "ttft_p99_ms", "tpot_p50_ms",
              "tpot_p90_ms", "itl_p99_ms", "e2el_mean_ms", "concurrency", "requests_ok", "requests_failed")


def _plan_module(root: Path = LAYER4_M0):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from layer4 import plan  # type: ignore
    return plan


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def app_validate(option: dict, group: dict) -> list[str]:
    """Python mirror of validGroup() in ../app-runara-ai/convex/optimizerM0Catalog.ts for one option."""
    errs = []
    for k in REQUIRED_KEYS:
        if k not in option:
            errs.append(f"missing key {k}")
    if (option.get("model"), option.get("precision"), option.get("workload")) != (group["model"], group["precision"], group["workload"]):
        errs.append("filed under the wrong group")
    if option.get("arm") not in APP_ARMS or option.get("engine") not in APP_ENGINES or not option.get("card"):
        errs.append(f"unknown arm/engine {option.get('arm')}/{option.get('engine')}")
    if option.get("engine") == "atom":
        cards, model, prec = ATOM_ALLOWED
        if option.get("card") not in cards or option.get("model") != model or option.get("precision") != prec:
            errs.append("the app only accepts ATOM on MI325X/MI350X/MI355X with qwen3-30b-a3b bf16")
    if option.get("vendor") and option["vendor"] != vendor_of(option.get("card", "")):
        errs.append("vendor does not match card")
    if group["workload"] not in APP_WORKLOADS:
        errs.append(f"workload {group['workload']} is not one the app offers")
    if option.get("failed"):
        return errs
    if not option.get("launch") or not isinstance(option.get("points"), list) or not option["points"]:
        errs.append("no launch command or no points")
    for p in option.get("points") or []:
        for k in ("request_per_s", "output_tok_per_s"):
            v = p.get(k)
            if not isinstance(v, (int, float)) or v != v:
                errs.append(f"non-numeric point {k}")
    return errs


# amo's bench arms -> the app's arms. A speculative arm has no app arm (and no app flag): refused, with the reason.
ARM_TO_APP = {"baseline": "default", "optimised": "selected"}
NO_APP_ARM = {"speculative": "the app has no speculative-decoding arm or flag (spec option is an app gap; see spec/<id>.json)"}


def _app_view(cdir: Path, tmp: Path, refused: list, cid: int) -> Path:
    """A symlinked copy of bench/<cid> with amo arm folders renamed to the app's arms, so layer4-m0's loader
    (which reads only its own ARMS) sees them. Arms it cannot map are refused here instead of dropped silently."""
    view = tmp / cdir.name
    for run in sorted(cdir.glob("*/m0/*/*/*/*/*")):
        if not run.is_dir():
            continue
        arm = run.name
        app = ARM_TO_APP.get(arm, arm)
        if arm in NO_APP_ARM:
            refused.append({"candidate": cid, "arm": arm, "workload": run.parent.name, "reason": NO_APP_ARM[arm]})
            continue
        dst = view / run.parent.relative_to(cdir) / app
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(run.resolve(), target_is_directory=True)
    return view


def emit(run_dir: Path, *, model_slug: str, candidates: dict, hf: dict | None = None,
         layer4_root: Path = LAYER4_M0) -> dict:
    plan = _plan_module(layer4_root)
    groups: dict[str, dict] = {}
    refused: list[dict] = []
    cands = {c["id"]: c for c in candidates.get("candidates", [])}
    bench_root = run_dir / "bench"
    for cdir in sorted(p for p in bench_root.glob("*") if p.is_dir()) if bench_root.exists() else []:
        try:
            cid = int(cdir.name)
        except ValueError:
            continue
        cand = cands.get(cid)
        if cand is None:
            refused.append({"candidate": cid, "reason": "bench directory has no matching candidate in candidates.json"})
            continue
        if cand["engine"] not in plan.ENGINES:
            refused.append({"candidate": cid, "engine": cand["engine"],
                            "reason": f"layer4-m0's loader reads {list(plan.ENGINES)} only"
                                      + ("; the app also rejects trtllm" if cand["engine"] == "trtllm" else "")})
            continue
        quality = read_json(run_dir / "quality" / f"{cid}.json")
        if cand.get("requires_quality_gate") and not (quality and quality.get("passed") is True):
            refused.append({"candidate": cid, "reason": "quality gate required (fp8 KV or non-native precision) and "
                                                        + ("not passed" if quality else f"quality/{cid}.json missing")})
            continue
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix="amo-emit-"))
        view = _app_view(cdir, tmp, refused, cid)
        opts = plan.load_options(view) if view.exists() else []
        for o in opts:
            o.notes.append(f"onboarded by automated-model_optimizer candidate {cid}")
        cat = plan.catalog(opts, source=str(cdir))
        for g in cat["groups"]:
            key = f"{g['model']}|{g['precision']}|{g['workload']}"
            tgt = groups.setdefault(key, {"model": g["model"], "precision": g["precision"], "workload": g["workload"], "options": []})
            for o in g["options"]:
                run = view / o["card"] / "m0" / o["engine"] / o["model"] / o["precision"] / o["workload"] / o["arm"]
                if not run.exists() and o["arm"] in ("capped", "capped-fp8kv"):
                    run = run.parent / "selected"     # layer4-m0 relabels a selected run that forced no kernel
                src = run / "run.json" if (run / "run.json").exists() else run / "failed.json"
                if o["engine"] != cand["engine"]:
                    # `baseline` is always run with vLLM defaults as a cross-engine reference point (see
                    # bench.py), whatever engine the candidate itself tests. Its run.json therefore sits
                    # under a different engine's directory than the candidate's own -- that is deliberate
                    # harness design, not a deployable option for this candidate, and must never be
                    # emitted or refused as if it were one.
                    refused.append({"candidate": cid, "card": o.get("card"), "engine": o["engine"], "arm": o["arm"],
                                    "workload": o.get("workload"),
                                    "reason": f"this arm ran on {o['engine']} as the harness's cross-engine "
                                              f"baseline reference; candidate {cid} is {cand['engine']}, not a "
                                              f"deployable {o['engine']} option"})
                    continue
                o["vendor"] = vendor_of(o["card"])
                real = src.resolve()
                real_data = read_json(real) or {}
                o["provenance"] = {"run": str(real.relative_to(run_dir.resolve())), "sha256": sha256(real),
                                    "host": real_data.get("host")}
                total_requests = sum((p.get("requests_ok") or 0) + (p.get("requests_failed") or 0) for p in o.get("points") or [])
                if total_requests and total_requests < 1000:
                    o["notes"].append(
                        f"only {total_requests} request(s) measured across {len(o.get('points') or [])} point(s) "
                        f"(bench/{cid}.json): below the benchmarker role's own 1000-request floor for a "
                        f"trustworthy throughput/p99 number -- this is a bounded mechanics-test measurement, not "
                        f"catalog-grade, and the same launch command has been observed to report different "
                        f"output_tok_per_s at different request counts in this batch's own bench files; treat the "
                        f"points above as approximate, not a stable production figure, until a full saturation "
                        f"ladder is run")
                if hf and hf.get("revision"):
                    o["repository"], o["revision"] = hf.get("repo"), hf["revision"]
                    caveat = ("" if "--revision" in (o.get("launch") or "") else
                              " (the launch command itself carries no --revision flag because it points at "
                              "that local copy, not the hub)")
                    o["notes"].append(f"launch assumes the checkpoint is already downloaded locally at this "
                                       f"revision; to reproduce elsewhere, download {o['repository']} at "
                                       f"revision {o['revision']} first{caveat}")
                if o["model"] != model_slug:
                    o["notes"].append(f"model directory {o['model']!r} differs from amo slug {model_slug!r}")
                errs = app_validate(o, tgt)
                if errs:
                    refused.append({"candidate": cid, "card": o["card"], "engine": o["engine"], "arm": o["arm"],
                                    "workload": o["workload"], "reason": "; ".join(errs)})
                    continue
                tgt["options"].append(o)
    out_groups = sorted((g for g in groups.values() if g["options"]), key=lambda g: (g["model"], g["precision"], g["workload"]))
    doc = {"schema": "automated-model-optimizer.options/1", "model": model_slug, "groups": out_groups, "refused": refused,
           "options": sum(len(g["options"]) for g in out_groups),
           "note": "groups[] use the app's m0 catalog group/option schema; merging into "
                   "data/optimizer/m0-multivendor-catalog.json and seeding are separate human steps"}
    write_json(run_dir / "emit" / "options.json", doc)
    return doc
