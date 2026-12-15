"""Verbs: intake, fit, support, kernels, balance, candidates, emit.

They read and write JSON under runs/<batch>/<model>/ and never change state.json:
the agent that ran a verb records the result with `state <slug> set`.

hf.json (written by PART A's `hf resolve`) is read for: repo, revision, and either
`config` (the parsed config.json), `config_path` (a local path to it), plus optionally
`safetensors_total_bytes` or `files: [{path, size}]`.
"""
from __future__ import annotations

import json
from pathlib import Path

from .._compat import read_json, write_json
from .. import balance as BAL
from .. import candidates as CAND
from .. import emit as EMIT
from .. import fit as FIT
from .. import kernels as K
from .. import support as SUP
from ..batch import batch_record, model_entry
from ..cards import vendor_of
from ..profile import attach_tensors, build_profile, tensor_patterns
from ._common import add_slug, batch_of, need, report, run_dir, slug_of


def register(sub) -> None:
    p = sub.add_parser("intake", help="config.json -> profile.json")
    add_slug(p)
    p.add_argument("--config", help="local config.json (default: from hf.json)")
    p.add_argument("--index", help="local model.safetensors.index.json for the size cross-check")
    p.add_argument("--tensors", action="store_true",
                   help="read every safetensors header at the pinned revision (HTTP range requests, no weights) and "
                        "count exact params/bytes per group into tensors.json; reused by later intakes")
    p.set_defaults(func=run_intake)

    p = sub.add_parser("fit", help="memory fit, GPU count, parallelism and context per card")
    add_slug(p)
    p.add_argument("--cards", nargs="*")
    p.add_argument("--precisions", nargs="*")
    p.set_defaults(func=run_fit)

    p = sub.add_parser("support", help="engine support for the architecture and quantization")
    add_slug(p)
    p.add_argument("--from-source", action="store_true", help="offline: read local vllm/sglang checkouts")
    p.add_argument("--host", help="run the registry probe on this host (inside the engine env)")
    p.add_argument("--engine", help="engine to probe on --host")
    p.add_argument("--print-probe", action="store_true", help="print the probe command and exit")
    p.add_argument("--allow-users-box", action="store_true", help="permit a host marked owner: user")
    p.set_defaults(func=run_support)

    p = sub.add_parser("kernels", help="Layer 1 coverage, missing-cell sweep files, winners -> engine flags")
    add_slug(p)
    p.set_defaults(func=run_kernels)

    p = sub.add_parser("balance", help="MoE expert-load imbalance (gamma) and the EPLB decision")
    add_slug(p)
    p.add_argument("--log", help="vLLM log with EPLB balancedness lines (default balance/eplb.log)")
    p.add_argument("--counts", help="per-expert token counts JSON (default balance/expert_counts.json)")
    p.add_argument("--gpus", type=int, default=None, help="EP size the measurement ran at")
    p.add_argument("--precision", default="bf16")
    p.add_argument("--redundant", type=int, default=16)
    p.set_defaults(func=run_balance)

    p = sub.add_parser("candidates", help="pruned, ranked candidate list")
    add_slug(p)
    p.add_argument("--cap", type=int, default=CAND.DEFAULT_CAP)
    p.set_defaults(func=run_candidates)

    p = sub.add_parser("emit", help="catalog options from measured bench runs")
    add_slug(p)
    p.set_defaults(func=run_emit)


# ---- intake ----------------------------------------------------------------------------------

def run_intake(args) -> int:
    d = run_dir(args)
    hf = read_json(d / "hf.json") or {}
    if args.config:
        cfg = json.loads(Path(args.config).read_text())
    elif hf.get("config"):
        cfg = hf["config"]
    elif hf.get("config_path"):
        cfg = json.loads(Path(hf["config_path"]).read_text())
    else:
        raise SystemExit(f"no config: pass --config or run `hf resolve` (missing {d / 'hf.json'})")
    total = hf.get("safetensors_total_bytes")
    if total is None and hf.get("files"):
        total = sum(f.get("size") or 0 for f in hf["files"] if str(f.get("path", "")).endswith(".safetensors")) or None
    if args.index:
        total = (json.loads(Path(args.index).read_text()).get("metadata") or {}).get("total_size", total)
    prof = build_profile(cfg, safetensors_total_bytes=total, repo=hf.get("repo"))
    tens = _tensors(args, d, hf)
    if tens:
        attach_tensors(prof, tens["patterns"], f"{tens['repo']}@{tens['revision']}, {tens['shards']} shard headers")
    prof["checkpoints"] = checkpoints_from(d, prof, hf, total)
    write_json(d / "profile.json", prof)
    pr = prof.get("params") or {}
    line = (f"{slug_of(args)}: {prof['architecture']} {prof['attention'].get('kind')} "
            f"{'MoE' if prof.get('is_moe') else 'dense'} total {pr.get('total', 0) / 1e9:.2f}B "
            f"active {pr.get('active', 0) / 1e9:.2f}B class_known={prof['class_known']}")
    ck = pr.get("checkpoint")
    if ck:
        line += (f"\n  safetensors headers: text {ck['total'] / 1e9:.2f}B active {ck['active'] / 1e9:.2f}B "
                 f"mtp {ck['mtp'] / 1e9:.2f}B vision {ck['vision'] / 1e9:.2f}B")
    return report(args, line, prof)


def _tensors(args, d: Path, hf: dict) -> dict | None:
    """tensors.json (collapsed safetensors headers) for the pinned revision: reuse it, or fetch with --tensors."""
    f = d / "tensors.json"
    have = read_json(f)
    if have and have.get("revision") == hf.get("revision") and have.get("repo") == hf.get("repo"):
        return have
    if not getattr(args, "tensors", False):
        return None
    shards = sorted({str(x.get("name") or x.get("path")) for x in (hf.get("files") or [])
                     if str(x.get("name") or x.get("path") or "").endswith(".safetensors")})
    if not (hf.get("repo") and hf.get("revision") and shards):
        raise SystemExit(f"--tensors needs repo, revision and the safetensors file list in {d / 'hf.json'}")
    from .. import hf_api
    headers = hf_api.safetensors_headers(hf["repo"], hf["revision"], shards)
    doc = {"repo": hf["repo"], "revision": hf["revision"], "shards": len(shards), "tensors": len(headers),
           "patterns": tensor_patterns(headers)}
    write_json(f, doc)
    return doc


def _hf_bytes(rec: dict) -> int | None:
    t = rec.get("safetensors_total_bytes") or rec.get("weights_bytes")
    if t is None and rec.get("files"):
        t = sum((f.get("size") or 0) for f in rec["files"]
                if str(f.get("path") or f.get("name") or "").endswith(".safetensors")) or None
    return t


def checkpoints_from(d: Path, prof: dict, hf: dict, main_total: int | None) -> dict:
    """precision -> {repo, revision, safetensors_total_bytes, quantization} for the main repo and every
    hf-<precision>.json a per-precision checkpoint wrote (see `hf resolve` with a batch)."""
    out = {}
    main_prec = CAND.checkpoint_precision(prof)
    out[main_prec] = {"repo": hf.get("repo"), "revision": hf.get("revision"),
                      "safetensors_total_bytes": main_total, "quantization": prof.get("quantization"), "main": True}
    for f in sorted(d.glob("hf-*.json")):
        prec = f.stem[len("hf-"):]
        rec = read_json(f) or {}
        if rec.get("status") not in (None, "ok") or not rec.get("config"):
            out[prec] = {"repo": rec.get("repo"), "status": rec.get("status"), "reason": rec.get("reason")}
            continue
        sub = build_profile(rec["config"], safetensors_total_bytes=_hf_bytes(rec), repo=rec.get("repo"))
        out[prec] = {"repo": rec.get("repo"), "revision": rec.get("revision"), "safetensors_total_bytes": _hf_bytes(rec),
                     "quantization": sub.get("quantization"), "native_precision": CAND.checkpoint_precision(sub),
                     "main": False}
    return out


# ---- fit -------------------------------------------------------------------------------------

def run_fit(args) -> int:
    d = run_dir(args)
    prof = need(d / "profile.json", "intake")
    b = batch_record(batch_of(args))
    m = model_entry(batch_of(args), slug_of(args))
    cards = args.cards or b["cards"]
    precs = args.precisions or m["precisions"]
    doc = FIT.fit_model(prof, cards, precs)
    write_json(d / "fit.json", doc)
    lines = [f"{r['card']} {r['precision']} kv={r['kv_cache_dtype']}: " +
             (f"min {r['min_gpus']} GPU(s), {len(r['configs'])} layouts" if r["fits"] else f"does not fit ({r.get('reason')})")
             for r in doc.get("results", [])]
    return report(args, "\n".join(lines) or doc.get("reason", ""), doc)


# ---- support ---------------------------------------------------------------------------------

def run_support(args) -> int:
    d = run_dir(args)
    prof = need(d / "profile.json", "intake")
    arch = prof["architecture"]
    qf = (prof.get("quantization") or {}).get("format")
    existing = read_json(d / "support.json") or {"records": []}
    if args.print_probe:
        print(SUP.probe_command(args.engine or "vllm", arch, qf))
        return 0
    if args.from_source:
        recs = SUP.from_source(arch, qf)
    elif args.host and args.engine:
        from .. import execution, remote  # PART A
        host = execution.resolve_host(args.host)
        env_rec = execution.env_record(host, args.engine)
        if env_rec is None or not env_rec.get("ok"):
            raise SystemExit(f"no working env for {args.engine} on {host.name}: run `env create {args.engine}` first")
        if env_rec.get("runtime") in ("docker", "podman"):
            raise SystemExit(f"support --host does not yet probe inside a {env_rec['runtime']} env "
                              f"({args.engine} on {host.name}); use --from-source or probe by hand")
        python = env_rec.get("python") or f"{env_rec['venv'].rstrip('/')}/bin/python"
        r = remote.run(args.host, SUP.probe_command(args.engine, arch, qf, python=python), timeout_s=600,
                        allow_users_box=args.allow_users_box)
        rec = SUP.parse_probe(r.stdout, r.stderr, r.rc)
        rec.update(engine=args.engine, arch=arch, host=args.host)
        recs = [rec]
    else:
        raise SystemExit("pass --from-source, or --host and --engine")
    keep = [r for r in existing["records"] if not any(r.get("engine") == n.get("engine") and r.get("method") == n.get("method") for n in recs)]
    doc = {"architecture": arch, "quant_format": qf, "records": keep + recs}
    write_json(d / "support.json", doc)
    return report(args, "; ".join(f"{r['engine']}:{r.get('method')}={r.get('supported')}" for r in recs), doc)


# ---- kernels ---------------------------------------------------------------------------------

def run_kernels(args) -> int:
    d = run_dir(args)
    prof = need(d / "profile.json", "intake")
    fit = need(d / "fit.json", "fit")
    b = batch_record(batch_of(args))
    knobs = K.app_knobs()
    results = []
    for r in fit.get("results", []):
        if not r["fits"]:
            continue
        vendor = vendor_of(r["card"])
        gmin = min(c["gpus"] for c in r["configs"])
        # Only the GPU counts `candidates` keeps (the minimum and twice it).
        layouts = sorted({(c["tp"], c["ep"]) for c in r["configs"] if c["gpus"] in (gmin, 2 * gmin)})
        for engine in b["engines"].get(vendor, []):
            for tp, ep in layouts:
                results.append(K.analyse(prof, slug_of(args), r["card"], engine, r["precision"], r["kv_cache_dtype"], tp, ep, knobs=knobs))
    doc = K.write_outputs(d, results)
    covered = sum(len(s["covered"]) for r in doc["results"] for s in r["stacks"] if isinstance(s.get("covered"), list))
    return report(args, f"{len(doc['results'])} card/engine/precision/layout combinations; {covered} covered cells; "
                        f"sweep files: {', '.join(doc['sweep_files']) or 'none'}", doc)


# ---- balance ---------------------------------------------------------------------------------

def run_balance(args) -> int:
    d = run_dir(args)
    prof = need(d / "profile.json", "intake")
    log_text, counts = BAL.load_inputs(d)
    if args.log:
        log_text = Path(args.log).read_text()
    if args.counts:
        counts = json.loads(Path(args.counts).read_text())
    doc = BAL.analyse(prof, log_text=log_text, counts_doc=counts, precision=args.precision)
    if doc.get("status") == "done":
        doc["recommendation"] = BAL.recommend(prof, gammas=doc["gammas"], precision=args.precision,
                                              gpus=args.gpus or 0, redundant=args.redundant,
                                              kv_budget_bytes=None, kv_required_bytes=None)
    write_json(d / "balance.json", doc)
    rec = doc.get("recommendation") or {}
    return report(args, f"balance: {doc['status']}; " + (rec.get("reason") or doc.get("reason", "")), doc)


# ---- candidates ------------------------------------------------------------------------------

def run_candidates(args) -> int:
    d = run_dir(args)
    doc = CAND.build(profile=need(d / "profile.json", "intake"), batch=batch_record(batch_of(args)),
                     model=model_entry(batch_of(args), slug_of(args)), fit=need(d / "fit.json", "fit"),
                     support=need(d / "support.json", "support"), kernels=read_json(d / "kernels.json"),
                     balance=read_json(d / "balance.json"), cap=args.cap)
    write_json(d / "candidates.json", doc)
    return report(args, f"{len(doc['candidates'])} candidates, {len(doc['rejected'])} rejected (cap {doc['cap_per_card']} per card)", doc)


# ---- emit ------------------------------------------------------------------------------------

def run_emit(args) -> int:
    d = run_dir(args)
    doc = EMIT.emit(d, model_slug=slug_of(args), candidates=need(d / "candidates.json", "candidates"),
                    hf=read_json(d / "hf.json"))
    return report(args, f"{doc['options']} options in {len(doc['groups'])} groups; {len(doc['refused'])} refused "
                        f"(see emit/options.json)", doc)
