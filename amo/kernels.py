"""`kernels`: map a model to Layer 1 operator geometries, check what Layer 1 has measured on
the target card, write the sweep config for what is missing, and turn measured winners into
engine flags.

Geometry conventions follow ../layer1 (README "Units, shapes and sweeps" and the existing
sweep files): shapes are per tensor-parallel shard (N or K divided by TP the way the engine
shards them), MoE N is the expert intermediate per shard, attention heads are per shard with
KV heads replicated when TP exceeds them.

A Layer 1 winner becomes an engine flag only when its selector knob is one the app's serving
command builder maps (../app-runara-ai/convex/lib/optimizerServing.ts). A winner whose knob
the app cannot express is reported as `no_engine_flag`, never forced into a launch.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from ._compat import read_json, write_json
from .paths import sibling_dir

LAYER1 = sibling_dir("layer1")
APP_SERVING_TS = sibling_dir("app-runara-ai") / "convex/lib/optimizerServing.ts"
FALLBACK_APP_KNOBS = {
    "vllm": {"attention_backend", "moe_backend", "linear_backend", "kv_cache_dtype", "quantization", "dtype", "block_size",
             "max_model_len", "max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "kv_cache_memory_bytes",
             "compilation_config", "seed", "enforce_eager", "enable_prefix_caching", "trust_remote_code", "revision"},
    "sglang": {"attention_backend", "moe_runner_backend", "kv_cache_dtype", "quantization", "dtype", "page_size",
               "mem_fraction_static", "max_total_tokens", "max_running_requests", "context_length", "cuda_graph_bs_decode",
               "cuda_graph_max_bs_decode", "cuda_graph_backend_decode", "stream_interval", "random_seed",
               "disable_cuda_graph", "disable_radix_cache", "trust_remote_code", "revision"},
}
SWEEP_TEMPLATES = {
    "gemm": "gemm.json", "moe": "moe-single.json", "decode_attention": "decode-attn.json",
    "prefill_attention": "prefill-attn.json", "mla_decode": "mla-decode.json", "mla_prefill": "mla-prefill.json",
    "mla_prefill_absorbed": "mla-prefill-absorbed.json", "linear_attention": "qwen35-gdn-tp4.json",
}
IGNORE_IN_MATCH = {"page_size"}


def app_knobs(path: Path = APP_SERVING_TS) -> dict[str, set[str]]:
    """Kwarg names the app maps per engine, read from the TS source (fallback: the copy above)."""
    try:
        text = path.read_text()
    except OSError:
        return {k: set(v) for k, v in FALLBACK_APP_KNOBS.items()}
    out = {}
    for engine, const in (("vllm", "VLLM"), ("sglang", "SGLANG")):
        m = re.search(rf"const {const}: Record<string, Flag> = \{{(.*?)\n\}};", text, re.S)
        out[engine] = set(re.findall(r"^\s*([a-z_]+):\s*\{", m.group(1), re.M)) if m else set(FALLBACK_APP_KNOBS[engine])
    return out


# ---- geometry -------------------------------------------------------------------------------

def geometries(profile: dict, slug: str, tp: int = 1, ep: int = 1, page_size: int = 16) -> list[dict]:
    """Every Layer 1 (unit, geometry) this model needs at TP=tp, EP=ep."""
    a, moe = profile["attention"], profile.get("moe")
    H, hd, heads = profile["hidden_size"], profile.get("head_dim"), profile["num_heads"]
    kv = a.get("kv_heads")
    tag = f"tp{tp}" + (f"ep{ep}" if ep > 1 else "")
    out: list[dict] = []

    def gemm(name, N, K):
        out.append({"unit": "gemm", "name": f"{slug}.{name}.{tag}", "geometry": {"N": int(N), "K": int(K)}})

    if "mla" in a["kind"]:
        ql, kl, nope, rope, vd = a["q_lora_rank"], a["kv_lora_rank"], a["qk_nope_head_dim"], a["qk_rope_head_dim"], a["v_head_dim"]
        hpt = heads // tp
        if ql:
            gemm("q_a", ql, H)
            gemm("q_b", hpt * (nope + rope), ql)
        else:
            gemm("q", hpt * (nope + rope), H)
        gemm("kv_a", kl + rope, H)
        gemm("kv_b", hpt * (nope + vd), kl)
        gemm("o", H, hpt * vd)
        mla_geo = {"q_heads": hpt, "kv_lora_rank": kl, "qk_nope_head_dim": nope, "qk_rope_head_dim": rope,
                   "v_head_dim": vd, "q_lora_rank": ql or 0, "page_size": 64}
        for unit in ("mla_decode", "mla_prefill", "mla_prefill_absorbed"):
            out.append({"unit": unit, "name": f"{slug}.mla.{tag}", "geometry": dict(mla_geo)})
        if a.get("dsa"):
            out.append({"unit": "dsa_sparse_mla", "name": f"{slug}.dsa.{tag}", "geometry": None,
                        "needs_manual": "dsa_sparse_mla geometry needs index_kpool, which config.json does not state; copy it from the engine source"})
    elif a["full_layers"] or a.get("sliding_layers"):
        gate = 2 if a.get("output_gate") else 1
        kv_shard = max(kv // tp, 1) if kv else heads // tp
        gemm("qkv", (heads // tp * gate + 2 * kv_shard) * hd, H)
        gemm("o", H, heads // tp * hd)
        g = {"q_heads": heads // tp, "kv_heads": kv_shard, "head_dim": hd, "page_size": page_size}
        out.append({"unit": "decode_attention", "name": f"{slug}.attn.{tag}", "geometry": dict(g)})
        out.append({"unit": "prefill_attention", "name": f"{slug}.attn.{tag}", "geometry": dict(g)})
    if a.get("linear"):
        L = a["linear"]
        out.append({"unit": "linear_attention", "name": f"{slug}.gdn.{tag}", "geometry": {
            "variant": "gdn", "num_k_heads": L["num_k_heads"] // tp, "num_v_heads": L["num_v_heads"] // tp,
            "head_k_dim": L["head_k_dim"], "head_v_dim": L["head_v_dim"], "conv_kernel": L["conv_kernel"]}})
    if a.get("mamba"):
        M = a["mamba"]
        gemm("mamba.in_proj", (2 * M["d_inner"] + 2 * M["n_groups"] * M["state_size"] + M["num_heads"]) // tp, H)
        gemm("mamba.out_proj", H, M["d_inner"] // tp)
        out.append({"unit": "mamba2", "name": f"{slug}.mamba2.{tag}", "geometry": None,
                    "needs_manual": "no Layer 1 unit for the Mamba-2 chunked scan yet"})
    inter = profile.get("intermediate_size")
    if inter and (not moe or moe["dense_layers"]):
        gemm("gate_up", 2 * inter // tp, H)
        gemm("down", H, inter // tp)
    if moe:
        mi = moe["moe_intermediate_size"]
        e = moe["num_experts"] // ep
        n = mi if ep > 1 else mi // tp
        K = moe.get("expert_input_size") or H
        out.append({"unit": "moe", "name": f"{slug}.moe.{tag}", "geometry": {"experts": e, "top_k": moe["experts_per_token"], "N": n, "K": K}})
        if moe.get("latent_size"):
            gemm("moe.latent_in", moe["latent_size"], H)
            gemm("moe.latent_out", H, moe["latent_size"])
        sh = moe.get("shared_expert_intermediate_size") or (moe["shared_experts"] * mi if moe.get("shared_experts") else 0)
        up = 2 if moe.get("ffn_matrices", 3) == 3 else 1
        if sh:
            gemm("shared.gate_up" if up == 2 else "shared.up", up * sh // tp, H)
            gemm("shared.down", H, sh // tp)
    gemm("lm_head", profile["vocab_size"] // tp, H)
    return out


def l1_precision(unit: str, precision: str, kv_dtype: str, quant_format: str | None) -> list[dict]:
    """Layer 1 precision records that count as a match for this model precision."""
    if unit in ("decode_attention", "prefill_attention", "mla_decode", "mla_prefill", "mla_prefill_absorbed"):
        # Lookups store the KV cache precision under "weights" (sweep files call it "kv").
        kv = {"bf16": "bf16", "fp16": "fp16", "fp8": "fp8_e4m3"}.get(kv_dtype, kv_dtype)
        return [{"weights": kv}]
    if unit == "linear_attention":
        return [{"weights": "bf16"}]
    if precision in ("bf16", "fp16"):
        return [{"weights": precision, "activations": precision, "scheme": "none"}]
    if precision == "fp8":
        schemes = ["block"] if quant_format == "fp8_block" else ["block", "per_channel", "per_tensor"]
        return [{"weights": "fp8_e4m3", "scheme": s} for s in schemes]
    return [{"weights": precision}]


def _prec_match(sig_prec: dict, want: dict) -> bool:
    return all(sig_prec.get(k) == v for k, v in want.items())


def _geo_match(sig_geo: dict, geo: dict) -> bool:
    keys = (set(sig_geo) | set(geo)) - IGNORE_IN_MATCH
    return all(sig_geo.get(k) == geo.get(k) for k in keys)


def stacks_for(card: str, engine: str, root: Path = LAYER1) -> list[Path]:
    base = root / "results" / card
    if not base.exists():
        return []
    return sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith(engine) and (p / "lookup.json").exists())


def coverage(needed: list[dict], lookup: dict, precision: str, kv_dtype: str, quant_format: str | None) -> dict:
    sigs = lookup.get("signatures", [])
    covered, missing = [], []
    for n in needed:
        if n["geometry"] is None:
            missing.append({**n, "reason": n.get("needs_manual", "no geometry")})
            continue
        wants = l1_precision(n["unit"], precision, kv_dtype, quant_format)
        hits = [s for s in sigs if s["unit"] == n["unit"] and _geo_match(s["geometry"], n["geometry"])
                and any(_prec_match(s["precision"], w) for w in wants)]
        if hits:
            covered.append({**n, "signatures": [{"geometry_name": s.get("geometry_name"), "precision": s["precision"],
                                                 "regimes": len(s.get("regimes") or [])} for s in hits], "_sigs": hits})
        else:
            geo_only = [s for s in sigs if s["unit"] == n["unit"] and _geo_match(s["geometry"], n["geometry"])]
            missing.append({**n, "reason": "geometry measured at other precisions only" if geo_only else "geometry not measured",
                            "precisions_wanted": wants})
    return {"covered": covered, "missing": missing}


def winners_to_flags(covered: list[dict], engine: str, knobs: dict[str, set[str]]) -> dict:
    """Aggregate resolved regime winners into per-knob values; split app-mapped from unmapped."""
    by_knob: dict[str, dict] = {}
    no_flag = []
    for c in covered:
        for s in c["_sigs"]:
            for r in s.get("regimes") or []:
                e = r.get("entry") or {}
                if e.get("status") != "resolved":
                    continue
                best = e.get("best") or {}
                sel = best.get("selector")
                where = {"signature": s.get("geometry_name"), "unit": c["unit"], "work_axis": r.get("work_axis"),
                         "range": [r.get("work_size_min_measured"), r.get("work_size_max_measured")],
                         "conditions": r.get("conditions"), "backend": best.get("backend")}
                if not sel or not isinstance(sel, dict):
                    no_flag.append({**where, "reason": "winner has no engine selector (not selectable through the engine)"})
                    continue
                knob, value = sel.get("knob"), sel.get("value")
                if knob not in knobs.get(engine, set()):
                    no_flag.append({**where, "knob": knob, "value": value, "reason": "no_engine_flag: the app does not map this knob"})
                    continue
                k = by_knob.setdefault(knob, {"values": {}})
                k["values"].setdefault(str(value), []).append(where)
    flags, varies = {}, {}
    for knob, d in by_knob.items():
        if len(d["values"]) == 1:
            (v, where), = d["values"].items()
            flags[knob] = {"value": v, "regimes": len(where)}
        else:
            varies[knob] = {v: len(w) for v, w in d["values"].items()}
    return {"flags": flags, "varies_by_regime": varies, "no_engine_flag": no_flag}


def sweep_configs(missing: list[dict], precisions: dict[str, list[dict]] | None = None, root: Path = LAYER1) -> dict[str, dict]:
    """One Layer 1 sweep file per unit for the missing geometries, axes copied from Layer 1's own templates."""
    by_unit: dict[str, list[dict]] = {}
    for m in missing:
        if m["geometry"] is None or m["unit"] not in SWEEP_TEMPLATES:
            continue
        g = {"name": m["name"], **{k: v for k, v in m["geometry"].items() if not (m["unit"] in ("decode_attention", "prefill_attention", "mla_decode", "mla_prefill", "mla_prefill_absorbed") and k == "page_size")}}
        if m["unit"] in ("decode_attention", "prefill_attention"):
            g["page_size"] = m["geometry"].get("page_size", 16)
        lst = by_unit.setdefault(m["unit"], [])
        if g not in lst:
            lst.append(g)
    out = {}
    for unit, geos in by_unit.items():
        tmpl = read_json(root / "configs" / "sweeps" / SWEEP_TEMPLATES[unit]) or {"unit": unit, "seed": 0}
        cfg = copy.deepcopy(tmpl)
        cfg["_README"] = [f"Generated by automated-model_optimizer `onboard kernels` for missing {unit} cells; axes copied from "
                          f"configs/sweeps/{SWEEP_TEMPLATES[unit]}. Review before running."]
        cfg["geometries"] = geos
        if precisions and unit in precisions:
            cfg["precisions"] = precisions[unit]
        out[f"{unit}.json"] = cfg
    return out


def analyse(profile: dict, slug: str, card: str, engine: str, precision: str, kv_dtype: str, tp: int, ep: int = 1,
            root: Path = LAYER1, knobs: dict | None = None) -> dict:
    knobs = knobs or app_knobs()
    needed = geometries(profile, slug, tp, ep)
    qf = (profile.get("quantization") or {}).get("format")
    stacks = stacks_for(card, engine, root)
    res = {"card": card, "engine": engine, "precision": precision, "kv_cache_dtype": kv_dtype, "tp": tp, "ep": ep,
           "needed": [{k: v for k, v in n.items()} for n in needed], "stacks": []}
    if not stacks:
        cov = coverage(needed, {"signatures": []}, precision, kv_dtype, qf)
        res["stacks"].append({"stack": None, "reason": f"no Layer 1 results for {card} under engine {engine}",
                              "covered": 0, "missing": [_strip(m) for m in cov["missing"]]})
        res["missing_for_sweep"] = cov["missing"]
        return res
    best_missing = None
    for sp in stacks:
        lookup = read_json(sp / "lookup.json")
        cov = coverage(needed, lookup, precision, kv_dtype, qf)
        flags = winners_to_flags(cov["covered"], engine, knobs)
        pk = (lookup.get("measured_under") or {}).get("packages") or {}
        res["stacks"].append({
            "stack": sp.name, "engine_version_measured": pk.get(engine), "usable_by_layer2": lookup.get("usable_by_layer2"),
            "built_over_rejected_records": lookup.get("built_over_rejected_records"),
            "covered": [_strip(c) for c in cov["covered"]], "missing": [_strip(m) for m in cov["missing"]], **flags})
        if best_missing is None or len(cov["missing"]) < len(best_missing):
            best_missing = cov["missing"]
    res["missing_for_sweep"] = best_missing or []
    return res


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def write_outputs(run_dir: Path, results: list[dict]) -> dict:
    """kernels.json plus kernels-sweep/<unit>.json (Layer 1 sweep format) for every missing cell."""
    missing = [m for r in results for m in r.pop("missing_for_sweep", [])]
    sweeps = sweep_configs(missing)
    files = []
    for name, cfg in sweeps.items():
        write_json(run_dir / "kernels-sweep" / name, cfg)
        files.append(f"kernels-sweep/{name}")
    doc = {"results": results, "sweep_files": files}
    write_json(run_dir / "kernels.json", doc)
    return doc
