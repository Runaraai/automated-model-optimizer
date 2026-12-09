"""`candidates`: the pruned, ranked list of configurations worth launching.

Inputs are the model's fit.json, support.json, kernels.json and balance.json plus the batch's
cards and engines and config/versions.yaml. Nothing here claims one candidate is faster than
another: the ranking only orders what to TRY first (fewest GPUs, known support, the
checkpoint's own precision, simplest layout). `bench` decides.

Ranking key, in order:
  1. GPUs per replica (fewer first)            4. KV cache dtype (bf16 before fp8)
  2. support known True before unknown         5. layout (single, tp, tp+ep, dp_attention+ep, pp)
  3. checkpoint-native precision first         6. engine order as listed in the batch
Minimal-GPU candidates: per (engine, precision, kv dtype) the smallest GPU count that fits.
A per-(card, precision) cap (default 6) keeps the best-ranked of them, so every requested
precision gets its own slots (bf16 never crowds out the fp8 checkpoint, or the reverse).

Wider layouts, for the parallelism comparison at equal GPU count (DESIGN "Before and after"):
on each card, for the checkpoint-native precision with bf16 KV (the simplest config, so the
parallelism effect is isolated), each engine that supports them gets
  - TP at twice the minimal GPU count (one replica, more KV per sequence), and
  - DP x2 of the minimal layout (two replicas behind the engine's own data-parallel balancer:
    vLLM --data-parallel-size, SGLang --dp-size; TRT-LLM/ATOM have no mapped DP for this yet),
when twice the minimal count fits on one node. They are not subject to the cap; at most 2 per
engine per card. Larger layouts are rejected with that reason.

A precision with a dedicated checkpoint in the batch (models[].checkpoints) is served from that
repo (no load-time quantization flag); otherwise only engines that quantize at load time
(ONLINE_QUANT) can produce it from the main checkpoint.

Each candidate carries both the analysis fields (parallel, engine_version) and the execution
fields amo/engines.py reads: version, vendor, model {repo, revision}, parallelism {tp, pp, dp,
ep, dp_attention, eplb}, engine_kwargs (flags only; parallelism is never inside engine_kwargs).
"""
from __future__ import annotations

from ._compat import load_yaml, repo_root
from .cards import vendor_of

DEFAULT_CAP = 6
LAYOUT_ORDER = ["single", "tp", "dp", "tp+ep", "dp_attention+ep", "pp"]
ENGINE_LAYOUTS = {
    "vllm": {"single", "tp", "tp+ep", "dp_attention+ep", "pp"},
    "sglang": {"single", "tp", "tp+ep", "dp_attention+ep", "pp"},
    "trtllm": {"single", "tp", "tp+ep", "dp_attention+ep", "pp"},
    "atom": {"single", "tp"},
    "vllm_tpu": {"single", "tp"},
    "sgl_jax": {"single", "tp"},
    "vllm_neuron": {"single", "tp"},
}
# Precisions an engine can produce from a bf16 checkpoint at load time; everything else
# needs a pre-quantized checkpoint repository.
ONLINE_QUANT = {"vllm": {"fp8"}, "sglang": {"fp8"}, "trtllm": set(), "atom": set()}


def checkpoint_precision(profile: dict) -> str:
    q = profile.get("quantization") or {}
    return {"fp8_block": "fp8", "fp8": "fp8", "mxfp4": "mxfp4", "nvfp4": "nvfp4", "awq": "int4", "gptq": "int4"}.get(q.get("format"), "bf16")


def parallel_kwargs(engine: str, cfg: dict) -> dict:
    tp, ep, pp, dp = cfg["tp"], cfg["ep"], cfg["pp"], cfg["dp_attention"]
    if engine in ("vllm", "vllm_tpu", "vllm_neuron"):
        if dp:
            return {"tensor_parallel_size": 1, "data_parallel_size": cfg["gpus"], "enable_expert_parallel": True}
        kw = {"tensor_parallel_size": tp}
        if ep > 1:
            kw["enable_expert_parallel"] = True
        if pp > 1:
            kw["pipeline_parallel_size"] = pp
        return kw
    if engine in ("sglang", "sgl_jax"):
        if dp:
            return {"tp_size": cfg["gpus"], "dp_size": cfg["gpus"], "enable_dp_attention": True, "ep_size": cfg["gpus"]}
        kw = {"tp_size": tp}
        if ep > 1:
            kw["ep_size"] = ep
        if pp > 1:
            kw["pp_size"] = pp
        return kw
    if engine == "trtllm":
        kw = {"tp_size": cfg["gpus"] if dp else tp, "moe_ep_size": ep, "pp_size": pp}
        if dp:
            kw["enable_attention_dp"] = True
        return kw
    return {"tensor_parallel_size": tp}


def load_versions() -> dict:
    """config/versions.yaml (PART A). Accepts {vendor: {engine: {...}}} or {engines: [...]}."""
    y = load_yaml(repo_root() / "config" / "versions.yaml")
    if y is None:
        return {"_missing": True}
    out: dict = {}
    pins = y.get("pins") if isinstance(y.get("pins"), list) else y.get("engines") if isinstance(y.get("engines"), list) else None
    if pins is not None:
        # PART A's shape: a list of pins. Keep the `default: true` pin per vendor+engine, else the first one.
        for e in pins:
            if not isinstance(e, dict):
                continue
            slot = out.setdefault(e.get("vendor"), {})
            cur = slot.get(e.get("engine"))
            if cur is None or (e.get("default") and not cur.get("default")):
                rec = dict(e)
                inst = rec.get("install") or {}
                rec.setdefault("image", rec.get("verified_image") or inst.get("image"))
                slot[e.get("engine")] = rec
    else:
        for vendor, engines in y.items():
            if isinstance(engines, dict):
                for eng, rec in engines.items():
                    if isinstance(rec, dict):
                        out.setdefault(vendor, {})[eng] = rec
    return out


def _support_for(support: dict, engine: str) -> dict | None:
    recs = support.get("records", support) if isinstance(support, dict) else support
    probe = [r for r in recs if r.get("engine") == engine and r.get("method") == "probe"]
    src = [r for r in recs if r.get("engine") == engine]
    return (probe or src or [None])[0]


def _kernel_choice(kernels: dict, card: str, engine: str, precision: str, kv: str, tp: int, ep: int,
                   version: str | None = None) -> dict:
    for r in (kernels or {}).get("results", []):
        if (r["card"], r["engine"], r["precision"], r["kv_cache_dtype"], r["tp"], r.get("ep", 1)) != (card, engine, precision, kv, tp, ep):
            continue
        # Prefer a stack measured on the pinned engine; else the stack with the most coverage.
        stacks = sorted(r["stacks"], key=lambda s: (0 if version and s.get("engine_version_measured") == version else 1,
                                                    -len(s.get("covered") or [])))
        if not stacks or not stacks[0].get("stack"):
            return {"flags": {}, "alternatives": {}, "stack": None, "note": "no Layer 1 data for this card and engine"}
        s = stacks[0]
        mismatch = bool(version and s.get("engine_version_measured") and s["engine_version_measured"] != version)
        flags = {k: v["value"] for k, v in (s.get("flags") or {}).items()}
        alts = {}
        for knob, vals in (s.get("varies_by_regime") or {}).items():
            ranked = sorted(vals.items(), key=lambda kv_: (-kv_[1], kv_[0]))
            flags[knob] = ranked[0][0]
            alts[knob] = [v for v, _ in ranked[1:]]
        return {"flags": flags, "alternatives": alts, "stack": s["stack"],
                "engine_version_measured": s.get("engine_version_measured"),
                "version_mismatch": mismatch,
                "note": "; ".join(x for x in (
                    "majority winner across Layer 1 regimes; alternatives are for `tune`" if alts else "",
                    f"Layer 1 measured {engine} {s.get('engine_version_measured')}, candidate pins {version}: "
                    "re-check the winners on the pinned version" if mismatch else "") if x)}
    return {"flags": {}, "alternatives": {}, "stack": None, "note": "kernels not analysed for this tp/ep"}


DP_ENGINES = {"vllm", "sglang"}


def build(*, profile: dict, batch: dict, model: dict, fit: dict, support: dict, kernels: dict | None,
          balance: dict | None, versions: dict | None = None, cap: int = DEFAULT_CAP) -> dict:
    from .cards import load_cards
    versions = versions if versions is not None else load_versions()
    gpn = {cid: (rec.get("gpus_per_node") or 8) for cid, rec in load_cards().items()}
    native = checkpoint_precision(profile)
    engines_order = [e for v in batch["engines"].values() for e in v]
    kept, rejected = [], []
    for card in batch["cards"]:
        vendor = vendor_of(card)
        for engine in batch["engines"].get(vendor, []):
            sup = _support_for(support, engine)
            sup_state = None if sup is None else sup.get("supported")
            if sup_state is False:
                rejected.append({"card": card, "engine": engine, "reason": f"unsupported: {sup.get('refusal')}"})
                continue
            vrec = (versions.get(vendor) or {}).get(engine) if not versions.get("_missing") else None
            if versions.get("_missing"):
                version, image, vnote = None, None, "config/versions.yaml missing"
            elif vrec is None:
                rejected.append({"card": card, "engine": engine, "reason": "no pinned version in config/versions.yaml"})
                continue
            elif vrec.get("verified") is False:
                rejected.append({"card": card, "engine": engine, "reason": f"pinned {vrec.get('version')} not verified (run `versions verify`)"})
                continue
            else:
                version, image, vnote = vrec.get("version"), vrec.get("image") or vrec.get("wheel"), ""
            for precision in model["precisions"]:
                ck = (model.get("checkpoints") or {}).get(precision)
                pck = (profile.get("checkpoints") or {}).get(precision) or {}
                if ck:
                    ck_repo, ck_rev = ck["repo"], pck.get("revision") or ck.get("revision")
                else:
                    ck_repo = model["repo"]
                    ck_rev = ((profile.get("checkpoints") or {}).get(native) or {}).get("revision") or model.get("revision")
                dedicated = bool(ck) or precision == native
                if not dedicated and precision not in ONLINE_QUANT.get(engine, set()):
                    rejected.append({"card": card, "engine": engine, "precision": precision,
                                     "reason": f"checkpoint is {native}; {engine} cannot make {precision} at load time: needs a pre-quantized checkpoint repo"})
                    continue
                for kv in ("bf16", "fp8"):
                    fr = next((r for r in fit["results"] if (r["card"], r["precision"], r["kv_cache_dtype"]) == (card, precision, kv)), None)
                    if fr is None or not fr["fits"]:
                        rejected.append({"card": card, "engine": engine, "precision": precision, "kv_cache_dtype": kv,
                                         "reason": (fr or {}).get("reason", "no fit result")})
                        continue
                    allowed = [c for c in fr["configs"] if c["layout"] in ENGINE_LAYOUTS.get(engine, {"single", "tp"})]
                    if not allowed:
                        rejected.append({"card": card, "engine": engine, "precision": precision, "kv_cache_dtype": kv,
                                         "reason": f"{engine} supports none of the layouts that fit"})
                        continue
                    gmin = min(c["gpus"] for c in allowed)
                    wide_ok = dedicated and precision == native and kv == "bf16"
                    expanded = list(allowed)
                    if wide_ok and engine in DP_ENGINES and 2 * gmin <= gpn.get(card, 8):
                        for c in allowed:
                            if c["gpus"] == gmin and c["layout"] in ("single", "tp"):
                                expanded.append({**c, "layout": "dp", "gpus": 2 * gmin, "dp": 2,
                                                 "kv_tokens_total": (c.get("kv_tokens_total") or 0) * 2 or None})
                    for c in expanded:
                        base = {"card": card, "engine": engine, "precision": precision, "kv_cache_dtype": kv,
                                "gpus": c["gpus"], "layout": c["layout"]}
                        wider = c["gpus"] == 2 * gmin and c["layout"] in ("tp", "dp")
                        if c["gpus"] != gmin and not (wider and wide_ok):
                            rejected.append({**base, "reason": f"larger than needed (kept {gmin} GPUs; wider TP/DP layouts are kept "
                                                               f"only for the native precision with bf16 KV)"})
                            continue
                        kc = _kernel_choice(kernels, card, engine, precision, kv, c["tp"], c["ep"], version)
                        kw = dict(kc["flags"])
                        if kv == "fp8":
                            kw["kv_cache_dtype"] = "fp8" if engine != "sglang" else "fp8_e4m3"
                        if not dedicated:
                            kw["quantization"] = precision
                        if profile.get("trust_remote_code"):
                            kw["trust_remote_code"] = True
                        eplb = None
                        if c["ep"] > 1 or c["dp_attention"]:
                            eplb = (balance or {}).get("recommendation")
                        why = [f"fits on {c['gpus']} x {card} ({c['layout']}, {c['weights_per_gpu_gib']} GiB weights per GPU, "
                               f"max context {c['max_context']})"]
                        if engine == "trtllm":
                            why.append("the app's catalog does not accept trtllm options yet: results stay internal")
                        confirmed = bool(sup) and sup.get("method") == "probe" and sup_state is True
                        if not confirmed:
                            why.append("support not yet confirmed by a probe in the engine env"
                                       + (" (seen in a source checkout)" if sup_state else ""))
                        par = {"tp": c["tp"], "pp": c["pp"], "dp": c.get("dp", 1),
                               "ep": c["ep"] if c["ep"] > 1 else False, "dp_attention": c["dp_attention"],
                               "eplb": {"enabled": bool((eplb or {}).get("enabled"))} if eplb else {"enabled": False}}
                        kept.append({**base, "engine_version": version, "version": version, "vendor": vendor,
                                     "image": image, "version_note": vnote,
                                     "model": {"repo": ck_repo, "revision": ck_rev},
                                     "checkpoint": "dedicated" if ck else ("main" if dedicated else f"main, quantized to {precision} at load"),
                                     "parallelism": par, "engine_parallel_kwargs": parallel_kwargs(engine, {**c, "dp_attention": c["dp_attention"]}),
                                     "wider": wider,
                                     "parallel": {k: c[k] for k in ("tp", "ep", "pp", "dp_attention")} | {"dp": c.get("dp", 1)},
                                     "max_context": c["max_context"], "kv_tokens_total": c.get("kv_tokens_total"),
                                     "engine_kwargs": kw, "kernel_source": {k: kc[k] for k in kc if k != "flags"},
                                     "eplb": eplb, "requires_quality_gate": kv == "fp8" or precision != native,
                                     "support": sup_state, "support_confirmed": confirmed, "why_kept": why,
                                     "_rank": (c["gpus"], 0 if confirmed else 1, 0 if dedicated else 1,
                                               0 if kv == "bf16" else 1, LAYOUT_ORDER.index(c["layout"]),
                                               engines_order.index(engine) if engine in engines_order else 99)})
    kept.sort(key=lambda x: (x["card"], x["_rank"]))
    chosen: list[dict] = []
    for k in kept:
        if k["wider"]:
            chosen.append(k)                      # the parallelism comparison is not capped (<= 2 per engine per card)
        elif sum(1 for c in chosen if (c["card"], c["precision"]) == (k["card"], k["precision"]) and not c["wider"]) < cap:
            chosen.append(k)
    final = sorted(chosen, key=lambda x: (x["card"], x["_rank"]))
    for k in kept:
        if k not in chosen:
            rejected.append({kk: k[kk] for kk in ("card", "engine", "precision", "kv_cache_dtype", "gpus", "layout")} |
                            {"reason": f"over the per-(card, precision) cap of {cap}"})
    for i, k in enumerate(final):
        k["id"] = i
        k.pop("_rank")
    return {"candidates": final, "rejected": rejected, "cap_per_card": cap, "cap_rule": "per (card, precision) for minimal-GPU "
            "candidates; wider TP/DP layouts (native precision, bf16 KV) are kept uncapped, at most 2 per engine per card",
            "ranking_rule": "GPUs, known support, checkpoint-native precision, bf16 KV, layout simplicity, batch engine order; "
                            "an order to try, not a performance claim"}
