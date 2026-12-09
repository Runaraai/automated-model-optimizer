"""`fit`: does a model fit a card, how many GPUs, which parallelism, how much context.

Everything here is arithmetic on the profile. The assumptions are explicit and
returned with every result, so a reader can see why a configuration was judged
to fit, and a measured launch can later prove it wrong.

Weight bytes per parameter (scale overhead included):
  bf16/fp16 2;  fp8 1 + one fp32 scale per 128x128 block (4/16384);
  int8 1 + one fp16 scale per output channel (ignored, <0.1%);
  nvfp4 0.5 + one fp8 scale per 16 values = 0.5625;  mxfp4 0.5 + one e8m0 scale per 32 = 0.53125;
  int4 (group 128, fp16 scale) 0.5 + 2/128 = 0.515625.
Which weights a precision applies to:
  fp8/int8   : every linear layer (attention, linear attention, dense FFN, experts, shared experts)
  4-bit      : FFN weights only (dense FFN, experts, shared experts); attention stays bf16
  always bf16: embeddings, lm_head, router, DSA indexer
KV cache bytes per token per full-attention layer (kv dtype bytes b):
  GQA/MHA 2*kv_heads*head_dim*b;  MLA (kv_lora_rank + rope_dim)*b;  DSA adds index_head_dim*1 + 4 (fp8 key + fp32 scale)
Per-sequence constant state:
  sliding-window layer: window * 2*kv_heads*head_dim*b
  linear-attention (GDN) layer: nv*dk*dv*4 (fp32 recurrent state) + (conv-1)*(2*nk*dk + nv*dv)*2
Memory per GPU: usable = memory * gpu_memory_utilization (0.90);
  workspace reserve = 3 GiB + 2% of memory (activations at ~8k batched tokens, CUDA graphs, comm buffers);
  KV budget = usable - weights per GPU - workspace.
"""
from __future__ import annotations

import math

from .cards import load_cards

GiB = 1024 ** 3
BYTES_PER_PARAM = {
    "bf16": 2.0, "fp16": 2.0, "fp8": 1.0 + 4 / 16384, "int8": 1.0,
    "nvfp4": 0.5625, "mxfp4": 0.53125, "int4": 0.515625,
}
KV_DTYPE_BYTES = {"bf16": 2, "fp16": 2, "auto": 2, "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1}
FOUR_BIT = {"nvfp4", "mxfp4", "int4"}
ALWAYS_BF16 = ("embed", "lm_head", "router", "dsa_indexer")
ASSUMPTIONS = {
    "gpu_memory_utilization": 0.90,
    "workspace_fixed_bytes": 3 * GiB,
    "workspace_fraction_of_memory": 0.02,
    "min_context_tokens": 4096,
    "gpu_counts": [1, 2, 4, 8],
}


def weight_bytes(profile: dict, precision: str) -> dict:
    """Bytes of weights by parameter group under `precision`, plus the total."""
    if precision not in BYTES_PER_PARAM:
        raise ValueError(f"unknown precision {precision!r}")
    groups = profile["params"]["groups"]
    out = {}
    for g, n in groups.items():
        if g in ALWAYS_BF16:
            bpp = 2.0
        elif precision in FOUR_BIT and g in ("attention", "linear_attention"):
            bpp = 2.0
        else:
            bpp = BYTES_PER_PARAM[precision]
        out[g] = int(n * bpp)
    out["total"] = sum(out.values())
    return out


def kv_bytes(profile: dict, kv_dtype: str = "bf16") -> dict:
    """Whole-model KV bytes: per token (grows with context) and per sequence (constant state)."""
    b = KV_DTYPE_BYTES[kv_dtype]
    a = profile["attention"]
    lt = profile["layer_types"]
    full, sliding, linear = lt["full"], lt["sliding"], lt["linear"]
    if a["kind"].endswith("mla") or a["kind"].endswith("mla_dsa") or "mla" in a["kind"]:
        per_layer_tok = (a["kv_lora_rank"] + a["qk_rope_head_dim"]) * b
    else:
        per_layer_tok = 2 * a["kv_heads"] * a["head_dim"] * b
    idx = (a["dsa"]["index_head_dim"] * 1 + 4) if a.get("dsa") else 0
    per_token = full * (per_layer_tok + idx)
    per_seq = 0
    if sliding:
        per_seq += sliding * a["sliding_window"] * per_layer_tok
    if linear:
        L = a["linear"]
        nk, nv, dk, dv, conv = L["num_k_heads"], L["num_v_heads"], L["head_k_dim"], L["head_v_dim"], L["conv_kernel"]
        per_seq += linear * (nv * dk * dv * 4 + (conv - 1) * (2 * nk * dk + nv * dv) * 2)
    return {"per_token": per_token, "per_sequence": per_seq, "kv_dtype": kv_dtype, "per_layer_token": per_layer_tok}


def _parallel_sets(profile: dict, g: int, precision: str) -> list[dict]:
    """Parallelism layouts on g GPUs that the geometry allows, each with the reason it is allowed."""
    a, moe = profile["attention"], profile.get("moe")
    heads = a.get("q_heads") or profile["num_heads"]
    kv = a.get("kv_heads")
    sets = []

    def tp_ok():
        if heads % g:
            return f"{heads} attention heads not divisible by {g}"
        if kv and not (kv % g == 0 or g % kv == 0):
            return f"{kv} KV heads neither divide nor are divided by {g}"
        if a.get("linear"):
            L = a["linear"]
            if L["num_k_heads"] % g or L["num_v_heads"] % g:
                return f"linear-attention heads {L['num_k_heads']}/{L['num_v_heads']} not divisible by {g}"
        return None

    if g == 1:
        return [{"layout": "single", "tp": 1, "ep": 1, "pp": 1, "dp_attention": False}]
    why = tp_ok()
    if why is None:
        tp_reason = None
        if moe:
            mi = moe["moe_intermediate_size"]
            q = profile.get("quantization") or {}
            blk = (q.get("weight_block_size") or [None, None])[1] if precision == "fp8" else None
            if mi % g:
                tp_reason = f"expert intermediate {mi} not divisible by {g}"
            elif blk and (mi // g) % blk:
                tp_reason = f"expert intermediate {mi}/{g} not a multiple of the fp8 block {blk}"
        if tp_reason is None:
            sets.append({"layout": "tp", "tp": g, "ep": 1, "pp": 1, "dp_attention": False})
        if moe and moe["num_experts"] % g == 0:
            sets.append({"layout": "tp+ep", "tp": g, "ep": g, "pp": 1, "dp_attention": False})
    if moe and moe["num_experts"] % g == 0:
        sets.append({"layout": "dp_attention+ep", "tp": 1, "ep": g, "pp": 1, "dp_attention": True})
    if profile["num_layers"] >= g:
        sets.append({"layout": "pp", "tp": 1, "ep": 1, "pp": g, "dp_attention": False})
    return sets


def _per_gpu(profile: dict, w: dict, kv: dict, ps: dict, g: int) -> tuple[int, float, float]:
    """(weight bytes, KV bytes per token, KV bytes per sequence) on the most loaded GPU."""
    experts = w.get("experts", 0)
    non_expert = w["total"] - experts
    a = profile["attention"]
    mla = "mla" in a["kind"]
    if ps["layout"] == "single":
        return w["total"], kv["per_token"], kv["per_sequence"]
    if ps["layout"] in ("tp", "tp+ep"):
        weights = w["total"] / g
        kvh = a.get("kv_heads")
        frac = 1.0 if mla else (max(kvh / g, 1) / kvh if kvh else 1 / g)
        return int(weights), kv["per_token"] * frac, kv["per_sequence"] / g
    if ps["layout"] == "dp_attention+ep":
        # Attention, dense layers and embeddings replicated on every rank; experts split.
        return int(non_expert + experts / g), kv["per_token"], kv["per_sequence"]
    if ps["layout"] == "pp":
        body = w["total"] - w["embed"] - w["lm_head"]
        return int(body / g + max(w["embed"], w["lm_head"])), kv["per_token"] / g, kv["per_sequence"] / g
    raise ValueError(ps["layout"])


def fit_card(profile: dict, card: str, precision: str, kv_dtype: str = "bf16", cards: dict | None = None,
             assumptions: dict | None = None) -> dict:
    cards = cards or load_cards()
    A = {**ASSUMPTIONS, **(assumptions or {})}
    if card not in cards:
        return {"card": card, "precision": precision, "fits": False, "reason": f"unknown card {card}"}
    c = cards[card]
    mem = c["memory_bytes"]
    usable = mem * A["gpu_memory_utilization"]
    workspace = A["workspace_fixed_bytes"] + A["workspace_fraction_of_memory"] * mem
    w = weight_bytes(profile, precision)
    ck = (profile.get("checkpoints") or {}).get(precision) or {}
    real = ck.get("safetensors_total_bytes")
    w_source = "computed from the geometry (module docstring)"
    if real:
        # The checkpoint that serves this precision is known: its bytes on disk win over the formula.
        # Groups keep their computed proportions, scaled to the real total.
        f = real / w["total"]
        w = {g: int(v * f) for g, v in w.items() if g != "total"}
        w["total"] = sum(w.values())
        w_source = f"checkpoint {ck.get('repo')} safetensors bytes ({real})"
    kv = kv_bytes(profile, kv_dtype)
    maxpos = profile.get("max_position_embeddings") or 0
    configs, rejected = [], []
    for g in A["gpu_counts"]:
        if g > c.get("gpus_per_node", 8):
            continue
        for ps in _parallel_sets(profile, g, precision):
            wg, kv_tok, kv_seq = _per_gpu(profile, w, kv, ps, g)
            budget = usable - wg - workspace
            rec = {**ps, "gpus": g, "weights_per_gpu_gib": round(wg / GiB, 2), "kv_budget_per_gpu_gib": round(budget / GiB, 2)}
            if budget <= 0:
                rejected.append({**rec, "reason": "weights and workspace exceed usable memory"})
                continue
            tokens_per_gpu = (budget - kv_seq) / kv_tok if kv_tok else math.inf
            replicas_of_kv = g if ps["dp_attention"] else 1
            rec["kv_tokens_per_gpu"] = int(tokens_per_gpu) if math.isfinite(tokens_per_gpu) else None
            rec["kv_tokens_total"] = int(tokens_per_gpu * replicas_of_kv) if math.isfinite(tokens_per_gpu) else None
            single = tokens_per_gpu  # one sequence lives on one attention rank
            rec["max_context"] = int(min(single, maxpos)) if maxpos else int(single)
            if rec["max_context"] < A["min_context_tokens"]:
                rejected.append({**rec, "reason": f"room for only {rec['max_context']} tokens of context (< {A['min_context_tokens']})"})
                continue
            configs.append(rec)
    out = {
        "card": card, "precision": precision, "kv_cache_dtype": kv_dtype,
        "memory_gib": round(mem / GiB, 2), "memory_source": c.get("memory_source"),
        "weights_total_gib": round(w["total"] / GiB, 2), "weights_source": w_source,
        "kv_bytes_per_token": kv["per_token"], "kv_bytes_per_sequence": kv["per_sequence"],
        "fits": bool(configs), "min_gpus": min((x["gpus"] for x in configs), default=None),
        "configs": configs, "rejected": rejected, "assumptions": A,
    }
    if not configs:
        out["reason"] = ("needs more than one node of " + card) if rejected else "no parallel layout is valid for this geometry"
    return out


def fit_model(profile: dict, cards: list[str], precisions: list[str], kv_dtypes=("bf16", "fp8")) -> dict:
    if not profile.get("params"):
        return {"fits_anywhere": False, "reason": "profile has no parameter counts", "results": []}
    results = [fit_card(profile, c, p, k) for c in cards for p in precisions for k in kv_dtypes]
    return {"fits_anywhere": any(r["fits"] for r in results), "results": results}
