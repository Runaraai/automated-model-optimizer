"""`intake`: turn a Hugging Face config.json into a model profile.

The profile is a geometry, not a guess at performance: layer counts, attention
kind, MoE shape, and parameter counts computed from that geometry. Parameter
groups are kept separate so `fit` can apply a precision only to the weights a
checkpoint actually quantizes.

Counting rules (norms, biases and rotary tables are ignored; they are <0.1%):
  embed     = vocab * hidden;  lm_head = vocab * hidden unless tied
  GQA/MHA   = hidden*heads*hd (x2 with an output gate) + 2*hidden*kv*hd + heads*hd*hidden
  MLA       = q (hidden*q_lora + q_lora*heads*(nope+rope), or hidden*heads*(nope+rope))
              + hidden*(kv_lora+rope) + kv_lora*heads*(nope+v) + heads*v*hidden
  DSA index = q_lora*idx_heads*idx_dim + hidden*idx_dim + hidden*idx_heads
  GDN       = hidden*(2*nk*dk + 2*nv*dv) + hidden*2*nv + conv*(2*nk*dk + nv*dv) + nv*dv*hidden
  dense FFN = 3*hidden*inter (gated)
  MoE layer = experts*3*hidden*moe_inter + router hidden*experts + shared FFN
  active    = everything except the unrouted experts: top_k experts per MoE layer
MTP / next-token-prediction layers are reported separately and excluded from totals.
"""
from __future__ import annotations

from typing import Any

KNOWN_ARCH_PREFIXES = (
    "Llama", "Mistral", "Mixtral", "Qwen2", "Qwen3", "Qwen3_5", "Qwen3Next", "Deepseek", "DeepSeek",
    "Glm", "GLM", "GptOss", "Gemma", "Phi", "Kimi", "MiniMax", "Ernie", "Hunyuan", "Olmo", "Granite",
    "Nemotron", "Cohere", "Step", "Ling", "Bailing",
)


def _text_cfg(cfg: dict) -> dict:
    """Multimodal checkpoints nest the language model under text_config; merge it over the top level."""
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        merged = {k: v for k, v in cfg.items() if k != "text_config"}
        merged.update(tc)
        return merged
    return cfg


def _first(c: dict, *keys, default=None):
    for k in keys:
        if c.get(k) is not None:
            return c[k]
    return default


def _family(arch: str, model_type: str) -> str:
    a = (arch + " " + (model_type or "")).lower()
    for fam in ("qwen3_5", "qwen3next", "qwen3_next", "qwen3", "qwen2", "deepseek", "glm", "gpt_oss", "gptoss", "llama",
                "mixtral", "mistral", "gemma", "phi", "kimi", "minimax", "nemotron", "olmo"):
        if fam in a.replace(" ", ""):
            return {"gptoss": "gpt_oss", "qwen3next": "qwen3_next"}.get(fam, fam)
    return model_type or "unknown"


def _quant(c: dict) -> dict | None:
    q = c.get("quantization_config")
    if not isinstance(q, dict):
        return None
    method = q.get("quant_method") or q.get("quant_algo")
    fmt = None
    m = str(method).lower()
    if m == "fp8":
        fmt = "fp8_block" if q.get("weight_block_size") else "fp8"
    elif m in ("mxfp4", "gpt_oss_mxfp4"):
        fmt = "mxfp4"
    elif "fp4" in m or "nvfp4" in str(q).lower():
        fmt = "nvfp4"
    elif m in ("awq", "gptq", "auto_gptq", "auto_awq"):
        fmt = m.replace("auto_", "")
    elif m == "compressed-tensors":
        fmt = "compressed-tensors"
    return {"method": method, "format": fmt or m, "weight_block_size": q.get("weight_block_size"),
            "bits": q.get("bits"), "group_size": q.get("group_size"),
            "modules_not_converted": q.get("modules_to_not_convert") or q.get("ignore") or []}


def build_profile(cfg: dict, *, safetensors_total_bytes: int | None = None, repo: str | None = None) -> dict:
    raw = cfg
    c = _text_cfg(cfg)
    archs = raw.get("architectures") or c.get("architectures") or []
    arch = archs[0] if archs else ""
    model_type = c.get("model_type") or raw.get("model_type") or ""
    notes: list[str] = []

    hidden = _first(c, "hidden_size", "d_model", "n_embd")
    layers = _first(c, "num_hidden_layers", "n_layer", "num_layers")
    heads = _first(c, "num_attention_heads", "n_head")
    kv = _first(c, "num_key_value_heads", default=heads)
    vocab = _first(c, "vocab_size")
    hd = _first(c, "head_dim", default=(hidden // heads) if hidden and heads else None)
    inter = _first(c, "intermediate_size", "ffn_hidden_size")
    tied = bool(_first(c, "tie_word_embeddings", default=raw.get("tie_word_embeddings", False)))

    prof: dict[str, Any] = {
        "repo": repo, "architecture": arch, "architectures": archs, "model_type": model_type,
        "family": _family(arch, model_type),
        "class_known": bool(arch) and arch.startswith(KNOWN_ARCH_PREFIXES) and None not in (hidden, layers, heads, vocab),
        "hidden_size": hidden, "num_layers": layers, "num_heads": heads, "num_kv_heads": kv, "head_dim": hd,
        "vocab_size": vocab, "intermediate_size": inter, "tied_embeddings": tied,
        "max_position_embeddings": _first(c, "max_position_embeddings", "seq_length", "n_positions"),
        "rope_scaling": _first(c, "rope_scaling", "rope_parameters"),
        "quantization": _quant(c) or _quant(raw),
        "trust_remote_code": bool(raw.get("auto_map") or c.get("auto_map")),
        "multimodal": isinstance(raw.get("vision_config"), dict) or "vision_config" in raw,
        "notes": notes,
    }
    if None in (hidden, layers, heads, vocab):
        missing = [k for k, v in (("hidden_size", hidden), ("num_hidden_layers", layers), ("num_attention_heads", heads), ("vocab_size", vocab)) if v is None]
        notes.append(f"cannot compute parameters: missing {missing}")
        prof.update(class_known=False, params=None, attention={"kind": "unknown"}, moe=None)
        return prof

    # ---- layer types --------------------------------------------------------------
    layer_types = c.get("layer_types")
    linear = {k: c.get(k) for k in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                                    "linear_value_head_dim", "linear_conv_kernel_dim")}
    has_linear = linear["linear_num_key_heads"] is not None
    if not isinstance(layer_types, list) or len(layer_types) != layers:
        if has_linear and c.get("full_attention_interval"):
            n = int(c["full_attention_interval"])
            layer_types = ["full_attention" if (i + 1) % n == 0 else "linear_attention" for i in range(layers)]
        else:
            layer_types = ["full_attention"] * layers
    n_linear = sum(1 for t in layer_types if t == "linear_attention")
    n_sliding = sum(1 for t in layer_types if t in ("sliding_attention", "sliding_window"))
    n_full = layers - n_linear - n_sliding
    sliding_window = c.get("sliding_window") if n_sliding else None
    if not n_sliding and c.get("sliding_window") and c.get("use_sliding_window"):
        n_sliding, n_full, sliding_window = layers, 0, c.get("sliding_window")

    # ---- attention ----------------------------------------------------------------
    mla = c.get("kv_lora_rank") is not None
    dsa = c.get("index_topk") is not None and c.get("index_n_heads") is not None
    gate_mult = 2 if c.get("attn_output_gate") else 1
    if mla:
        ql, kl = c.get("q_lora_rank"), c["kv_lora_rank"]
        nope, rope, vd = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        q = (hidden * ql + ql * heads * (nope + rope)) if ql else hidden * heads * (nope + rope)
        attn_per_layer = q + hidden * (kl + rope) + kl * heads * (nope + vd) + heads * vd * hidden
        attention = {"kind": "mla_dsa" if dsa else "mla", "q_heads": heads, "q_lora_rank": ql or 0, "kv_lora_rank": kl,
                     "qk_nope_head_dim": nope, "qk_rope_head_dim": rope, "v_head_dim": vd}
    else:
        attn_per_layer = hidden * heads * hd * gate_mult + 2 * hidden * kv * hd + heads * hd * hidden
        kind = "mha" if kv == heads else "gqa"
        attention = {"kind": kind, "q_heads": heads, "kv_heads": kv, "head_dim": hd}
        if gate_mult == 2:
            attention["output_gate"] = True
    idx_per_layer = 0
    if dsa:
        ih, idim = c["index_n_heads"], c.get("index_head_dim", 128)
        ql = c.get("q_lora_rank") or hidden
        idx_per_layer = ql * ih * idim + hidden * idim + hidden * ih
        attention["dsa"] = {"index_n_heads": ih, "index_head_dim": idim, "index_topk": c["index_topk"]}
    if n_sliding:
        attention["sliding_window"] = sliding_window
        attention["sliding_layers"] = n_sliding
    lin_per_layer = 0
    if n_linear:
        nk, nv = linear["linear_num_key_heads"], linear["linear_num_value_heads"]
        dk, dv = linear["linear_key_head_dim"], linear["linear_value_head_dim"]
        conv = linear["linear_conv_kernel_dim"] or 4
        lin_per_layer = hidden * (2 * nk * dk + 2 * nv * dv) + hidden * 2 * nv + conv * (2 * nk * dk + nv * dv) + nv * dv * hidden
        attention["linear"] = {"variant": "gdn", "layers": n_linear, "num_k_heads": nk, "num_v_heads": nv,
                               "head_k_dim": dk, "head_v_dim": dv, "conv_kernel": conv}
        attention["kind"] = f"hybrid_linear_{attention['kind']}"
    attention["full_layers"] = n_full

    # ---- MLP / MoE ----------------------------------------------------------------
    experts = _first(c, "n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts")
    topk = _first(c, "num_experts_per_tok", "experts_per_token", "moe_topk", "num_experts_per_token")
    moe = None
    dense_ffn_per_layer = 3 * hidden * inter if inter else 0
    expert_each = shared_per_layer = router_per_layer = 0
    moe_layer_ids: list[int] = []
    if experts and topk and experts > 1:
        moe_inter = _first(c, "moe_intermediate_size", "expert_intermediate_size", default=inter)
        expert_each = 3 * hidden * moe_inter
        n_shared = c.get("n_shared_experts") or 0
        shared_inter = c.get("shared_expert_intermediate_size")
        if shared_inter:
            shared_per_layer = 3 * hidden * shared_inter + hidden  # + the shared-expert gate
        elif n_shared:
            shared_per_layer = n_shared * 3 * hidden * moe_inter
        router_per_layer = hidden * experts
        first_dense = c.get("first_k_dense_replace") or 0
        mlp_only = set(c.get("mlp_only_layers") or [])
        step = c.get("decoder_sparse_step") or c.get("moe_layer_freq") or 1
        moe_layer_ids = [i for i in range(layers) if i >= first_dense and i not in mlp_only and ((i + 1) % step == 0 if step > 1 else True)]
        moe = {"num_experts": experts, "experts_per_token": topk, "moe_intermediate_size": moe_inter,
               "shared_experts": n_shared, "shared_expert_intermediate_size": shared_inter,
               "moe_layers": len(moe_layer_ids), "dense_layers": layers - len(moe_layer_ids),
               "first_dense_layers": first_dense, "bytes_per_expert_bf16": expert_each * 2}
    n_moe = len(moe_layer_ids)
    n_dense_mlp = layers - n_moe

    embed = vocab * hidden
    lm_head = 0 if tied else vocab * hidden
    groups = {
        "embed": embed, "lm_head": lm_head,
        "attention": attn_per_layer * (layers - n_linear),
        "dsa_indexer": idx_per_layer * (layers - n_linear),
        "linear_attention": lin_per_layer * n_linear,
        "dense_ffn": dense_ffn_per_layer * n_dense_mlp,
        "experts": expert_each * (experts or 0) * n_moe,
        "shared_experts": shared_per_layer * n_moe,
        "router": router_per_layer * n_moe,
    }
    total = sum(groups.values())
    active = total - groups["experts"] + (expert_each * topk * n_moe if moe else 0)
    mtp_layers = _first(c, "num_nextn_predict_layers", "mtp_num_hidden_layers", default=0) or 0
    prof["params"] = {
        "total": total, "active": active, "non_embedding": total - embed - lm_head, "groups": groups,
        "mtp_layers_excluded": mtp_layers,
    }
    prof["attention"] = attention
    prof["moe"] = moe
    prof["is_moe"] = moe is not None
    prof["layer_types"] = {"full": n_full, "sliding": n_sliding, "linear": n_linear}
    if mtp_layers:
        notes.append(f"{mtp_layers} MTP layer(s) not counted in params.total")
    if safetensors_total_bytes:
        prof["checkpoint_bytes"] = safetensors_total_bytes
        bpp = _checkpoint_bytes_per_param(prof)
        if bpp:
            expected = total * bpp
            prof["checkpoint_check"] = {"expected_bytes": int(expected), "actual_bytes": safetensors_total_bytes,
                                        "assumed_bytes_per_param": bpp,
                                        "difference_pct": round(100 * (safetensors_total_bytes - expected) / expected, 2)}
    if prof["multimodal"]:
        notes.append("vision/audio tower parameters are not counted; text model only")
    if not prof["class_known"]:
        notes.append(f"architecture {arch!r} is not in the known families; geometry read where possible")
    return prof


def _checkpoint_bytes_per_param(prof: dict) -> float | None:
    """Average stored bytes per parameter for the checkpoint as published, for the size cross-check."""
    q = prof.get("quantization")
    if not q:
        return 2.0
    fmt = q.get("format")
    if fmt in ("fp8", "fp8_block"):
        g = prof["params"]["groups"]
        quantized = g["attention"] + g["dense_ffn"] + g["experts"] + g["shared_experts"] + g["linear_attention"]
        other = prof["params"]["total"] - quantized
        return (quantized * 1.0 + other * 2.0) / prof["params"]["total"]
    if fmt == "mxfp4":
        g = prof["params"]["groups"]
        return (g["experts"] * 0.53125 + (prof["params"]["total"] - g["experts"]) * 2.0) / prof["params"]["total"]
    return None
