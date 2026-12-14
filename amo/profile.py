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

Block-hybrid models (NemotronH: `layers_block_type` or `hybrid_override_pattern`) have one mixer per block,
so a "layer" is one of mamba / attention / mlp / moe and each kind is counted only on its own blocks:
  Mamba-2   = hidden*(2*d_inner + 2*n_groups*state + heads) + conv*(d_inner + 2*n_groups*state) (+ conv bias)
              + 3*heads (A_log, D, dt_bias) + d_inner (gated norm) + d_inner*hidden,   d_inner = heads*head_dim
  FFN       = 2 matrices for a non-gated activation (relu2), 3 for gated (silu/swiglu)
  latent MoE= experts operate in moe_latent_size: expert = m*latent*moe_inter, plus fc1/fc2 latent projections
              2*hidden*latent; the shared expert and the router act on hidden.
  MTP       = per next-n layer: eh_proj 2*hidden*hidden + the blocks in mtp_layers_block_type.

Exact counts: when the safetensors headers were read (`intake --tensors`), `tensor_inventory` classifies every
tensor by name into the same groups and `params.checkpoint` carries the exact stored counts and bytes.
"""
from __future__ import annotations

import math
import re
from typing import Any

KNOWN_ARCH_PREFIXES = (
    "Llama", "Mistral", "Mixtral", "Qwen2", "Qwen3", "Qwen3_5", "Qwen3Next", "Deepseek", "DeepSeek",
    "Glm", "GLM", "GptOss", "Gemma", "Phi", "Kimi", "MiniMax", "Ernie", "Hunyuan", "Olmo", "Granite",
    "Nemotron", "Cohere", "Step", "Ling", "Bailing",
)
BLOCK_CODES = {"M": "mamba", "*": "attention", "-": "mlp", "E": "moe"}
NON_GATED_ACTS = {"relu2", "relu_squared", "squared_relu", "gelu", "relu", "gelu_new", "gelu_pytorch_tanh"}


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
    for fam in ("nemotron_h", "nemotronh", "qwen3_5", "qwen3next", "qwen3_next", "qwen3", "qwen2", "deepseek", "glm", "gpt_oss", "gptoss", "llama",
                "mixtral", "mistral", "gemma", "phi", "kimi", "minimax", "nemotron", "olmo"):
        if fam in a.replace(" ", ""):
            return {"gptoss": "gpt_oss", "qwen3next": "qwen3_next", "nemotronh": "nemotron_h"}.get(fam, fam)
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
    out = {"method": method, "format": fmt or m, "weight_block_size": q.get("weight_block_size"),
           "bits": q.get("bits"), "group_size": q.get("group_size"),
           "modules_not_converted": q.get("modules_to_not_convert") or q.get("ignore") or []}
    layers = q.get("quantized_layers")
    if isinstance(layers, dict) and layers:
        # ModelOpt MIXED_PRECISION: every quantized module and its algorithm; anything absent stays bf16.
        per: dict[str, dict[str, int]] = {}
        for name, spec in layers.items():
            algo = str((spec or {}).get("quant_algo") or "").lower()
            g = tensor_group(name + ".weight")
            per.setdefault(g, {})
            per[g][algo] = per[g].get(algo, 0) + 1
        out["group_formats"] = {g: max(c, key=c.get) for g, c in sorted(per.items())}
        out["group_format_counts"] = per
        if len(out["modules_not_converted"]) > 50:
            out["modules_not_converted"] = {"count": len(out["modules_not_converted"]),
                                            "sample": list(out["modules_not_converted"])[:10]}
    kvs = q.get("kv_cache_scheme") or ({"num_bits": 8, "type": "float"} if q.get("kv_cache_quant_algo") else None)
    if isinstance(kvs, dict) and kvs.get("num_bits") == 8:
        out["kv_cache"] = "fp8"
    return out


def build_profile(cfg: dict, *, safetensors_total_bytes: int | None = None, repo: str | None = None) -> dict:
    raw = cfg
    c = _text_cfg(cfg)
    archs = raw.get("architectures") or c.get("architectures") or []
    arch = archs[0] if archs else ""
    model_type = c.get("model_type") or raw.get("model_type") or ""
    notes: list[str] = []

    hidden = _first(c, "hidden_size", "d_model", "n_embd")
    blocks = _block_pattern(c)
    layers = _first(c, "num_hidden_layers", "n_layer", "num_layers", default=len(blocks) if blocks else None)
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
    if blocks:
        _block_hybrid(prof, c, blocks, hidden, heads, kv, hd, vocab, tied, notes)
        return _finish(prof, safetensors_total_bytes)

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
    gate_mult = 2 if (c.get("attn_output_gate") or c.get("output_gate_type")) else 1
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
    prof["mtp_layers_excluded"] = mtp_layers
    if mtp_layers:
        notes.append(f"{mtp_layers} MTP layer(s) not counted in params.total")
    if prof["multimodal"]:
        notes.append("vision/audio tower parameters are not counted; text model only")
    unknown = [k for k in c if k.startswith(UNMODELLED_PREFIXES)]
    if unknown:
        prof["unknown_fields"] = sorted(unknown)
        notes.append("config fields this geometry does not model (their parameters are missing from params.total "
                     "unless the safetensors headers were read): " + ", ".join(sorted(unknown)))
    if not prof["class_known"]:
        notes.append(f"architecture {arch!r} is not in the known families; geometry read where possible")
    return _finish(prof, safetensors_total_bytes)


UNMODELLED_PREFIXES = ("hc_", "ple_", "ngram", "heads_per_ngram", "split_ngram", "indexer_",
                       "make_ngram", "per_layer_", "altup", "laurel")


def _finish(prof: dict, safetensors_total_bytes: int | None) -> dict:
    total = prof["params"]["total"]
    if safetensors_total_bytes:
        prof["checkpoint_bytes"] = safetensors_total_bytes
        bpp = _checkpoint_bytes_per_param(prof)
        if bpp:
            expected = total * bpp + (prof["params"].get("mtp") or 0) * _mtp_bpp(prof)
            prof["checkpoint_check"] = {"expected_bytes": int(expected), "actual_bytes": safetensors_total_bytes,
                                        "assumed_bytes_per_param": bpp,
                                        "difference_pct": round(100 * (safetensors_total_bytes - expected) / expected, 2)}
            if prof["params"].get("mtp"):
                prof["checkpoint_check"]["includes_mtp_params"] = prof["params"]["mtp"]
    return prof


def _checkpoint_bytes_per_param(prof: dict) -> float | None:
    """Average stored bytes per parameter for the checkpoint as published, for the size cross-check."""
    q = prof.get("quantization")
    if not q:
        return 2.0
    fmt = q.get("format")
    gf = q.get("group_formats")
    if gf:
        g = prof["params"]["groups"]
        return sum(n * FORMAT_BPP.get(gf.get(k, "bf16"), 2.0) for k, n in g.items()) / prof["params"]["total"]
    if fmt in ("fp8", "fp8_block"):
        g = prof["params"]["groups"]
        quantized = g["attention"] + g["dense_ffn"] + g["experts"] + g["shared_experts"] + g["linear_attention"]
        other = prof["params"]["total"] - quantized
        return (quantized * 1.0 + other * 2.0) / prof["params"]["total"]
    if fmt == "mxfp4":
        g = prof["params"]["groups"]
        return (g["experts"] * 0.53125 + (prof["params"]["total"] - g["experts"]) * 2.0) / prof["params"]["total"]
    return None


FORMAT_BPP = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "nvfp4": 0.5625, "mxfp4": 0.53125, "w4a8_awq": 0.515625}


def _mtp_bpp(prof: dict) -> float:
    """Stored bytes per MTP parameter: bf16 unless the quantization map names MTP modules."""
    q = prof.get("quantization") or {}
    gf = q.get("group_formats") or {}
    return FORMAT_BPP.get(gf.get("mtp", "bf16"), 2.0) if gf or not q else 2.0


# ---- block-hybrid (NemotronH) ----------------------------------------------------------------

def _block_pattern(c: dict) -> list[str] | None:
    lbt = c.get("layers_block_type")
    if isinstance(lbt, list) and lbt:
        return [str(x).lower() for x in lbt]
    pat = c.get("hybrid_override_pattern")
    if isinstance(pat, str) and pat:
        return [BLOCK_CODES.get(ch, f"unknown:{ch}") for ch in pat]
    return None


def _mamba_geometry(c: dict, hidden: int) -> dict:
    nh = _first(c, "mamba_num_heads")
    mhd = _first(c, "mamba_head_dim")
    d_inner = nh * mhd if nh and mhd else int((c.get("expand") or 2) * hidden)
    if not nh and mhd:
        nh = d_inner // mhd
    ng = c.get("n_groups") or 1
    ds = c.get("ssm_state_size") or 128
    conv = c.get("conv_kernel") or 4
    return {"num_heads": nh, "head_dim": mhd, "d_inner": d_inner, "n_groups": ng, "state_size": ds,
            "conv_kernel": conv, "conv_dim": d_inner + 2 * ng * ds,
            "ssm_state_dtype": str(c.get("mamba_ssm_cache_dtype") or "float32")}


def _block_params(kind: str, c: dict, hidden: int, heads: int, kv: int, hd: int, mg: dict, mats: int) -> dict:
    """Parameters of one block of `kind`, by group."""
    if kind == "attention":
        return {"attention": hidden * heads * hd + 2 * hidden * kv * hd + heads * hd * hidden}
    if kind == "mamba":
        di, ng, ds, nh, conv = mg["d_inner"], mg["n_groups"], mg["state_size"], mg["num_heads"], mg["conv_kernel"]
        n = hidden * (2 * di + 2 * ng * ds + nh) + conv * mg["conv_dim"] + 3 * nh + di + di * hidden
        if c.get("use_conv_bias", True):
            n += mg["conv_dim"]
        return {"mamba": n}
    if kind == "mlp":
        return {"dense_ffn": mats * hidden * c["intermediate_size"]}
    if kind == "moe":
        E = c["n_routed_experts"]
        mi = c["moe_intermediate_size"]
        lat = c.get("moe_latent_size")
        e_in = lat or hidden
        sh_i = _first(c, "moe_shared_expert_intermediate_size", "shared_expert_intermediate_size")
        n_sh = c.get("n_shared_experts") or (1 if sh_i else 0)
        return {"experts": E * mats * e_in * mi,
                "shared_experts": n_sh * mats * hidden * (sh_i or mi),
                "router": hidden * E,
                "moe_latent_proj": 2 * hidden * lat if lat else 0}
    raise KeyError(kind)


def _block_hybrid(prof: dict, c: dict, blocks: list[str], hidden: int, heads: int, kv: int, hd: int,
                  vocab: int, tied: bool, notes: list[str]) -> None:
    ids = {k: [i for i, b in enumerate(blocks) if b == k] for k in ("mamba", "attention", "mlp", "moe")}
    unknown = sorted({b for b in blocks if b not in ids})
    act = str(_first(c, "mlp_hidden_act", "hidden_act", default="silu")).lower()
    mats = 2 if act in NON_GATED_ACTS else 3
    mg = _mamba_geometry(c, hidden) if ids["mamba"] else None
    groups = {k: 0 for k in ("embed", "lm_head", "attention", "dsa_indexer", "linear_attention", "mamba",
                             "dense_ffn", "experts", "shared_experts", "router", "moe_latent_proj")}
    groups["embed"] = vocab * hidden
    groups["lm_head"] = 0 if tied else vocab * hidden
    for kind in ("mamba", "attention", "mlp", "moe"):
        if not ids[kind]:
            continue
        for g, n in _block_params(kind, c, hidden, heads, kv, hd, mg, mats).items():
            groups[g] += n * len(ids[kind])
    total = sum(groups.values())
    moe = None
    active = total
    if ids["moe"]:
        E, k = c["n_routed_experts"], c["num_experts_per_tok"]
        active = total - groups["experts"] + groups["experts"] * k // E
        lat = c.get("moe_latent_size")
        sh_i = _first(c, "moe_shared_expert_intermediate_size", "shared_expert_intermediate_size")
        moe = {"num_experts": E, "experts_per_token": k, "moe_intermediate_size": c["moe_intermediate_size"],
               "shared_experts": c.get("n_shared_experts") or (1 if sh_i else 0),
               "shared_expert_intermediate_size": sh_i, "latent_size": lat, "expert_input_size": lat or hidden,
               "ffn_matrices": mats, "activation": act,
               "moe_layers": len(ids["moe"]), "dense_layers": len(ids["mlp"]), "first_dense_layers": 0,
               "moe_layer_ids": ids["moe"], "dense_layer_ids": ids["mlp"],
               "n_group": c.get("n_group"), "topk_group": c.get("topk_group"),
               "routed_scaling_factor": c.get("routed_scaling_factor"),
               "bytes_per_expert_bf16": mats * (lat or hidden) * c["moe_intermediate_size"] * 2}
    # MTP / next-n layers: separate, never in params.total
    n_mtp = c.get("num_nextn_predict_layers") or 0
    mtp_blocks = c.get("mtp_layers_block_type") or []
    mtp = 0
    if n_mtp:
        per = 2 * hidden * hidden
        for b in mtp_blocks:
            if b in ("mamba", "attention", "mlp", "moe"):
                per += sum(_block_params(b, c, hidden, heads, kv, hd, mg or _mamba_geometry(c, hidden), mats).values())
        mtp = per * n_mtp
    attention = {"kind": ("hybrid_mamba_" if ids["mamba"] else "") + ("mha" if kv == heads else "gqa"),
                 "q_heads": heads, "kv_heads": kv, "head_dim": hd, "full_layers": len(ids["attention"]),
                 "kv_layers": len(ids["attention"]), "layer_ids": ids}
    if mg:
        attention["mamba"] = {"variant": "mamba2", "layers": len(ids["mamba"]), **mg}
    prof["params"] = {"total": total, "active": active, "non_embedding": total - groups["embed"] - groups["lm_head"],
                      "groups": groups, "mtp_layers_excluded": n_mtp, "mtp": mtp,
                      "mtp_blocks": mtp_blocks}
    prof["attention"] = attention
    prof["moe"] = moe
    prof["is_moe"] = moe is not None
    prof["layer_types"] = {"full": len(ids["attention"]), "sliding": 0, "linear": 0, "mamba": len(ids["mamba"])}
    prof["block_types"] = {k: len(v) for k, v in ids.items()}
    prof["mtp_layers_excluded"] = n_mtp
    if moe:
        prof["intermediate_size"] = c.get("intermediate_size") if ids["mlp"] else None
    notes.append(f"block-hybrid: {len(blocks)} blocks = " + ", ".join(f"{len(v)} {k}" for k, v in ids.items() if v)
                 + f"; each block is one mixer, so KV is held by the {len(ids['attention'])} attention blocks only")
    if n_mtp:
        notes.append(f"{n_mtp} MTP layer(s) ({'+'.join(mtp_blocks)}) = {mtp / 1e9:.2f}B params, not in params.total")
    if unknown:
        prof["class_known"] = False
        prof["unknown_fields"] = [f"block type {u}" for u in unknown]
        notes.append(f"unknown block types {unknown}: their parameters are not counted")
    if not prof["class_known"]:
        notes.append(f"architecture {prof['architecture']!r} is not in the known families; geometry read where possible")


# ---- exact counts from the safetensors headers ------------------------------------------------

SCALE_SUFFIXES = ("_scale", "_scale_2", "scale_inv", ".scales", ".qzeros", ".g_idx", "_zero_point", "_global_scale")
_MAMBA = re.compile(r"mixer\.(in_proj|out_proj|conv1d|A_log|D|dt_bias|norm)\b")
_ROUTER = re.compile(r"(\.gate\.|\.router\.|e_score_correction)")


def tensor_group(name: str) -> str:
    """Profile group for one checkpoint tensor name (digits may be collapsed to N)."""
    n = name
    if n.startswith("mtp.") or ".mtp." in n or n.startswith("model.mtp"):
        return "mtp"
    if any(t in n for t in ("visual", "vision", "audio", "multi_modal_projector", "mm_projector", "image_newline")):
        return "vision"
    if any(t in n for t in ("ngram_embedding", "ple_embedding", "per_layer_embed")):
        return "per_layer_embedding"
    if n.startswith("lm_head") or ".lm_head." in n:
        return "lm_head"
    if any(t in n for t in ("embed_tokens", "embeddings.", "word_embeddings", ".wte.")) or n.startswith("wte"):
        return "embed"
    if "hyper_connection" in n:
        return "hyper_connections"
    if "indexer" in n:
        return "dsa_indexer"
    if "shared_expert" in n:
        return "shared_experts"
    if ".experts." in n:
        return "experts"
    if "latent_proj" in n:
        return "moe_latent_proj"
    if _ROUTER.search(n):
        return "router"
    if "linear_attn" in n:
        return "linear_attention"
    if _MAMBA.search(n) or ".mamba." in n:
        return "mamba"
    if any(t in n for t in ("self_attn", "attention", "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", ".attn.")):
        return "attention"
    if any(t in n for t in ("mlp", "feed_forward", "up_proj", "down_proj", "gate_proj", ".fc1", ".fc2")):
        return "dense_ffn"
    if "norm" in n:
        return "norms"
    return "other"


DTYPE_BYTES = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
               "U8": 1, "I8": 1, "I16": 2, "I32": 4, "I64": 8, "BOOL": 1, "F4": 0.5}


def collapse(name: str) -> str:
    """Layer, expert and shard indices -> N (only whole numeric name parts, so conv1d stays conv1d)."""
    return re.sub(r"(?<=\.)\d+(?=\.|$)|(?<=\.shard_)\d+(?=\.)", "N", name)


def tensor_patterns(headers: dict) -> dict:
    """{name: {dtype, shape}} (raw safetensors headers) -> {pattern: {count, elements, bytes, dtypes}}, digits as N."""
    out: dict[str, dict] = {}
    for name, h in headers.items():
        if name == "__metadata__":
            continue
        e = math.prod(h["shape"]) if h["shape"] else 1
        r = out.setdefault(collapse(name), {"count": 0, "elements": 0, "bytes": 0, "dtypes": []})
        r["count"] += 1
        r["elements"] += e
        r["bytes"] += int(e * DTYPE_BYTES.get(h["dtype"], 0))
        if h["dtype"] not in r["dtypes"]:
            r["dtypes"].append(h["dtype"])
    return dict(sorted(out.items()))


def tensor_inventory(patterns: dict, quant_format: str | None = None) -> dict:
    """Exact parameter and byte counts by group from collapsed safetensors headers.

    Scale/zero-point tensors add bytes but no parameters. Packed 4-bit weights (U8 holding two fp4 values,
    I32 `qweight` holding eight int4) count their logical parameters. Integer buffers count bytes only."""
    groups: dict[str, dict] = {}
    for pat, r in patterns.items():
        g = tensor_group(pat)
        rec = groups.setdefault(g, {"params": 0, "bytes": 0})
        rec["bytes"] += r["bytes"]
        dts = set(r["dtypes"])
        if pat.endswith(SCALE_SUFFIXES) or pat.endswith(("k_scale", "v_scale", "input_scale")):
            continue
        if dts <= {"U8"} and quant_format in ("nvfp4", "mxfp4"):
            rec["params"] += 2 * r["elements"]
        elif dts <= {"I32"} and pat.endswith("qweight"):
            rec["params"] += 8 * r["elements"]
        elif dts & {"F64", "F32", "BF16", "F16", "F8_E4M3", "F8_E5M2"}:
            rec["params"] += r["elements"]
    total_p = sum(v["params"] for v in groups.values())
    total_b = sum(v["bytes"] for v in groups.values())
    side = {k: groups.get(k, {"params": 0, "bytes": 0}) for k in ("mtp", "vision")}
    return {"groups": dict(sorted(groups.items())), "params_all": total_p, "bytes_all": total_b,
            "params_text": total_p - side["mtp"]["params"] - side["vision"]["params"],
            "bytes_text": total_b - side["mtp"]["bytes"] - side["vision"]["bytes"],
            "params_mtp": side["mtp"]["params"], "bytes_mtp": side["mtp"]["bytes"],
            "params_vision": side["vision"]["params"], "bytes_vision": side["vision"]["bytes"]}


def attach_tensors(prof: dict, patterns: dict, source: str) -> dict:
    """Put exact counts from the headers next to the geometry counts and say where they differ."""
    if not prof.get("params"):
        return prof
    fmt = (prof.get("quantization") or {}).get("format")
    inv = tensor_inventory(patterns, fmt)
    geo = prof["params"]["groups"]
    g = inv["groups"]
    moe = prof.get("moe")
    routed = g.get("experts", {}).get("params", 0)
    lookup_only = g.get("per_layer_embedding", {}).get("params", 0)
    active = inv["params_text"] - routed - lookup_only
    if moe:
        active += routed * moe["experts_per_token"] // moe["num_experts"]
    uncounted = {k: v["params"] for k, v in g.items()
                 if k not in geo and k not in ("mtp", "vision", "norms") and v["params"]}
    diff = {k: g.get(k, {"params": 0})["params"] - n for k, n in geo.items()
            if n and abs(g.get(k, {"params": 0})["params"] - n) > 0.01 * n}
    prof["params"]["checkpoint"] = {
        "source": source, "total": inv["params_text"], "active": active,
        "active_rule": "text params - routed experts + top_k/num_experts of them - per-layer n-gram/PLE lookup tables",
        "mtp": inv["params_mtp"], "vision": inv["params_vision"], "groups": g,
        "bytes_text": inv["bytes_text"], "bytes_mtp": inv["bytes_mtp"], "bytes_vision": inv["bytes_vision"],
        "bytes_all": inv["bytes_all"],
        "groups_not_in_geometry": uncounted, "groups_differing_from_geometry_gt_1pct": diff}
    gap = inv["params_text"] - prof["params"]["total"]
    if abs(gap) > 0.01 * prof["params"]["total"]:
        prof["notes"].append(
            f"safetensors headers count {inv['params_text'] / 1e9:.2f}B text params vs {prof['params']['total'] / 1e9:.2f}B "
            f"from the geometry ({gap / 1e9:+.2f}B); not in the geometry: "
            + (", ".join(f"{k} {v / 1e9:.2f}B" for k, v in uncounted.items()) or "none")
            + (f"; differing groups: " + ", ".join(f"{k} {v / 1e9:+.2f}B" for k, v in diff.items()) if diff else ""))
    return prof
