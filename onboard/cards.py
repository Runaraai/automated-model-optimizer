"""Card facts PART B needs (memory per accelerator, vendor, GPUs per node).

PART A owns config/cards.yaml. When it exists it wins; this built-in table only
keeps PART B usable and testable before the merge. Memory values marked
`measured` come from ../layer1/results/<card>/hardware_profile.json
(device.total_memory_bytes); the others are nominal datasheet sizes.
"""
from __future__ import annotations

from ._compat import load_yaml, repo_root

GiB = 1024 ** 3

BUILTIN = {
    "nvidia-h100-80gb-hbm3": {"vendor": "nvidia", "memory_bytes": 80 * GiB, "memory_source": "nominal", "gpus_per_node": 8},
    "nvidia-b200": {"vendor": "nvidia", "memory_bytes": 191503007744, "memory_source": "measured (layer1 hardware_profile)", "gpus_per_node": 8},
    "nvidia-rtx-pro-6000-blackwell-server-edition": {"vendor": "nvidia", "memory_bytes": 102071664640, "memory_source": "measured (layer1 hardware_profile)", "gpus_per_node": 8},
    "nvidia-a100-sxm4-80gb": {"vendor": "nvidia", "memory_bytes": 80 * GiB, "memory_source": "nominal", "gpus_per_node": 8},
    "nvidia-l40s": {"vendor": "nvidia", "memory_bytes": 47667740672, "memory_source": "measured (layer1 hardware_profile)", "gpus_per_node": 8},
    "amd-mi325x": {"vendor": "amd", "memory_bytes": 256 * GiB, "memory_source": "nominal", "gpus_per_node": 8},
    "amd-mi350x": {"vendor": "amd", "memory_bytes": 288 * GiB, "memory_source": "nominal", "gpus_per_node": 8},
    "amd-mi355x": {"vendor": "amd", "memory_bytes": 288 * GiB, "memory_source": "nominal", "gpus_per_node": 8},
    "google-tpu-v6e": {"vendor": "tpu", "memory_bytes": 33550237184, "memory_source": "measured (layer1 hardware_profile)", "gpus_per_node": 8},
    # Per Trainium2 chip (4 x 24 GiB NeuronCores in layer1's per-core profile).
    "aws-neuron-trn2": {"vendor": "trainium", "memory_bytes": 96 * GiB, "memory_source": "nominal (4 x 24 GiB cores per chip)", "gpus_per_node": 16},
}

ENGINES_BY_VENDOR = {
    "nvidia": ("vllm", "sglang", "trtllm"),
    "amd": ("vllm", "sglang", "atom"),
    "tpu": ("vllm_tpu", "sgl_jax"),
    "trainium": ("vllm_neuron",),
}


def vendor_of(card: str) -> str | None:
    """Same prefix rule as the app's gpuVendor() in convex/lib/m0Plan.ts."""
    if card.startswith("amd-"):
        return "amd"
    if card.startswith("nvidia-"):
        return "nvidia"
    if card.startswith("google-tpu-"):
        return "tpu"
    if card.startswith("aws-neuron-"):
        return "trainium"
    return None


def load_cards() -> dict:
    """config/cards.yaml (PART A) merged over the built-in table.

    Accepted yaml shapes: {cards: {id: {...}}} or {id: {...}}; memory as memory_bytes or memory_gb (GiB).
    """
    cards = {k: dict(v) for k, v in BUILTIN.items()}
    y = load_yaml(repo_root() / "config" / "cards.yaml") or {}
    y = y.get("cards", y) if isinstance(y, dict) else y
    if isinstance(y, list):  # PART A's shape: a list of {id: ..., ...}
        y = {v["id"]: v for v in y if isinstance(v, dict) and v.get("id")}
    elif not isinstance(y, dict):
        y = {}
    for cid, v in y.items():
        if not isinstance(v, dict):
            continue
        rec = cards.setdefault(cid, {"vendor": vendor_of(cid), "gpus_per_node": 8})
        if v.get("memory_bytes") is not None:
            rec["memory_bytes"] = int(v["memory_bytes"])
        elif v.get("memory_gb") is not None:
            rec["memory_bytes"] = int(float(v["memory_gb"]) * GiB)
        for k in ("vendor", "gpus_per_node"):
            if k in v:
                rec[k] = v[k]
        rec["memory_source"] = v.get("memory_source", "config/cards.yaml")
    return cards
