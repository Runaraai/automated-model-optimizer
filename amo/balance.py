"""`balance`: MoE expert-load imbalance and whether EPLB is worth its memory.

From Impala AI's "Wide-EP Failure Modes, Load Balancing, and Portability" (2026-12-07):
every step waits for the busiest rank, so expert compute stretches by
    gamma = max_r load_r / mean_r load_r
EPLB copies hot experts onto other ranks at a memory cost of about
    R x (MoE layers) x (bytes per expert) / (GPUs)
for R redundant experts per layer. This module measures gamma from real routing logs,
simulates placements, and applies a conservative rule. It never claims a throughput gain:
lower gamma only matters if the run was imbalance-bound, which `bench` must show.

Accepted inputs
  * vLLM EPLB balancedness log lines (EPLBConfig.log_balancedness=True), written by
    vllm/distributed/eplb/eplb_state.py:_maybe_log_balancedness as
      "EPLB step: <n> for model <m>: avg_tokens=<a>, max_tokens=<x>, balancedness=<b>, ..."
    where balancedness = avg/max, so gamma = 1 / balancedness (per logged step, already per rank).
  * A per-expert token-count JSON: {"counts": [[...per expert...] per layer]} or {"counts": [...]}
    (one layer), optionally with "steps" for several windows.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

GAMMA_ON = 1.15          # EPLB only when gamma stays at or above this ...
PERSISTENT_SHARE = 0.8   # ... in at least this share of the measured windows
VLLM_LINE = re.compile(r"EPLB step: (\d+) for model (\S+): avg_tokens=([\d.]+), max_tokens=(\d+), balancedness=([\d.]+)")


def gamma(loads: list[float]) -> float:
    m = sum(loads) / len(loads) if loads else 0
    return max(loads) / m if m > 0 else 1.0


def parse_vllm_log(text: str) -> list[dict]:
    out = []
    for m in VLLM_LINE.finditer(text):
        step, model, avg, mx, bal = m.groups()
        b = float(bal)
        out.append({"step": int(step), "model": model, "avg_tokens": float(avg), "max_tokens": int(mx),
                    "gamma": (1 / b) if b > 0 else None})
    return out


def parse_counts(doc: dict) -> list[list[list[float]]]:
    """Normalise to steps x layers x experts."""
    c = doc.get("steps") or [doc.get("counts")]
    norm = []
    for step in c:
        if step and not isinstance(step[0], list):
            step = [step]
        norm.append([[float(x) for x in layer] for layer in step])
    return norm


def place_contiguous(expert_loads: list[float], ranks: int) -> list[float]:
    per = len(expert_loads) // ranks
    return [sum(expert_loads[r * per:(r + 1) * per]) for r in range(ranks)]


def place_balanced(expert_loads: list[float], ranks: int, redundant: int) -> list[float]:
    """Greedy EPLB-like placement: the `redundant` hottest experts get a second copy that takes
    half their tokens, then every copy goes to the least-loaded rank with room
    (slots per rank = (experts + redundant) / ranks, as in DeepSeek's EPLB)."""
    items = []
    hot = sorted(range(len(expert_loads)), key=lambda e: -expert_loads[e])[:redundant]
    for e, v in enumerate(expert_loads):
        items.extend([v / 2, v / 2] if e in hot else [v])
    slots = -(-len(items) // ranks)
    load = [0.0] * ranks
    used = [0] * ranks
    for v in sorted(items, reverse=True):
        r = min((r for r in range(ranks) if used[r] < slots), key=lambda r: load[r])
        load[r] += v
        used[r] += 1
    return load


def simulate(counts: list[list[list[float]]], ranks: int, redundant: int) -> dict:
    """gamma per step (mean over layers of the per-layer gamma, and the worst layer)."""
    before, after, worst_b, worst_a = [], [], [], []
    for step in counts:
        gb = [gamma(place_contiguous(layer, ranks)) for layer in step if len(layer) % ranks == 0]
        ga = [gamma(place_balanced(layer, ranks, redundant)) for layer in step]
        if gb:
            before.append(statistics.mean(gb))
            worst_b.append(max(gb))
        after.append(statistics.mean(ga))
        worst_a.append(max(ga))
    return {"ranks": ranks, "redundant_experts": redundant,
            "gamma_contiguous_mean": round(statistics.mean(before), 4) if before else None,
            "gamma_contiguous_worst_layer": round(max(worst_b), 4) if worst_b else None,
            "gamma_balanced_mean": round(statistics.mean(after), 4),
            "gamma_balanced_worst_layer": round(max(worst_a), 4)}


def memory_cost_bytes(profile: dict, precision: str, redundant: int, gpus: int) -> int:
    """R x MoE layers x bytes per expert / GPUs (Impala AI's estimate)."""
    from .fit import BYTES_PER_PARAM
    moe = profile["moe"]
    expert_params = (moe.get("ffn_matrices") or 3) * (moe.get("expert_input_size") or profile["hidden_size"]) \
        * moe["moe_intermediate_size"]
    return int(redundant * moe["moe_layers"] * expert_params * BYTES_PER_PARAM[precision] / gpus)


def recommend(profile: dict, *, gammas: list[float], precision: str, gpus: int, redundant: int,
              kv_budget_bytes: float | None, kv_required_bytes: float | None) -> dict:
    """EPLB on only when gamma is persistently high AND the copies leave the KV budget sufficient."""
    if not profile.get("is_moe"):
        return {"eplb": False, "status": "skipped", "reason": "dense model: no experts to balance"}
    if gpus < 2:
        return {"eplb": False, "reason": "single GPU: no expert parallelism, nothing to balance"}
    if not gammas:
        return {"eplb": False, "status": "blocked", "reason": "no expert-load measurement yet: run a short load with expert-load logging"}
    high = [g for g in gammas if g >= GAMMA_ON]
    share = len(high) / len(gammas)
    cost = memory_cost_bytes(profile, precision, redundant, gpus)
    rec = {"gamma_median": round(statistics.median(gammas), 4), "gamma_max": round(max(gammas), 4),
           "windows": len(gammas), "share_at_or_above_threshold": round(share, 3), "threshold": GAMMA_ON,
           "redundant_experts": redundant, "memory_cost_per_gpu_bytes": cost}
    if share < PERSISTENT_SHARE:
        return {**rec, "eplb": False, "reason": f"gamma >= {GAMMA_ON} in only {share:.0%} of windows (< {PERSISTENT_SHARE:.0%}): imbalance is not persistent"}
    if kv_budget_bytes is not None and kv_required_bytes is not None and kv_budget_bytes - cost < kv_required_bytes:
        return {**rec, "eplb": False, "reason": "the redundant experts would push the KV budget below what the candidate needs"}
    return {**rec, "eplb": True, "reason": f"gamma persistently >= {GAMMA_ON}; memory for {redundant} copies per layer fits",
            "engine_hint": {"vllm": f"--enable-eplb --eplb-config '{{\"num_redundant_experts\": {redundant}}}'",
                            "note": "vLLM flags; the app's serving command does not map EPLB yet (reported as app gap)"}}


def analyse(profile: dict, *, log_text: str | None = None, counts_doc: dict | None = None, ep_sizes=(2, 4, 8),
            redundant_options=(0, 8, 16, 32), precision: str = "bf16") -> dict:
    if not profile.get("is_moe"):
        return {"status": "skipped", "reason": "dense model: no experts to balance"}
    out: dict = {"status": "done", "source": None, "gammas": [], "simulations": []}
    if log_text:
        rows = parse_vllm_log(log_text)
        out["source"] = "vllm_eplb_log"
        out["gammas"] = [r["gamma"] for r in rows if r["gamma"]]
        out["log_rows"] = len(rows)
    if counts_doc:
        counts = parse_counts(counts_doc)
        out["source"] = (out["source"] + "+" if out["source"] else "") + "expert_counts"
        E = len(counts[0][0])
        for ep in ep_sizes:
            if E % ep:
                continue
            for R in redundant_options:
                sim = simulate(counts, ep, R)
                sim["memory_cost_per_gpu_bytes"] = memory_cost_bytes(profile, precision, R, ep) if R else 0
                out["simulations"].append(sim)
        if not out["gammas"]:
            out["gammas"] = [s for s in (simulate([step], max(e for e in ep_sizes if E % e == 0), 0)["gamma_contiguous_mean"] for step in counts) if s]
    if out["source"] is None:
        out.update(status="blocked", reason="no expert-load data: run a short load with expert-load logging on (vLLM: --eplb-config log_balancedness=true)")
    return out


def load_inputs(run_dir: Path) -> tuple[str | None, dict | None]:
    log = run_dir / "balance" / "eplb.log"
    cnt = run_dir / "balance" / "expert_counts.json"
    return (log.read_text() if log.exists() else None, json.loads(cnt.read_text()) if cnt.exists() else None)
