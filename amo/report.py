"""`report`: the before/after results every batch must show (DESIGN.md "Before and after").

Reads every bench run under
  runs/<batch>/<model>/bench/<candidate>/<card>/m0/<engine>/<model>/<precision>/<workload>/<arm>/run.json
(or failed.json when the server never started), plus quality/<candidate>.json and
emit/options.json, and writes runs/<batch>/REPORT.json and REPORT.md.

Run format: layer4-m0's own run.json. Closed-loop levels are the entries of `loads[]` with
load_kind "conc"; `load` is the concurrency; latencies are `ttft_ms`, `tpot_ms`, `itl_ms`,
`e2el_ms` dicts of percentiles. Fields layer4-m0 does not record today and the onboarding
bench is expected to add: top-level `host`, `session_id`; per level `gpu_memory_used_mib`;
per level `unsupported: "<reason>"` for a concurrency the server cannot admit. When absent
they are shown as "not recorded", never guessed.

Rules:
  * every number carries the run file (relative to runs/<batch>) and its sha256;
  * a level that was not run is "missing"; nothing is interpolated;
  * ratios are optimised / baseline at the same concurrency, only where both were measured;
  * an optimised arm compared with a baseline from another host or session, or where either
    session is unrecorded, gets a visible note;
  * a precision change shows each optimised precision as its own arm, each with its own ratios;
  * SLO: the highest ladder level such that it and every measured level below it meet the SLO
    and have <= 1% failed requests (layer4-m0 plan.Limits.met_by uses the same 1% bar).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

from ._compat import read_json, runs_root, write_json

SCHEMA = "automated-model-optimizer.report/1"
LADDER = [1, 4, 16, 32, 64, 128, 256]
ARM_ORDER = ["baseline", "engine-default", "optimised"]
# layer4-m0's WorkloadSpec presets carry no latency targets (its only limits are the golden test
# limits in plan.py), so these defaults are ours and are stated in every report.
DEFAULT_SLO = {
    "chat": {"ttft_p99_ms": 2000, "tpot_p90_ms": 100},
    "rag": {"ttft_p99_ms": 4000, "tpot_p90_ms": 100},
    "batch": {"ttft_p99_ms": None, "tpot_p90_ms": None},
    "_other": {"ttft_p99_ms": 2000, "tpot_p90_ms": 100},
}
SLO_SOURCE = ("report defaults (layer4-m0 workload presets define no latency targets): chat TTFT p99 <= 2 s and "
              "TPOT p90 <= 100 ms; rag TTFT p99 <= 4 s (4x longer prompts) and TPOT p90 <= 100 ms; batch is offline, "
              "so only the <= 1% failed-requests bar applies; other workloads use the chat limits. Override per batch "
              "under `slo:`.")
FAIL_BAR = 0.01


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _pct(m: dict, key: str, p: str):
    return (m.get(key) or {}).get(p)


def level_metrics(m: dict) -> dict:
    if m.get("unsupported"):
        return {"status": "unsupported", "reason": m["unsupported"]}
    return {"status": "ok",
            "output_tok_per_s": m.get("output_tok_per_s"), "request_per_s": m.get("request_per_s"),
            "ttft_p50_ms": _pct(m, "ttft_ms", "p50"), "ttft_p99_ms": _pct(m, "ttft_ms", "p99"),
            "tpot_p50_ms": _pct(m, "tpot_ms", "p50"), "tpot_p90_ms": _pct(m, "tpot_ms", "p90"),
            "itl_p99_ms": _pct(m, "itl_ms", "p99"),
            "e2e_p50_ms": _pct(m, "e2el_ms", "p50"), "e2e_p99_ms": _pct(m, "e2el_ms", "p99"),
            "requests_ok": m.get("requests_ok"), "requests_failed": m.get("requests_failed"),
            "gpu_memory_used_mib": m.get("gpu_memory_used_mib")}


def read_arm(path: Path, rel_to: Path) -> dict:
    """One arm from run.json or failed.json."""
    rel = str(path.relative_to(rel_to))
    src = {"run": rel, "sha256": sha256(path)}
    d = json.loads(path.read_text())
    if path.name == "failed.json":
        cause = d.get("cause") or d.get("error") or "did not start"
        return {"status": "unsupported", "reason": str(cause)[:300], "source": src, "levels": {},
                "host": d.get("host"), "session_id": d.get("session_id")}
    levels = {}
    gpus = d.get("gpus")
    mem_by_c = {int(e["concurrency"]): e.get("gpu_used_mib") for e in d.get("ladder", []) if "concurrency" in e}
    for m in d.get("loads", []):
        if m.get("load_kind") != "conc":
            continue
        c = int(m["load"])
        lv = {**level_metrics(m), "requests": m.get("requests")}
        if lv.get("gpu_memory_used_mib") is None and mem_by_c.get(c) is not None:
            lv["gpu_memory_used_mib"] = sum(mem_by_c[c]) if isinstance(mem_by_c[c], list) else mem_by_c[c]
        if gpus and lv.get("output_tok_per_s") is not None:
            lv["output_tok_per_s_per_gpu"] = lv["output_tok_per_s"] / gpus
        levels[c] = lv
    for e in d.get("ladder", []):          # levels the ladder refused (KV capacity): recorded, never interpolated
        if e.get("status") == "unsupported" and int(e["concurrency"]) not in levels:
            levels[int(e["concurrency"])] = {"status": "unsupported", "reason": e.get("reason", "")}
    return {"status": "ok", "source": src, "levels": levels, "engine_version": (d.get("versions") or {}).get(d.get("engine")),
            "gpus": gpus, "kv_capacity_tokens": d.get("kv_capacity_tokens"),
            "host": d.get("host"), "session_id": d.get("session_id"), "started_utc": d.get("started_utc"),
            "gpu": (d.get("versions") or {}).get("gpu"), "workload_spec": d.get("workload"),
            "config": {k: (d.get("config") or {}).get(k) for k in ("kernels", "kv_cache_dtype", "quantization",
                                                                 "max_num_seqs", "max_model_len", "extra_args")}}


def slo_for(workload: str, overrides: dict | None) -> dict:
    base = dict(DEFAULT_SLO.get(workload, DEFAULT_SLO["_other"]))
    if overrides and workload in overrides:
        base.update(overrides[workload])
    return base


def meets(lv: dict, slo: dict) -> bool:
    if lv.get("status") != "ok":
        return False
    ok, bad = lv.get("requests_ok") or 0, lv.get("requests_failed") or 0
    if ok <= 0 or bad > FAIL_BAR * (ok + bad):
        return False
    if slo.get("ttft_p99_ms") is not None and (lv.get("ttft_p99_ms") is None or lv["ttft_p99_ms"] > slo["ttft_p99_ms"]):
        return False
    if slo.get("tpot_p90_ms") is not None and (lv.get("tpot_p90_ms") is None or lv["tpot_p90_ms"] > slo["tpot_p90_ms"]):
        return False
    return True


def slo_crossover(levels: dict, slo: dict) -> dict:
    """Highest concurrency meeting the SLO with every measured lower level also meeting it."""
    best, first_miss, gaps = None, None, []
    for c in sorted(levels):
        if meets(levels[c], slo):
            best = c
        else:
            first_miss = c
            break
    if best is not None:
        nxt = [c for c in LADDER if c > best]
        if nxt and nxt[0] not in levels:
            gaps.append(f"c={nxt[0]} not measured, so the true limit may be higher than c={best}")
    return {"max_concurrency_meeting_slo": best, "first_level_missing_slo": first_miss, "notes": gaps}


def ratios(opt: dict, base: dict) -> dict:
    out = {}
    for c in LADDER:
        a, b = opt["levels"].get(c), base["levels"].get(c)
        if not a or not b or a.get("status") != "ok" or b.get("status") != "ok":
            out[c] = "missing"
            continue

        def r(k):
            return round(a[k] / b[k], 3) if a.get(k) and b.get(k) else None
        out[c] = {"throughput": r("output_tok_per_s"), "ttft_p99": r("ttft_p99_ms"), "tpot_p90": r("tpot_p90_ms")}
    return out


def comparability(a: dict, b: dict) -> list[str]:
    notes = []
    if a.get("host") and b.get("host") and a["host"] != b["host"]:
        notes.append(f"different hosts: {a['host']} vs {b['host']}")
    if a.get("session_id") and b.get("session_id"):
        if a["session_id"] != b["session_id"]:
            notes.append(f"different sessions: {a['session_id']} vs {b['session_id']}")
    else:
        notes.append("session not recorded for " + " and ".join(
            x for x, r in (("optimised", a), ("baseline", b)) if not r.get("session_id"))
            + ": same session cannot be confirmed" + (f" (runs started {a.get('started_utc')} and {b.get('started_utc')})"
                                                       if a.get("started_utc") and b.get("started_utc") else ""))
    if not (a.get("host") and b.get("host")):
        notes.append("host not recorded")
    return notes


def collect(batch: str, slo_overrides: dict | None = None) -> dict:
    root = runs_root() / batch
    groups: dict[tuple, dict] = {}
    quality_by_model, emitted = {}, {}
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        model_slug = mdir.name
        for q in sorted((mdir / "quality").glob("*.json")):
            quality_by_model.setdefault(model_slug, {})[q.stem] = read_json(q)
        em = read_json(mdir / "emit" / "options.json")
        if em:
            emitted[model_slug] = {"options": em.get("options"), "refused": len(em.get("refused") or []),
                                   "source": {"run": str((mdir / "emit" / "options.json").relative_to(root)),
                                              "sha256": sha256(mdir / "emit" / "options.json")}}
        for f in sorted((mdir / "bench").glob("*/*/m0/*/*/*/*/*/*.json")):
            if f.name not in ("run.json", "failed.json"):
                continue
            parts = f.relative_to(mdir / "bench").parts
            cand, card, _m0, engine, model, precision, workload, arm = parts[:8]
            a = read_arm(f, root)
            a.update(arm=arm, engine=engine, precision=precision, candidate=cand)
            q = (quality_by_model.get(model_slug) or {}).get(cand)
            a["quality"] = None if q is None else {"passed": q.get("passed"), "summary": q.get("summary")}
            g = groups.setdefault((model_slug, card, workload), {"model": model_slug, "card": card, "workload": workload,
                                                                 "arms": [], "notes": []})
            g["arms"].append(a)
    out_groups = []
    for (model, card, workload), g in sorted(groups.items()):
        slo = slo_for(workload, slo_overrides)
        g["slo"] = slo
        g["arms"].sort(key=lambda a: (ARM_ORDER.index(a["arm"]) if a["arm"] in ARM_ORDER else 9, a["engine"], a["precision"], a["candidate"]))
        for a in g["arms"]:
            a["slo"] = slo_crossover(a["levels"], slo) if a["status"] == "ok" else None
        bases = [a for a in g["arms"] if a["arm"] == "baseline"]
        g["comparisons"] = []
        if not bases:
            g["notes"].append("no baseline arm measured: before/after ratios cannot be computed")
        for o in (a for a in g["arms"] if a["arm"] == "optimised"):
            if not bases:
                break
            same = [b for b in bases if b.get("session_id") and b.get("session_id") == o.get("session_id")]
            b = (same or [b for b in bases if b.get("host") and b.get("host") == o.get("host")] or bases)[0]
            g["comparisons"].append({"optimised": _key(o), "baseline": _key(b), "ratios": ratios(o, b) if o["status"] == "ok" and b["status"] == "ok" else {},
                                     "notes": comparability(o, b) + ([f"precision differs: optimised {o['precision']} vs baseline {b['precision']}"
                                                                     + ("" if (o.get("quality") or {}).get("passed") else "; quality gate NOT passed")]
                                                                    if o["precision"] != b["precision"] else [])})
        specs = {json.dumps(a.get("workload_spec"), sort_keys=True) for a in g["arms"] if a.get("workload_spec")}
        g["workload_spec"] = json.loads(specs.pop()) if len(specs) == 1 else None
        if len(specs) > 0:
            g["notes"].append("arms ran different workload definitions")
        for a in g["arms"]:
            a["levels"] = {str(c): v for c, v in sorted(a["levels"].items())}
        g["comparisons"] = [dict(c, ratios={str(k): v for k, v in c["ratios"].items()}) for c in g["comparisons"]]
        out_groups.append(g)
    return {"schema": SCHEMA, "batch": batch,
            "generated_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "ladder": LADDER, "slo_source": SLO_SOURCE, "slo_overrides": slo_overrides or {}, "failure_bar": FAIL_BAR,
            "groups": out_groups, "emitted": emitted}


def _key(a: dict) -> dict:
    return {k: a.get(k) for k in ("arm", "engine", "precision", "candidate")}


# ---- markdown ---------------------------------------------------------------------------------

def _f(x, nd=0):
    if x is None:
        return "–"
    return f"{x:,.{nd}f}"


def _cell(lv: dict | None, key: str, nd: int = 0) -> str:
    if lv is None:
        return "missing"
    if lv.get("status") == "unsupported":
        return "unsupported"
    return _f(lv.get(key), nd)


def render_md(rep: dict) -> str:
    L = [f"# Before and after: {rep['batch']}", "",
         f"Generated {rep['generated_at']}. Closed-loop ladder {', '.join(map(str, rep['ladder']))}. "
         "Missing levels are shown as missing and never interpolated. Every number comes from the run file listed under its table.",
         "", f"**SLO:** {rep['slo_source']}", ""]
    for g in rep["groups"]:
        L += [f"## {g['model']} · {g['card']} · {g['workload']}", ""]
        ws = g.get("workload_spec")
        if ws:
            L.append(f"Workload: {ws.get('traffic')} loop, input ~{ws.get('input_tokens')} tokens, output ~{ws.get('output_tokens')} tokens"
                     + (f", history {ws['history_tokens']} tokens over {ws['turns']} turns" if ws.get("history_tokens") else "") + ".")
        slo = g["slo"]
        L.append(f"SLO for this workload: TTFT p99 <= {_f(slo['ttft_p99_ms'])} ms, TPOT p90 <= {_f(slo['tpot_p90_ms'])} ms, failed <= 1%."
                 .replace("<= – ms", "not limited"))
        L.append("")
        for n in g["notes"]:
            L.append(f"> Note: {n}")
        for a in g["arms"]:
            title = f"### {a['arm']}: {a['engine']} {a.get('engine_version') or ''} · {a['precision']} · candidate {a['candidate']}"
            L += [title.replace("  ", " "), ""]
            if a["status"] == "unsupported":
                L += [f"Did not start: {a['reason']}", "", f"Source: `{a['source']['run']}` sha256 `{a['source']['sha256'][:12]}`", ""]
                continue
            L.append(f"GPUs: {a.get('gpus') or 'not recorded'}; KV capacity: {a.get('kv_capacity_tokens') or 'not reported'} tokens.")
            L.append("")
            L.append("| concurrency | output tok/s | tok/s per GPU | req/s | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p90 | ITL p99 | e2e p50 | e2e p99 | failed | GPU mem MiB |")
            L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for c in rep["ladder"]:
                lv = a["levels"].get(str(c))
                if lv is None:
                    L.append(f"| {c} | missing |  |  |  |  |  |  |  |  |  |  |  |")
                elif lv["status"] == "unsupported":
                    L.append(f"| {c} | unsupported: {lv['reason']} |  |  |  |  |  |  |  |  |  |  |  |")
                else:
                    L.append(f"| {c} | {_cell(lv, 'output_tok_per_s')} | {_cell(lv, 'output_tok_per_s_per_gpu')} | {_cell(lv, 'request_per_s', 2)} | {_cell(lv, 'ttft_p50_ms', 1)} | "
                             f"{_cell(lv, 'ttft_p99_ms', 1)} | {_cell(lv, 'tpot_p50_ms', 2)} | {_cell(lv, 'tpot_p90_ms', 2)} | "
                             f"{_cell(lv, 'itl_p99_ms', 1)} | {_cell(lv, 'e2e_p50_ms')} | {_cell(lv, 'e2e_p99_ms')} | "
                             f"{lv.get('requests_failed', 0)}/{(lv.get('requests_ok') or 0) + (lv.get('requests_failed') or 0)} | "
                             f"{_f(lv.get('gpu_memory_used_mib')) if lv.get('gpu_memory_used_mib') is not None else 'not recorded'} |")
            s = a["slo"]
            L.append("")
            L.append(f"Highest concurrency meeting the SLO: **{s['max_concurrency_meeting_slo'] if s['max_concurrency_meeting_slo'] is not None else 'none measured'}**"
                     + (f"; first miss at c={s['first_level_missing_slo']}" if s["first_level_missing_slo"] else "")
                     + "".join(f"; {n}" for n in s["notes"]) + ".")
            if a.get("quality"):
                L.append(f"Quality gate: {'passed' if a['quality'].get('passed') else 'NOT passed'}.")
            L.append(f"Host: {a.get('host') or 'not recorded'}; session: {a.get('session_id') or 'not recorded'}; started {a.get('started_utc') or '–'}; GPU: {a.get('gpu') or '–'}.")
            L += [f"Source: `{a['source']['run']}` sha256 `{a['source']['sha256'][:12]}`", ""]
        for cmp in g["comparisons"]:
            o, b = cmp["optimised"], cmp["baseline"]
            L += [f"### Optimised ({o['engine']} {o['precision']}, candidate {o['candidate']}) / baseline ({b['engine']} {b['precision']})", ""]
            for n in cmp["notes"]:
                L.append(f"> Note: {n}")
            if cmp["notes"]:
                L.append("")
            L.append("| concurrency | throughput x | TTFT p99 x | TPOT p90 x |")
            L.append("|---:|---:|---:|---:|")
            for c in rep["ladder"]:
                r = cmp["ratios"].get(str(c), "missing")
                if r == "missing":
                    L.append(f"| {c} | missing | missing | missing |")
                else:
                    L.append(f"| {c} | {_f(r['throughput'], 3)} | {_f(r['ttft_p99'], 3)} | {_f(r['tpot_p90'], 3)} |")
            L += ["", "Throughput above 1 is better; TTFT and TPOT below 1 are better.", ""]
    if rep["emitted"]:
        L += ["## Published to the catalog", ""]
        for m, e in rep["emitted"].items():
            L.append(f"- {m}: {e['options']} options emitted, {e['refused']} refused (`{e['source']['run']}`)")
    return "\n".join(L) + "\n"


def build(batch: str, slo_overrides: dict | None = None) -> dict:
    rep = collect(batch, slo_overrides)
    root = runs_root() / batch
    write_json(root / "REPORT.json", rep)
    (root / "REPORT.md").write_text(render_md(rep))
    return rep
