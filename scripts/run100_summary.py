"""RUN-100 summary: every bench run.json under a batch -> one table with the issue's metrics.

Metrics per (engine, arm, workload, concurrency):
  throughput        output tok/s over the steady window (and total tok/s, prompt + output)
  interactivity     output tok/s per user = 1000 / TPOT p50 (ms)
  latency           TTFT p50/p99, TPOT p50, e2e p50/p99
  cost per M tokens $/h of the rental / (output tok/s x 3600) x 1e6 (output tokens only; the rental price is the
                    one runara-bench paid, from runs/_rentals/<host>/rental.json)

usage: python3 scripts/run100_summary.py <batch> <slug> [--price-per-h X] [--md OUT.md] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def rental_price(host: str | None) -> float | None:
    p = ROOT / "runs" / "_rentals" / (host or "") / "rental.json"
    if not host or not p.exists():
        return None
    r = json.loads(p.read_text())
    for k in ("dph_total", "price_per_h", "dph", "usd_per_h"):
        if isinstance(r.get(k), (int, float)):
            return float(r[k])
    off = r.get("offer") or {}
    for k in ("dph_total", "price_per_h"):
        if isinstance(off.get(k), (int, float)):
            return float(off[k])
    return None


def rows(batch: str, slug: str, price: float | None) -> list[dict]:
    out = []
    for rj in sorted((ROOT / "runs" / batch / slug / "bench").rglob("run.json")):
        r = json.loads(rj.read_text())
        cand = rj.relative_to(ROOT / "runs" / batch / slug / "bench").parts[0]
        pph = price if price is not None else rental_price(r.get("host"))
        wl = (r.get("workload") or {}).get("name")
        for m in r.get("loads") or []:
            if m.get("load_kind") != "conc":
                continue
            tps = m.get("output_tok_per_s") or 0.0
            tpot = (m.get("tpot_ms") or {}).get("p50") if isinstance(m.get("tpot_ms"), dict) else m.get("tpot_p50_ms")
            ttft = m.get("ttft_ms") if isinstance(m.get("ttft_ms"), dict) else {}
            e2e = m.get("e2el_ms") if isinstance(m.get("e2el_ms"), dict) else {}
            out.append({
                "candidate": cand, "engine": r.get("engine"), "arm": r.get("arm"), "workload": wl,
                "concurrency": m.get("load"), "requests_ok": m.get("requests_ok"), "requests_failed": m.get("requests_failed"),
                "output_tok_s": round(tps, 1), "total_tok_s": round(m.get("total_tok_per_s") or 0.0, 1),
                "tok_s_per_user": round(1000.0 / tpot, 1) if tpot else None,
                "ttft_p50_ms": ttft.get("p50"), "ttft_p99_ms": ttft.get("p99"), "tpot_p50_ms": tpot,
                "e2e_p50_s": round(e2e["p50"] / 1000, 1) if e2e.get("p50") else None,
                "e2e_p99_s": round(e2e["p99"] / 1000, 1) if e2e.get("p99") else None,
                "usd_per_m_output_tok": round(pph / (tps * 3600) * 1e6, 3) if pph and tps else None,
                "usd_per_h": pph, "kv_capacity_tokens": r.get("kv_capacity_tokens"),
                "kv_limited": bool(m.get("kv_limited")), "flags": " ".join((r.get("config") or {}).get("extra_args") or []),
                "versions": r.get("versions"), "host": r.get("host"), "session": r.get("session_id"),
                "source": str(rj.relative_to(ROOT)),
            })
        for lv in r.get("ladder") or []:
            if lv.get("status") != "measured":
                out.append({"candidate": cand, "engine": r.get("engine"), "arm": r.get("arm"), "workload": wl,
                            "concurrency": lv.get("concurrency"), "status": lv.get("status"), "reason": lv.get("reason"),
                            "source": str(rj.relative_to(ROOT))})
        if r.get("error"):
            out.append({"candidate": cand, "engine": r.get("engine"), "arm": r.get("arm"), "workload": wl,
                        "status": "error", "reason": r["error"], "source": str(rj.relative_to(ROOT))})
    return out


def markdown(rs: list[dict]) -> str:
    hdr = ("| cand | engine | workload | c | out tok/s | tok/s/user | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | "
           "e2e p50 s | $/M out tok | note |")
    lines = [hdr, "|" + "---|" * 12]
    key = lambda r: (r.get("workload") or "", r.get("engine") or "", str(r.get("candidate")), r.get("concurrency") or 0)  # noqa: E731
    for r in sorted(rs, key=key):
        if r.get("status"):
            lines.append(f"| {r['candidate']} | {r['engine']} | {r['workload']} | {r.get('concurrency') or ''} | "
                         f"| | | | | | | {r['status']}: {(r.get('reason') or '')[:90]} |")
            continue
        f = lambda v, d=0: "" if v is None else (f"{v:.{d}f}" if isinstance(v, (int, float)) else str(v))  # noqa: E731
        note = "KV-limited (engine queued)" if r["kv_limited"] else ""
        if r.get("requests_failed"):
            note += f" {r['requests_failed']} failed"
        lines.append(f"| {r['candidate']} | {r['engine']} | {r['workload']} | {r['concurrency']} | {f(r['output_tok_s'], 1)} | "
                     f"{f(r['tok_s_per_user'], 1)} | {f(r['ttft_p50_ms'])} | {f(r['ttft_p99_ms'])} | {f(r['tpot_p50_ms'], 1)} | "
                     f"{f(r['e2e_p50_s'], 1)} | {f(r['usd_per_m_output_tok'], 3)} | {note.strip()} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("slug")
    ap.add_argument("--price-per-h", type=float)
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args()
    rs = rows(a.batch, a.slug, a.price_per_h)
    md = markdown(rs)
    if a.md:
        Path(a.md).write_text(md)
    if a.json:
        Path(a.json).write_text(json.dumps(rs, indent=1))
    print(md)


if __name__ == "__main__":
    main()
