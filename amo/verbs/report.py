"""Verb: `report --batch B` writes runs/<batch>/REPORT.json and REPORT.md (before/after)."""
from __future__ import annotations

from .. import report as R
from .._compat import read_json, runs_root
from ._common import batch_of


def register(sub) -> None:
    p = sub.add_parser("report", help="before/after ladder report for a batch (REPORT.json + REPORT.md)")
    p.set_defaults(func=run)


def run(args) -> int:
    b = batch_of(args)
    batch = read_json(runs_root() / b / "batch.json") or {}
    rep = R.build(b, batch.get("slo"))
    n_arms = sum(len(g["arms"]) for g in rep["groups"])
    print(f"{len(rep['groups'])} model x card x workload groups, {n_arms} arms -> runs/{b}/REPORT.md")
    return 0
