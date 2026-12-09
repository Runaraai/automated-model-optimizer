"""Test-only stand-in for PART A's cli.py: the same global flags, PART B's verb modules."""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import tempfile
from pathlib import Path

from onboard.verbs import analysis, batch, report, state

FIXTURES = Path(__file__).parent / "fixtures"
CONFIGS = FIXTURES / "configs"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="onboard")
    p.add_argument("--batch")
    p.add_argument("--model")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--json", action="store_true")
    sub = p.add_subparsers(dest="verb", required=True)
    for mod in (state, batch, analysis, report):
        mod.register(sub)
    return p


def run(*argv: str) -> tuple[int, str]:
    args = parser().parse_args(list(argv))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = args.func(args)
    return rc, buf.getvalue()


class TempRuns:
    """Point runs/ at a temp dir for the duration of a test."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get("ONBOARD_RUNS")
        os.environ["ONBOARD_RUNS"] = self.tmp.name
        return Path(self.tmp.name)

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop("ONBOARD_RUNS", None)
        else:
            os.environ["ONBOARD_RUNS"] = self.old
        self.tmp.cleanup()
