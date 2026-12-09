"""Verb modules. Every `onboard/verbs/<name>.py` that defines `register(subparsers)` is a verb.

How to add one (PART B adds intake, fit, support, kernels, balance, candidates, emit, status, state):

    # onboard/verbs/fit.py
    from onboard.verbs import out

    def register(sub):
        p = sub.add_parser("fit", help="per-card memory fit and parallelism")
        p.add_argument("slug")
        p.set_defaults(fn=run)

    def run(args) -> int:          # return the exit code
        ...
        return out(args, "fit qwen3-30b-a3b: 3 cards feasible", data)

Global flags already on `args`: --batch, --model, --execute (False = dry run, the
default), --json. A verb that spends GPU time or money must do nothing real
unless `args.execute` is true; in dry run it prints exactly what it would do.

Modules are imported in alphabetical order; a module that fails to import is a
hard error (a silently missing verb is worse than a crash). Files starting with
'_' are skipped.
"""
from __future__ import annotations

import json
import sys
from typing import Any


def out(args: Any, line: str, data: Any = None, rc: int = 0) -> int:
    """Print the one-line summary (or the JSON with --json) and return rc."""
    if getattr(args, "json", False):
        print(json.dumps({"summary": line, "rc": rc, "data": data}, indent=2, sort_keys=True, default=str))
    else:
        print(line)
    return rc


def fail(args: Any, line: str, data: Any = None, rc: int = 1) -> int:
    if not getattr(args, "json", False):
        print(line, file=sys.stderr)
        return rc
    return out(args, line, data, rc)
