"""Shared helpers for PART B verbs. PART A's cli.py supplies the global flags
--batch, --model, --execute and --json; these helpers read them defensively."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .._compat import model_dir, read_json


def batch_of(args) -> str:
    b = getattr(args, "batch", None)
    if not b:
        raise SystemExit("--batch is required")
    return b


def slug_of(args) -> str:
    s = getattr(args, "slug", None) or getattr(args, "model", None)
    if not s:
        raise SystemExit("a model slug is required (positional or --model)")
    return s


def run_dir(args) -> Path:
    return model_dir(batch_of(args), slug_of(args))


def need(path: Path, what: str) -> dict:
    d = read_json(path)
    if d is None:
        raise SystemExit(f"{path} missing: run `{what}` first")
    return d


def report(args, summary: str, doc=None) -> int:
    if getattr(args, "json", False) and doc is not None:
        json.dump(doc, sys.stdout, indent=1, default=str)
        sys.stdout.write("\n")
    else:
        print(summary)
    return 0


def add_slug(p) -> None:
    p.add_argument("slug", nargs="?", help="model slug (or use --model)")
