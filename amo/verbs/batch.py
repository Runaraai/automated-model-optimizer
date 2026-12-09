"""Verbs: `batch validate <file>` and `batch init <file>`."""
from __future__ import annotations

from .. import batch as B
from ._common import report


def register(sub) -> None:
    p = sub.add_parser("batch", help="validate a batch file or create its run directories")
    sp = p.add_subparsers(dest="batch_cmd", required=True)
    for name in ("validate", "init"):
        s = sp.add_parser(name)
        s.add_argument("file")
    p.set_defaults(func=run)


def run(args) -> int:
    try:
        if args.batch_cmd == "validate":
            b = B.load_batch(args.file)
            return report(args, f"ok: {b['id']}, {len(b['models'])} models, {len(b['cards'])} cards", b)
        r = B.init(args.file)
    except B.BatchError as e:
        raise SystemExit(f"invalid batch: {e}")
    return report(args, f"{r['batch']}: created {len(r['created'])}, kept {len(r['kept'])} ({r['dir']})", r)
