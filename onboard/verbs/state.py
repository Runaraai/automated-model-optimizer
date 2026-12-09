"""Verbs: `state <slug> set|show` and `status`."""
from __future__ import annotations

import json

from .. import state as S
from ._common import batch_of, report


def register(sub) -> None:
    p = sub.add_parser("state", help="show or change one model's stage state (the only way agents change state)")
    p.add_argument("slug")
    sp = p.add_subparsers(dest="state_cmd", required=True)
    s = sp.add_parser("set", help="set <stage> <status>")
    s.add_argument("stage", choices=S.STAGES)
    s.add_argument("status", choices=S.STATUSES)
    s.add_argument("--reason", default="")
    s.add_argument("--by", default="cli", help="agent role making the change")
    s.add_argument("--outputs", nargs="*", default=[])
    s.add_argument("--revision", default=None)
    sp.add_parser("show")
    p.set_defaults(func=run_state)

    q = sub.add_parser("status", help="model x stage table for a batch, with each model's next action")
    q.set_defaults(func=run_status)


def run_state(args) -> int:
    b = batch_of(args)
    if args.state_cmd == "show":
        st = S.load(b, args.slug)
        return report(args, json.dumps({"model": st["model"], "next": S.next_action(st),
                                        "stages": {k: v["status"] for k, v in st["stages"].items()}}), st)
    try:
        st = S.set_stage(b, args.slug, args.stage, args.status, by=args.by, reason=args.reason,
                         outputs=args.outputs, revision=args.revision)
    except S.StateError as e:
        raise SystemExit(f"refused: {e}")
    return report(args, f"{args.slug}: {args.stage} -> {args.status}; next: {S.next_action(st)}", st)


def run_status(args) -> int:
    print(S.status_table(batch_of(args)))
    return 0
