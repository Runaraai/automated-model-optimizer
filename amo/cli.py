"""python3 -m amo <verb> ...: dispatches to the verb modules in amo/verbs/.

See amo/verbs/__init__.py for how a verb registers itself.
"""
from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys

from . import verbs as verbs_pkg
from .remote import RemoteRefused


def _global_flags(p: argparse.ArgumentParser, default_suppress: bool) -> None:
    """--batch, --model, --execute, --json. A verb that defines one of these itself keeps its own."""
    d = argparse.SUPPRESS if default_suppress else None
    have = p._option_string_actions
    if "--batch" not in have:
        p.add_argument("--batch", default=d, help="batch id (runs/<batch>/...)")
    if "--model" not in have:
        p.add_argument("--model", default=d, help="model repo or slug")
    if "--execute" not in have:
        p.add_argument("--execute", action="store_true", default=argparse.SUPPRESS if default_suppress else False,
                       help="actually do it (default: dry run, print the plan)")
    if "--json" not in have:
        p.add_argument("--json", action="store_true", default=argparse.SUPPRESS if default_suppress else False,
                       help="machine-readable output")


def discover() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(verbs_pkg.__path__) if not m.name.startswith("_"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="amo", description="Bulk model onboarding (see DESIGN.md)")
    _global_flags(p, default_suppress=False)
    sub = p.add_subparsers(dest="verb", required=True)
    for name in discover():
        mod = importlib.import_module(f"{verbs_pkg.__name__}.{name}")
        reg = getattr(mod, "register", None)
        if reg is None:
            continue
        reg(sub)
    _add_globals_everywhere(p)
    return p


def _add_globals_everywhere(parser: argparse.ArgumentParser, top: bool = True) -> None:
    """Accept the global flags after the verb (and after a sub-verb) too. SUPPRESS keeps the value given
    before the verb when the flag is absent later."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sp in set(action.choices.values()):
                _global_flags(sp, default_suppress=True)
                _add_globals_everywhere(sp, top=False)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    fn = getattr(args, "fn", None) or getattr(args, "func", None)   # PART A verbs set fn, PART B verbs set func
    if fn is None:
        parser.print_help()
        return 2
    try:
        return int(fn(args) or 0)
    except RemoteRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except (KeyError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
