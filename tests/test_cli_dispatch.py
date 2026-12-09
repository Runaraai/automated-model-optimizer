"""Every verb registered through the real amo.cli must dispatch (not fall back to help)."""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_every_verb_has_a_handler():
    from amo import cli
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
    for name, p in sub.choices.items():
        d = p._defaults
        nested = [a for a in p._actions if a.__class__.__name__ == "_SubParsersAction"]
        handlers = [d.get("fn") or d.get("func")] + [c._defaults.get("fn") or c._defaults.get("func")
                                                     for n in nested for c in n.choices.values()]
        assert any(handlers), f"verb {name} has no handler"


def test_batch_validate_through_real_cli():
    r = subprocess.run([sys.executable, "-m", "amo", "batch", "validate", "batches/example.yaml"],
                       cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith("ok:"), r.stdout
