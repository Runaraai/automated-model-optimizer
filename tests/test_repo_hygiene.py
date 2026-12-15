"""Regression guards for two bug classes found onboarding the first real batch:

1. A bare `python -m amo` (not `python3`) in an agent prompt, doc or script fails outright
   on any host without a `python` shim.
2. A hardcoded former-developer home directory (e.g. /Users/subhash) breaks on every other
   machine; amo.paths.sibling_dir() is the only way a module should reach a sibling checkout.

Both scan every git-tracked text file, not a fixed list, so a new file is covered for free.
"""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_SUFFIXES = {".py", ".md", ".js", ".yaml", ".yml", ".json", ""}
BARE_PYTHON_AMO = re.compile(r"(?<![\w.])python(?!3)[ \t]+-m[ \t]+amo\b")


def tracked_text_files() -> list[Path]:
    """Every git-tracked text file except this one -- its own docstring and assert messages have
    to describe the two banned patterns, so it would otherwise flag itself."""
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True)
    paths = [ROOT / p for p in out.stdout.splitlines() if p]
    return [p for p in paths if p.is_file() and p.suffix in TEXT_SUFFIXES and p.resolve() != Path(__file__).resolve()]


def _grep(files: list[Path], pattern: re.Pattern) -> list[str]:
    hits = []
    for p in files:
        try:
            text = p.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()}")
    return hits


class RepoHygiene(unittest.TestCase):
    def test_no_bare_python_amo_invocation(self):
        hits = _grep(tracked_text_files(), BARE_PYTHON_AMO)
        self.assertFalse(hits, "bare `python -m amo` (not `python3 -m amo`) found; this fails outright on any "
                                "host without a `python` shim:\n" + "\n".join(hits))

    def test_no_hardcoded_former_dev_home_dir(self):
        hits = _grep(tracked_text_files(), re.compile(r"/Users/subhash"))
        self.assertFalse(hits, "hardcoded former-developer home directory found; use amo.paths.sibling_dir() "
                                "(or AMO_ROOT/AMO_<NAME>_DIR for tests) instead:\n" + "\n".join(hits))
