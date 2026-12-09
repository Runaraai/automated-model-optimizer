"""Small helpers PART B needs before PART A's onboard/paths.py exists on this branch.

When the parts merge, these should delegate to onboard.paths (same slug rule, same runs
root). They are kept deliberately tiny so the merge is a one-line change per function.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from . import paths as _paths

REPO_ROOT = Path(__file__).resolve().parent.parent


def repo_root() -> Path:
    """Delegates to onboard.paths (honours ONBOARD_ROOT)."""
    return _paths.repo_root()


def runs_root() -> Path:
    """Delegates to onboard.paths (honours ONBOARD_RUNS, then ONBOARD_ROOT)."""
    return _paths.runs_dir()


def slugify(repo: str) -> str:
    """DESIGN.md slug rule: lowercase repo name after '/', non-alphanumerics -> '-'.

    >>> slugify("Qwen/Qwen3-30B-A3B")
    'qwen3-30b-a3b'
    >>> slugify("deepseek-ai/DeepSeek-V3.2")
    'deepseek-v3-2'
    """
    name = repo.split("/")[-1].lower()
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]", "-", name)).strip("-")


def model_dir(batch: str, slug: str) -> Path:
    return runs_root() / batch / slug


def write_json(path: Path, obj: Any) -> Path:
    """Atomic write: temp file in the same directory, then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=1, sort_keys=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def load_yaml(path: Path, default: Any = None) -> Any:
    import yaml

    path = Path(path)
    if not path.exists():
        return default
    with open(path) as f:
        return yaml.safe_load(f)
