"""Where things live in the repo, the model slug rule, and atomic JSON writes.

Every verb writes under runs/. Paths are computed here so the layout in
DESIGN.md has one implementation. ONBOARD_ROOT overrides the repo root (tests
point it at a temporary directory).
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    env = os.environ.get("ONBOARD_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parent.parent


def config_dir() -> Path:
    return repo_root() / "config"


def hosts_file() -> Path:
    return Path(os.environ.get("ONBOARD_HOSTS", repo_root() / "hosts" / "hosts.yaml"))


def runs_dir() -> Path:
    """runs/ under the repo root; ONBOARD_RUNS overrides it alone (PART B's tests use it)."""
    env = os.environ.get("ONBOARD_RUNS")
    return Path(env).resolve() if env else repo_root() / "runs"


def slug(repo_or_name: str) -> str:
    """'Qwen/Qwen3-30B-A3B' -> 'qwen3-30b-a3b'. Lowercase, the part after the last '/', non-alphanumerics -> '-'."""
    name = repo_or_name.strip().rstrip("/").split("/")[-1].lower()
    s = re.sub(r"[^a-z0-9]+", "-", name).strip("-")
    if not s:
        raise ValueError(f"cannot make a slug from {repo_or_name!r}")
    return s


def model_dir(batch: str, model: str) -> Path:
    """runs/<batch>/<slug>/ (created)."""
    if not batch:
        raise ValueError("a batch id is required (--batch)")
    d = runs_dir() / batch / slug(model)
    d.mkdir(parents=True, exist_ok=True)
    return d


def hosts_run_dir() -> Path:
    d = runs_dir() / "_hosts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def envs_dir(host: str) -> Path:
    d = runs_dir() / "_envs" / host
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path: Path | str, data: Any) -> Path:
    """Write JSON atomically (temp file in the same directory, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, indent=2, sort_keys=True, default=str)
            fh.write("\n")
        os.chmod(tmp, 0o644)   # mkstemp creates 0600; results are not secret (secrets never reach these files)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def read_json(path: Path | str) -> Any:
    with open(path) as fh:
        return json.load(fh)
