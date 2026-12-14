"""Per-model state machine (DESIGN.md "Per-model state machine").

`state.json` is the only record of where a model is. Agents change it through
`python3 -m amo state <slug> set <stage> <status>`, never by editing the file.
Writes take an exclusive lock on a sibling `state.json.lock` and replace the file
atomically, so two agents updating the same model cannot interleave.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import fcntl
from pathlib import Path
from typing import Iterator

from ._compat import model_dir, read_json, runs_root, write_json

STAGES = (
    "resolve", "intake", "fit", "support", "kernels", "balance",
    "candidates", "download", "launch", "tune", "spec", "bench", "quality", "emit", "review",
)
STATUSES = ("pending", "running", "done", "skipped", "blocked", "failed")
NEED_REASON = {"skipped", "blocked"}
# Statuses that claim progress on a stage: allowed only once every earlier stage is settled.
NEED_PREDECESSORS = {"running", "done", "skipped"}
SETTLED = {"done", "skipped"}


class StateError(ValueError):
    pass


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def new_state(model: str, batch: str, hf_repo: str, **extra) -> dict:
    st = {"model": model, "batch": batch, "hf_repo": hf_repo, "revision": None,
          "stages": {s: {"status": "pending", "at": None, "by": None, "outputs": [], "reason": ""} for s in STAGES},
          "history": []}
    st.update(extra)
    return st


def state_path(batch: str, slug: str) -> Path:
    return model_dir(batch, slug) / "state.json"


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def load(batch: str, slug: str) -> dict:
    st = read_json(state_path(batch, slug))
    if st is None:
        raise StateError(f"no state for {batch}/{slug}: run `batch init` first")
    return upgrade(st)


def upgrade(st: dict) -> dict:
    """A state file written before a stage was added (e.g. `spec`) gets that stage as pending."""
    for s in STAGES:
        st["stages"].setdefault(s, {"status": "pending", "at": None, "by": None, "outputs": [], "reason": ""})
    return st


def check_transition(st: dict, stage: str, status: str, reason: str) -> None:
    if stage not in STAGES:
        raise StateError(f"unknown stage {stage!r}; stages are {', '.join(STAGES)}")
    if status not in STATUSES:
        raise StateError(f"unknown status {status!r}; statuses are {', '.join(STATUSES)}")
    if status in NEED_REASON and not reason.strip():
        raise StateError(f"status {status!r} needs --reason")
    if status in NEED_PREDECESSORS:
        idx = STAGES.index(stage)
        open_ = [s for s in STAGES[:idx] if st["stages"][s]["status"] not in SETTLED]
        if open_:
            raise StateError(f"cannot mark {stage} {status}: earlier stages not done or skipped: {', '.join(open_)}")


def set_stage(batch: str, slug: str, stage: str, status: str, *, by: str = "cli",
              reason: str = "", outputs: list[str] | None = None, revision: str | None = None) -> dict:
    """Validate and apply one transition under the lock. Returns the new state."""
    path = state_path(batch, slug)
    with locked(path):
        st = load(batch, slug)
        check_transition(st, stage, status, reason)
        rec = {"status": status, "at": now(), "by": by, "outputs": list(outputs or []), "reason": reason}
        prev = st["stages"][stage]["status"]
        st["stages"][stage] = rec
        if revision:
            st["revision"] = revision
        st.setdefault("history", []).append({"stage": stage, "from": prev, **rec})
        write_json(path, st)
    return st


def next_action(st: dict) -> str:
    for s in STAGES:
        rec = st["stages"][s]
        stat = rec["status"]
        if stat in SETTLED:
            continue
        if stat == "pending":
            return f"start {s}"
        if stat == "running":
            return f"wait for {s} (running since {rec['at']}, by {rec['by']})"
        if stat == "blocked":
            return f"unblock {s}: {rec['reason']}"
        if stat == "failed":
            return f"fix {s}: {rec['reason'] or 'see outputs'}"
    return "finished"


ABBR = {"pending": ".", "running": "R", "done": "D", "skipped": "s", "blocked": "B", "failed": "F"}


def status_table(batch: str) -> str:
    root = runs_root() / batch
    rows = []
    for p in sorted(root.glob("*/state.json")):
        st = upgrade(read_json(p))
        rows.append((st["model"], "".join(ABBR[st["stages"][s]["status"]] for s in STAGES), next_action(st)))
    if not rows:
        return f"no models under {root}"
    width = max(len(r[0]) for r in rows)
    head = f"{'model'.ljust(width)}  {' '.join(s[:3] for s in STAGES)}  next"
    lines = [head]
    for m, marks, nxt in rows:
        lines.append(f"{m.ljust(width)}  {'   '.join(marks)}  {nxt}")
    lines.append("legend: D done, s skipped, R running, B blocked, F failed, . pending")
    return "\n".join(lines)
