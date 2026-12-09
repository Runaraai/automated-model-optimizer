#!/usr/bin/env python3
"""Keep the agent instruction files in sync.

Sources of truth:
  agents/<role>.md   role body (human-readable); contains a shared block
                     between <!-- shared:start --> and <!-- shared:end -->
  agents/_shared.md  the rules and report format every role follows
  agents/roles.yaml  frontmatter per role (description, tools, model)

Generated:
  the shared block inside every agents/<role>.md
  .claude/agents/<role>.md = YAML frontmatter + the agents/<role>.md body

Usage:
  python3 scripts/sync_agents.py          write
  python3 scripts/sync_agents.py --check  exit 1 if anything is out of date
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
AGENTS = ROOT / "agents"
CLAUDE_AGENTS = ROOT / ".claude" / "agents"
START, END = "<!-- shared:start -->", "<!-- shared:end -->"
ALLOWED_KEYS = ("name", "description", "tools", "model")


def roles() -> dict:
    return yaml.safe_load((AGENTS / "roles.yaml").read_text())


def with_shared(body: str, shared: str) -> str:
    if START not in body or END not in body:
        raise SystemExit(f"shared markers missing in a role file")
    head, rest = body.split(START, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{START}\n{shared.rstrip()}\n{END}{tail}"


def frontmatter(name: str, spec: dict) -> str:
    fm = {"name": name}
    for key in ALLOWED_KEYS[1:]:
        if key in spec:
            fm[key] = spec[key]
    text = yaml.safe_dump(fm, sort_keys=False, width=1000, allow_unicode=True)
    return f"---\n{text}---\n\n"


def expected() -> dict[Path, str]:
    shared = (AGENTS / "_shared.md").read_text()
    out: dict[Path, str] = {}
    for name, spec in roles().items():
        body = with_shared((AGENTS / f"{name}.md").read_text(), shared)
        out[AGENTS / f"{name}.md"] = body
        out[CLAUDE_AGENTS / f"{name}.md"] = frontmatter(name, spec) + body
    return out


def main(argv: list[str]) -> int:
    check = "--check" in argv
    stale = []
    for path, text in expected().items():
        current = path.read_text() if path.exists() else None
        if current != text:
            stale.append(path.relative_to(ROOT))
            if not check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
    if check and stale:
        print("out of date: " + ", ".join(map(str, stale)) + " (run python3 scripts/sync_agents.py)")
        return 1
    print(f"{'stale' if check else 'wrote'} {len(stale)} file(s)" if stale else "agents in sync")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
