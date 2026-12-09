"""config/versions.yaml and config/cards.yaml: loading, choosing a pin, and recording verification.

`record_verification` edits versions.yaml line by line (not a YAML round-trip) so the comments and evidence
notes in the file survive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import paths


def versions_file() -> Path:
    return paths.config_dir() / "versions.yaml"


def cards_file() -> Path:
    return paths.config_dir() / "cards.yaml"


def load_pins(path: Path | None = None) -> list[dict[str, Any]]:
    data = yaml.safe_load((path or versions_file()).read_text()) or {}
    return list(data.get("pins") or [])


def load_cards(path: Path | None = None) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load((path or cards_file()).read_text()) or {}
    return {c["id"]: c for c in data.get("cards") or []}


class PinError(ValueError):
    pass


def choose_pin(engine: str, vendor: str, version: str | None = None, pins: list[dict] | None = None,
               require_verified: bool = True) -> dict[str, Any]:
    """The pin for engine+vendor (the `default: true` one unless a version is given)."""
    pins = pins if pins is not None else load_pins()
    matches = [p for p in pins if p["engine"] == engine and p["vendor"] == vendor
               and (version is None and p.get("default") or version is not None and str(p["version"]) == str(version))]
    if not matches:
        known = sorted({f"{p['engine']}/{p['vendor']} {p['version']}" for p in pins})
        raise PinError(f"no pin for {engine} on {vendor}" + (f" version {version}" if version else "") +
                       f"; known: {', '.join(known)}")
    pin = matches[0]
    if pin.get("in_scope") is False:
        raise PinError(f"{engine}/{vendor} {pin['version']} is listed for evidence only (in_scope: false)")
    if require_verified and not pin.get("verified"):
        why = pin.get("needs") or "run `python -m onboard versions verify`"
        raise PinError(f"{engine}/{vendor} {pin['version']} is not verified ({why}); refusing to use it")
    return pin


@dataclass
class Verification:
    index: int                 # position of the pin in the file
    verified: bool
    checked_at: str
    verified_image: str | None
    detail: str


def record_verification(results: list[Verification], path: Path | None = None) -> None:
    path = path or versions_file()
    lines = path.read_text().splitlines(keepends=True)
    starts = [i for i, ln in enumerate(lines) if re.match(r"^  - engine:", ln)]
    by_idx = {r.index: r for r in results}
    out: list[str] = []
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        if n == 0:
            out.extend(lines[:start])
        block = lines[start:end]
        r = by_idx.get(n)
        if r is not None:
            block = [ln for ln in block if not re.match(r"^    (verified_image|verify_detail):", ln)]
            new_block = []
            for ln in block:
                if re.match(r"^    verified:", ln):
                    new_block.append(f"    verified: {'true' if r.verified else 'false'}\n")
                    if r.verified_image:
                        new_block.append(f"    verified_image: {r.verified_image}\n")
                    new_block.append(f"    verify_detail: {yaml.safe_dump(r.detail, width=1000).strip().removesuffix('...').strip()}\n")
                elif re.match(r"^    checked_at:", ln):
                    new_block.append(f"    checked_at: '{r.checked_at}'\n")
                else:
                    new_block.append(ln)
            block = new_block
        out.extend(block)
    if not starts:
        out = lines
    text = "".join(out)
    yaml.safe_load(text)  # never write a file we cannot read back
    path.write_text(text)
