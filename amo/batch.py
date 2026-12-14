"""Batch files (DESIGN.md "Batch file"): validation and `batch init`."""
from __future__ import annotations

import re
from pathlib import Path

from ._compat import load_yaml, model_dir, read_json, runs_root, slugify, write_json
from .cards import ENGINES_BY_VENDOR, load_cards, vendor_of
from .state import new_state, state_path

PRECISIONS = ("bf16", "fp16", "fp8", "nvfp4", "mxfp4", "int4", "int8")
# The app's M0_WORKLOADS (convex/lib/m0Plan.ts).
WORKLOADS = ("chat", "rag", "batch", "chat-32k", "rag-32k", "batch-32k")
BUDGET_KEYS = ("usd_total", "usd_per_model", "gpu_hours_per_model")


class BatchError(ValueError):
    pass


def validate(b: dict) -> dict:
    """Return the batch with each model's slug added; raise BatchError listing every problem."""
    errs: list[str] = []
    if not isinstance(b, dict):
        raise BatchError("batch file must be a mapping")
    bid = b.get("id")
    if not isinstance(bid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", bid or ""):
        errs.append("id: required, letters/digits/.-_ only")
    cards_known = load_cards()
    models = b.get("models")
    if not isinstance(models, list) or not models:
        errs.append("models: a non-empty list is required")
        models = []
    seen: dict[str, str] = {}
    for i, m in enumerate(models):
        if not isinstance(m, dict) or not isinstance(m.get("repo"), str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", m.get("repo", "")):
            errs.append(f"models[{i}].repo: expected 'org/name'")
            continue
        slug = slugify(m["repo"])
        if slug in seen:
            errs.append(f"models[{i}]: {m['repo']} has the same slug '{slug}' as {seen[slug]}")
        seen[slug] = m["repo"]
        m["slug"] = slug
        precs = list(m.get("precisions") or ["bf16"])
        ck = m.get("checkpoints") or {}
        if not isinstance(ck, dict):
            errs.append(f"models[{i}].checkpoints: mapping precision -> {{repo, revision}}")
            ck = {}
        for prec, rec in ck.items():
            if prec not in PRECISIONS:
                errs.append(f"models[{i}].checkpoints.{prec}: unknown precision; known {list(PRECISIONS)}")
            elif not isinstance(rec, dict) or not re.fullmatch(r"[\w.-]+/[\w.-]+", str(rec.get("repo", ""))):
                errs.append(f"models[{i}].checkpoints.{prec}.repo: expected 'org/name'")
            elif rec.get("revision") is not None and not re.fullmatch(r"[0-9a-f]{7,64}", str(rec["revision"])):
                errs.append(f"models[{i}].checkpoints.{prec}.revision: a commit sha (short or full)")
            elif prec not in precs:
                precs.append(prec)       # naming a checkpoint for a precision asks for that precision
        m["checkpoints"] = ck
        bad = [p for p in precs if p not in PRECISIONS]
        if bad:
            errs.append(f"models[{i}].precisions: unknown {bad}; known {list(PRECISIONS)}")
        m["precisions"] = precs
    cards = b.get("cards") or []
    if not cards:
        errs.append("cards: at least one card id is required")
    for c in cards:
        if c not in cards_known and vendor_of(c) is None:
            errs.append(f"cards: {c!r} is not a known card id and has no vendor prefix")
    engines = b.get("engines") or {}
    if not isinstance(engines, dict) or not engines:
        errs.append("engines: mapping vendor -> [engine, ...] is required")
        engines = {}
    for vendor, lst in engines.items():
        allowed = ENGINES_BY_VENDOR.get(vendor)
        if allowed is None:
            errs.append(f"engines: unknown vendor {vendor!r}")
            continue
        bad = [e for e in (lst or []) if e not in allowed]
        if bad:
            errs.append(f"engines.{vendor}: {bad} not in {list(allowed)}")
    for c in cards:
        v = vendor_of(c)
        if v and v not in engines:
            errs.append(f"cards: {c} is {v}, but engines has no {v} entry")
    wl = b.get("workloads") or []
    # app presets, or a fixed bench shape isl<N>-osl<M> (bench-only: the app has no such preset, so emit refuses it)
    bad = [w for w in wl if w not in WORKLOADS and not re.match(r"^isl\d+-osl\d+$", str(w))]
    if not wl:
        errs.append("workloads: at least one is required")
    if bad:
        errs.append(f"workloads: {bad} not in the app's {list(WORKLOADS)} and not an isl<N>-osl<M> shape")
    budget = b.get("budget") or {}
    for k in BUDGET_KEYS:
        v = budget.get(k)
        if not isinstance(v, (int, float)) or v <= 0:
            errs.append(f"budget.{k}: a positive number is required")
    if all(isinstance(budget.get(k), (int, float)) for k in ("usd_total", "usd_per_model")) and budget["usd_per_model"] > budget["usd_total"]:
        errs.append("budget.usd_per_model is larger than budget.usd_total")
    hosts = b.get("hosts") or []
    if not hosts:
        errs.append("hosts: name hosts from hosts/hosts.yaml or rent:<card>")
    for h in hosts:
        if not isinstance(h, str) or not h:
            errs.append(f"hosts: {h!r} is not a name")
        elif h.startswith("rent:"):
            c = h[5:]
            if c not in cards_known and vendor_of(c) is None:
                errs.append(f"hosts: {h} rents an unknown card")
            elif c not in cards:
                errs.append(f"hosts: {h} rents a card the batch does not target")
    slo = b.get("slo")
    if slo is not None:
        if not isinstance(slo, dict):
            errs.append("slo: mapping workload -> {ttft_p99_ms, tpot_p90_ms}")
        else:
            for w, lim in slo.items():
                if not isinstance(lim, dict) or set(lim) - {"ttft_p99_ms", "tpot_p90_ms"}:
                    errs.append(f"slo.{w}: only ttft_p99_ms and tpot_p90_ms are allowed")
                    continue
                for k, v in lim.items():
                    if v is not None and (not isinstance(v, (int, float)) or v <= 0):
                        errs.append(f"slo.{w}.{k}: a positive number or null")
    if errs:
        raise BatchError("; ".join(errs))
    return b


def load_batch(path: Path) -> dict:
    return validate(load_yaml(Path(path)))


def init(path: Path) -> dict:
    """Create runs/<id>/batch.json and one state.json per model. Existing states are kept."""
    b = load_batch(path)
    root = runs_root() / b["id"]
    write_json(root / "batch.json", b)
    created, kept = [], []
    for m in b["models"]:
        sp = state_path(b["id"], m["slug"])
        if sp.exists():
            kept.append(m["slug"])
            continue
        st = new_state(m["slug"], b["id"], m["repo"], precisions=m["precisions"])
        write_json(sp, st)
        created.append(m["slug"])
    return {"batch": b["id"], "created": created, "kept": kept, "dir": str(root)}


def batch_record(batch: str) -> dict:
    """The validated batch as written by init (runs/<id>/batch.json)."""
    b = read_json(runs_root() / batch / "batch.json")
    if b is None:
        raise BatchError(f"no runs/{batch}/batch.json: run `batch init` first")
    return b


def checkpoint_for(model: dict, precision: str) -> dict:
    """{repo, revision|None, separate: bool} of the checkpoint that serves `precision` for this model.
    A precision with no `checkpoints` entry is served from the model's main repo."""
    rec = (model.get("checkpoints") or {}).get(precision)
    if rec:
        return {"repo": rec["repo"], "revision": rec.get("revision"), "separate": True}
    return {"repo": model["repo"], "revision": model.get("revision"), "separate": False}


def owner_of_repo(batch: str, repo: str) -> tuple[str, str | None] | None:
    """(model slug, precision) for a repo named in the batch: (slug, None) for a model's main repo,
    (slug, precision) for a per-precision checkpoint; None if the batch does not name it."""
    try:
        models = batch_record(batch)["models"]
    except (BatchError, TypeError):
        return None
    for m in models:
        if m["repo"].lower() == repo.lower():
            return m["slug"], None
        for prec, rec in (m.get("checkpoints") or {}).items():
            if rec["repo"].lower() == repo.lower():
                return m["slug"], prec
    return None


def model_entry(batch: str, slug: str) -> dict:
    for m in batch_record(batch)["models"]:
        if m["slug"] == slug:
            return m
    raise BatchError(f"{slug} is not in batch {batch}")
