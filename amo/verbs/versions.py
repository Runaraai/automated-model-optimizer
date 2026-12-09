"""versions list | versions verify: engine pins and whether their images/wheels exist (read-only registry checks)."""
from __future__ import annotations

import datetime as dt

from .. import config, registry
from . import out


def register(sub):
    p = sub.add_parser("versions", help="engine version pins (config/versions.yaml)")
    vs = p.add_subparsers(dest="versions_cmd", required=True)
    ls = vs.add_parser("list", help="show pins")
    ls.set_defaults(fn=cmd_list)
    v = vs.add_parser("verify", help="check every pinned image tag / wheel exists (no pull) and record it")
    v.add_argument("--no-write", action="store_true", help="report only; leave versions.yaml unchanged")
    v.set_defaults(fn=cmd_verify)


def cmd_list(args) -> int:
    pins = config.load_pins()
    rows = []
    for p in pins:
        inst = p.get("install") or {}
        rows.append({"engine": p["engine"], "vendor": p["vendor"], "version": str(p["version"]),
                     "default": bool(p.get("default")), "in_scope": p.get("in_scope", True),
                     "image": p.get("verified_image") or inst.get("image"), "verified": bool(p.get("verified")),
                     "needs": p.get("needs")})
    if not args.json:
        for r in rows:
            flag = "ok " if r["verified"] else ("-- " if r["in_scope"] else "n/a")
            print(f"{flag} {r['vendor']:7s} {r['engine']:12s} {r['version']:28s} {r['image'] or '(no image: ' + str(r['needs']) + ')'}")
    return out(args, f"{len(rows)} pins, {sum(r['verified'] for r in rows)} verified", rows) if args.json else 0


def verify_pin(pin: dict) -> tuple[bool, str | None, str]:
    """(verified, image that exists or None, detail)."""
    if pin.get("in_scope") is False:
        return False, None, "in_scope: false (listed for evidence; not checked)"
    inst = pin.get("install") or {}
    notes = []
    if inst.get("kind") == "image":
        candidates = [i for i in [inst.get("image"), *(inst.get("alternates") or [])] if i]
        if not candidates:
            return False, None, f"no image recorded ({pin.get('needs') or 'needs: find image'})"
        for img in candidates:
            ok, detail = registry.image_exists(img)
            notes.append(detail)
            if ok:
                return True, img, "; ".join(notes)
        return False, None, "; ".join(notes)
    if inst.get("kind") == "uv":
        if not inst.get("wheel"):
            return False, None, "uv pin without a wheel spec"
        ok, detail = registry.wheel_exists(inst["wheel"])
        return bool(ok), None, detail
    return False, None, f"unknown install kind {inst.get('kind')!r}"


def cmd_verify(args) -> int:
    pins = config.load_pins()
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results, rows = [], []
    for i, p in enumerate(pins):
        ok, img, detail = verify_pin(p)
        results.append(config.Verification(i, ok, now, img, detail))
        rows.append({"engine": p["engine"], "vendor": p["vendor"], "version": str(p["version"]),
                     "verified": ok, "image": img, "detail": detail})
        if not args.json:
            print(f"{'EXISTS ' if ok else 'MISSING'} {p['vendor']:7s} {p['engine']:12s} {str(p['version']):28s} {detail}")
    if not args.no_write:
        config.record_verification(results)
    n_ok = sum(r["verified"] for r in rows)
    return out(args, f"verified {n_ok}/{len(rows)} pins" + ("" if args.no_write else " (versions.yaml updated)"), rows)
