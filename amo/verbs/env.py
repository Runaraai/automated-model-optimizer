"""env create <engine> --vendor V --host H [--version X]: pull the pinned image (or build a uv venv) and smoke it."""
from __future__ import annotations

import datetime as dt

from .. import config, envs, hostsfile, paths, remote
from . import fail, out


def register(sub):
    p = sub.add_parser("env", help="engine environments on hosts")
    es = p.add_subparsers(dest="env_cmd", required=True)
    c = es.add_parser("create", help="pull/build the pinned engine env on a host and record exact versions")
    c.add_argument("engine")
    c.add_argument("--vendor", required=True)
    c.add_argument("--host", required=True)
    c.add_argument("--version", help="default: the pin marked default for engine+vendor")
    c.add_argument("--allow-users-box", action="store_true", help="permit a host marked owner: user")
    c.add_argument("--timeout", type=float, default=3600)
    c.add_argument("--adopt", metavar="VENV", help="use an env that already exists on the host (e.g. the rented image's "
                   "/venv/main); it must report the pinned engine version")
    c.set_defaults(fn=cmd_create)


def cmd_create(args) -> int:
    host = hostsfile.get(args.host)
    if host.vendor and host.vendor != args.vendor:
        return fail(args, f"{host.name} is a {host.vendor} host, not {args.vendor}")
    try:
        pin = config.choose_pin(args.engine, args.vendor, args.version)   # refuses unverified pins
        if getattr(args, "adopt", None):
            pin = {**pin, "_adopt": args.adopt}
        script, rec = envs.create_script(pin, host)
    except (config.PinError, ValueError) as e:
        return fail(args, f"refused: {e}", rc=2)
    if host.is_users_box and not args.allow_users_box:
        return fail(args, f"refused: {host.name} is owner: user; pass --allow-users-box only with the owner's permission", rc=2)
    if not args.execute:
        print(f"# DRY RUN: env create {args.engine} {pin['version']} on {host.name} ({rec['runtime']})")
        print(script)
        return 0
    res = remote.run(host, script, timeout_s=args.timeout, allow_users_box=args.allow_users_box)
    smoke = envs.parse_smoke(res.stdout)
    record = {"host": host.name, "engine": args.engine, "vendor": args.vendor, "version": str(pin["version"]),
              **rec, "smoke": smoke, "state": res.state, "rc": res.rc, "duration_s": round(res.duration_s, 1),
              "created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "stderr_tail": res.stderr[-1500:]}
    mismatch = smoke and smoke.get("engine_version") and str(smoke["engine_version"]) != str(pin["version"])
    if mismatch:
        record["warning"] = f"installed {smoke['engine_version']} != pinned {pin['version']}"
    ok = res.state == "done" and res.rc == 0 and smoke is not None and "engine_error" not in smoke
    if rec.get("adopted") and mismatch:
        ok = False                       # an adopted env must BE the pinned version, not merely import
    record["ok"] = bool(ok)
    paths.write_json(paths.envs_dir(host.name) / f"{args.engine}.json", record)
    line = (f"env {args.engine} {pin['version']} on {host.name}: " +
            (f"ok (engine {smoke.get('engine_version')}, torch {smoke.get('torch')}, {len(smoke.get('gpus') or [])} GPUs)"
             if ok else f"FAILED ({res.state or 'rc ' + str(res.rc)})") + (f"; WARNING {record['warning']}" if mismatch else ""))
    return out(args, line, record, rc=0 if ok else 1)
