"""launch <model> --candidate N --host H: start the candidate's server once, time its start-up phases
(weights loaded, compile, graph capture, /health, first answer; runara-bench B1 protocol), run 3 smoke prompts,
stop it and time the stop. Writes runs/<batch>/<slug>/launch/<id>.json (+ server.log under launch/<id>/)."""
from __future__ import annotations

import datetime as dt

from .. import engines, execution, paths
from . import fail, out


def register(sub):
    p = sub.add_parser("launch", help="start a candidate once: start-up phases + smoke prompts")
    p.add_argument("slug", help="model slug or repo")
    p.add_argument("--candidate", required=True, help="candidate id or 0-based index in candidates.json")
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, default=execution.DEFAULT_PORT)
    p.add_argument("--health-timeout", type=float, default=1800)
    p.add_argument("--allow-users-box", action="store_true")
    p.set_defaults(fn=cmd_launch)


def cmd_launch(args) -> int:
    if not getattr(args, "batch", None):
        return fail(args, "--batch is required")
    cand = execution.load_candidate(args.batch, args.slug, args.candidate)
    host = execution.resolve_host(args.host)
    cand = execution.with_model_path(cand, args.batch, args.slug, host)
    slug = paths.slug(args.slug)
    try:
        engines.validate(cand)
        execution.pin_for(cand)
    except Exception as e:  # noqa: BLE001
        return fail(args, f"refused: {e}", rc=2)
    env_rec = execution.env_record(host, cand["engine"])
    rdir = execution.remote_out_dir(host, args.batch, slug, "launch", str(cand["id"]))
    spec = execution.probe_spec(cand, host, env_rec, rdir, port=args.port, tag=f"{slug}-{cand['id']}",
                                health_timeout_s=args.health_timeout)
    if not args.execute:
        print(f"# DRY RUN: launch {slug} candidate {cand['id']} on {host.name} via {spec['_how']}")
        print("# serve command:", engines.serve_command(cand, args.port))
        print("# app gaps:", engines.app_gaps(cand) or "none")
        return out(args, "dry run", spec) if args.json else 0
    if env_rec is None or not env_rec.get("ok"):
        return fail(args, f"no working env for {cand['engine']} on {host.name}; run `env create` first", rc=2)
    local = paths.model_dir(args.batch, slug) / "launch" / str(cand["id"])
    r = execution.run_probe(host, spec, local, timeout_s=args.health_timeout + 600, allow_users_box=args.allow_users_box)
    res = r["result"] or {}
    rec = {"candidate": cand, "host": host.name, "at": dt.datetime.now(dt.timezone.utc).isoformat(),
           "serve_command": engines.serve_command(cand, args.port), "how": spec["_how"],
           "phases_s": res.get("phases_s"), "stop_s": res.get("stop_s"), "gpu_free_after_stop_s": res.get("gpu_free_after_stop_s"),
           "gpu_used_mib_serving": res.get("gpu_used_mib_serving"), "smoke": res.get("smoke"),
           "error": res.get("error"), "ok": bool(res.get("ok")), "state": r["state"], "rc": r["rc"],
           "log_dir": str(local), "app_gaps": engines.app_gaps(cand)}
    paths.write_json(paths.model_dir(args.batch, slug) / "launch" / f"{cand['id']}.json", rec)
    ph = rec["phases_s"] or {}
    line = (f"launch {slug}/{cand['id']} on {host.name}: " +
            (f"health {ph.get('health_ok')} s, first answer {ph.get('first_answer')} s, stop {rec['stop_s']} s"
             if rec["ok"] else f"FAILED: {rec['error'] or r['state']}"))
    return out(args, line, rec, rc=0 if rec["ok"] else 1)
