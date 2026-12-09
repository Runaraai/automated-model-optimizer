"""Shared plumbing for launch / tune / bench / quality: load a candidate, wrap its serve command for the host's
environment (container or venv), ship server_probe.py plus a JSON spec, run it, and bring the result back.

Inputs it relies on:
- runs/<batch>/<slug>/candidates.json  (PART B) : {"candidates": [<candidate>, ...]}; the format is documented in
  amo/engines.py. `--candidate` takes an id or a 0-based index.
- runs/_envs/<host>/<engine>.json      (env create) : container image or venv python for that engine.
"""
from __future__ import annotations

import json
import shlex
import tempfile
from pathlib import Path
from typing import Any

from . import config, engines, envs, hostsfile, paths, remote
from .hostsfile import Host

PROBE_SRC = Path(__file__).resolve().parent / "remote_scripts" / "server_probe.py"
DEFAULT_PORT = 8000


def load_candidate(batch: str, model: str, which: str) -> dict[str, Any]:
    path = paths.model_dir(batch, model) / "candidates.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist (run `candidates` first)")
    data = paths.read_json(path)
    cands = data.get("candidates", data) if isinstance(data, dict) else data
    for c in cands:
        if str(c.get("id")) == str(which):
            return c
    if str(which).isdigit() and int(which) < len(cands):
        return cands[int(which)]
    raise KeyError(f"no candidate {which!r} in {path} (ids: {[c.get('id') for c in cands]})")


def with_model_path(candidate: dict[str, Any], batch: str, model: str, host: Host) -> dict[str, Any]:
    """Fill candidate.model.path (where the checkpoint lives ON the host) when candidates.json left it empty:
    the `dest` of a finished download record for that repo (download.json / download-<precision>.json), else the
    download script's own rule <hf_cache>/<repo>."""
    m = dict(candidate.get("model") or {})
    if m.get("path"):
        return candidate
    d = paths.model_dir(batch, model)
    for f in sorted(d.glob("download*.json")):
        rec = paths.read_json(f) or {}
        if (rec.get("repo") or "").lower() == str(m.get("repo", "")).lower() and rec.get("host") == host.name \
                and rec.get("state") == "done" and rec.get("dest"):
            m["path"] = rec["dest"]
            break
    else:
        m["path"] = f"{host.hf_cache.rstrip('/')}/{m['repo']}"
    return {**candidate, "model": m}


def env_record(host: Host, engine: str) -> dict[str, Any] | None:
    p = paths.envs_dir(host.name) / f"{engine}.json"
    return paths.read_json(p) if p.exists() else None


def wrap(candidate: dict[str, Any], host: Host, env_rec: dict[str, Any] | None, port: int, tag: str
         ) -> tuple[list[str], list[str] | None, str]:
    """(cmd argv, stop_cmd argv or None, how) for running the candidate's server on this host."""
    serve = engines.serve_argv(candidate, port)
    eenv = engines.engine_env(candidate)
    if env_rec is None:
        # dry-run friendly placeholder; execute paths refuse before this
        return serve, None, "no env record (run `env create` first)"
    if env_rec.get("runtime") in ("docker", "podman"):
        image = candidate.get("image") or env_rec["image"]
        name = f"onboard-{tag}"
        cmd = envs.container_prefix(env_rec["runtime"], candidate["vendor"], image, host, name=name, env=eenv) + serve
        return cmd, [env_rec["runtime"], "stop", "-t", "30", name], f"{env_rec['runtime']} {image}"
    venv = env_rec.get("venv") or str(Path(env_rec["python"]).parent.parent)
    exports = "".join(f"export {k}={shlex.quote(v)}; " for k, v in eenv.items())
    line = f"source {shlex.quote(venv)}/bin/activate && {exports}exec " + " ".join(shlex.quote(w) for w in serve)
    return ["bash", "-lc", line], None, f"venv {venv}"


def probe_spec(candidate, host, env_rec, out_dir_remote: str, port: int = DEFAULT_PORT, tag: str = "x",
               probes=None, greedy=None, while_up=None, health_timeout_s=1800) -> dict[str, Any]:
    cmd, stop_cmd, how = wrap(candidate, host, env_rec, port, tag)
    return {"cmd": cmd, "stop_cmd": stop_cmd, "engine": candidate["engine"], "port": port,
            "health_timeout_s": health_timeout_s, "out_dir": out_dir_remote, "smoke_prompts": 3,
            "probes": probes or [], "greedy": greedy, "while_up": while_up or [],
            "gpu_query": candidate["vendor"] if candidate["vendor"] in ("nvidia", "amd") else None, "_how": how}


def remote_out_dir(host: Host, batch: str, slug: str, *parts: str) -> str:
    return "/".join([host.workdir.rstrip("/"), "runs", batch, slug, *parts])


def run_probe(host: Host, spec: dict[str, Any], local_out: Path, timeout_s: float,
              allow_users_box: bool = False) -> dict[str, Any]:
    """Ship server_probe.py + spec, run it, fetch the out dir, return the parsed result (never raises on a failed server)."""
    rdir = spec["out_dir"]
    tools = f"{host.workdir.rstrip('/')}/tools"
    with tempfile.TemporaryDirectory() as td:
        spec_path = Path(td) / "spec.json"
        spec_path.write_text(json.dumps({k: v for k, v in spec.items() if not k.startswith("_")}))
        remote.run(host, f"mkdir -p {shlex.quote(tools)} {shlex.quote(rdir)}", timeout_s=60, allow_users_box=allow_users_box)
        remote.put(host, str(PROBE_SRC), f"{tools}/server_probe.py", allow_users_box=allow_users_box)
        remote.put(host, str(spec_path), f"{rdir}/spec.json", allow_users_box=allow_users_box)
    res = remote.run(host, f"python3 {shlex.quote(tools)}/server_probe.py {shlex.quote(rdir)}/spec.json",
                     timeout_s=timeout_s, allow_users_box=allow_users_box)
    local_out.mkdir(parents=True, exist_ok=True)
    remote.get(host, rdir.rstrip("/") + "/", str(local_out) + "/", allow_users_box=allow_users_box)
    parsed = None
    for ln in res.stdout.splitlines():
        if ln.startswith("AMO_RESULT "):
            parsed = json.loads(ln[len("AMO_RESULT "):])
    return {"state": res.state, "rc": res.rc, "duration_s": round(res.duration_s, 1), "result": parsed,
            "stderr_tail": res.stderr[-1500:]}


def resolve_host(name: str) -> Host:
    return hostsfile.get(name)


def pin_for(candidate: dict[str, Any]) -> dict[str, Any]:
    return config.choose_pin(candidate["engine"], candidate["vendor"], str(candidate["version"]))
