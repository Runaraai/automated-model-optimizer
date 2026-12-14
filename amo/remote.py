"""Run scripts on a host: the one execution interface every GPU step uses.

    result = remote.run("h100-a", script, timeout_s=600)
    remote.put("h100-a", "local/file", "/root/onboard/file")
    remote.get("h100-a", "/root/onboard/out/", "runs/.../out/")

Rules learned the hard way (runara-bench, 2026-12-09):

- sshd may print a login banner on stderr AFTER the command's stdout, so "the
  last line" of combined output is not the job's answer. A script that wants
  to report state prints a line `RUNARA_STATE=<value>` on stdout; `Result.state`
  is parsed from stdout only.
- stdin is detached (`-n` and stdin=DEVNULL) so a remote command cannot hang
  waiting for input, and keepalives stop a silent drop from hanging forever.
- The key comes from the host's ssh.key_path with IdentitiesOnly=yes, so the
  agent never offers a stray key to a stranger's box.

Safety: a host with `owner: user` is someone's own billed box. `run`, `put` and
`get` refuse it unless `allow_users_box=True`; callers only set that from an
explicit command-line flag.

Tests swap the backend: `remote.set_backend(FakeRemote(...))`.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from . import hostsfile
from .hostsfile import Host

SSH_OPTS = ["-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=4", "-o", "ConnectTimeout=20", "-o", "StrictHostKeyChecking=accept-new"]
STATE_RE = re.compile(r"^RUNARA_STATE=(\S+)\s*$", re.M)


class RemoteRefused(RuntimeError):
    """The host is not ours to touch without an explicit override."""


@dataclass
class Result:
    rc: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.timed_out

    @property
    def state(self) -> str | None:
        """The last RUNARA_STATE= value printed on stdout (never stderr)."""
        found = STATE_RE.findall(self.stdout or "")
        return found[-1] if found else None


class Backend(Protocol):
    def run(self, host: Host, script: str, timeout_s: float, env: dict[str, str] | None,
            stream_to: Path | None, stdin_text: str | None = None,
            secret_env: dict[str, str] | None = None) -> Result: ...
    def put(self, host: Host, local: str, remote: str, excludes: list[str] | None = None) -> Result: ...
    def get(self, host: Host, remote: str, local: str) -> Result: ...


def _env_prefix(env: dict[str, str] | None) -> str:
    if not env:
        return ""
    for k in env:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise ValueError(f"bad environment variable name {k!r}")
    return "".join(f"export {k}={shlex.quote(str(v))}; " for k, v in env.items())


def _exec(argv: list[str], timeout_s: float, stdin_text: str | None, stream_to: Path | None,
          cwd: str | None = None, extra_env: dict[str, str] | None = None) -> Result:
    t0 = time.monotonic()
    out_fh = open(stream_to, "w") if stream_to else None
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd,
                                env={**os.environ, **extra_env} if extra_env else None)
        try:
            out, err = proc.communicate(input=stdin_text, timeout=timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            timed_out = True
        if out_fh:
            out_fh.write(out or "")
        return Result(proc.returncode if not timed_out else -9, out or "", err or "", time.monotonic() - t0, timed_out)
    finally:
        if out_fh:
            out_fh.close()


class SshBackend:
    """ssh/rsync to real hosts; `local` runs through bash on this machine."""

    def _ssh_base(self, host: Host, with_stdin: bool = False) -> list[str]:
        port = str(host.ssh.get("port") or 22)
        argv = ["ssh", *([] if with_stdin else ["-n"]), "-p", port, *SSH_OPTS]
        key = host.ssh.get("key_path")
        if key:
            argv += ["-i", os.path.expanduser(str(key))]
        return argv + [host.ssh_target()]

    def run(self, host, script, timeout_s, env, stream_to, stdin_text=None, secret_env=None):
        body = _env_prefix(env) + script
        if host.is_local:
            return _exec(["bash", "-lc", body], timeout_s, stdin_text, stream_to, extra_env=secret_env)
        if secret_env:
            raise ValueError("secret_env is for the local host only; send secrets to a remote host over stdin_text")
        # the script travels as one quoted argument to `bash -lc`; stdin is detached (-n) unless stdin_text is given,
        # in which case it carries data (e.g. a token) that must never appear in argv
        return _exec(self._ssh_base(host, with_stdin=stdin_text is not None) + ["bash -lc " + shlex.quote(body)],
                     timeout_s, stdin_text, stream_to)

    def _rsync_e(self, host: Host) -> str:
        port = str(host.ssh.get("port") or 22)
        parts = ["ssh", "-p", port, *SSH_OPTS]
        key = host.ssh.get("key_path")
        if key:
            parts += ["-i", os.path.expanduser(str(key))]
        return " ".join(shlex.quote(p) for p in parts)

    def put(self, host, local, remote, excludes=None):
        ex = [f"--exclude={e}" for e in (excludes or [])]
        if host.is_local:
            return _exec(["rsync", "-a", *ex, local, remote], 3600, None, None)
        return _exec(["rsync", "-a", *ex, "-e", self._rsync_e(host), local, f"{host.ssh_target()}:{remote}"], 3600, None, None)

    def get(self, host, remote, local):
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        if host.is_local:
            return _exec(["rsync", "-a", remote, local], 3600, None, None)
        return _exec(["rsync", "-a", "-e", self._rsync_e(host), f"{host.ssh_target()}:{remote}", local], 3600, None, None)


@dataclass
class FakeRemote:
    """In-memory backend for tests. `responder(host, script)` returns (rc, stdout, stderr)."""
    responder: Callable[[Host, str], tuple[int, str, str]] = lambda h, s: (0, "RUNARA_STATE=done\n", "")
    calls: list[tuple[str, str, str]] = field(default_factory=list)   # (kind, host, payload)
    stdin_seen: list[str] = field(default_factory=list)                # what arrived on stdin (tests check delivery)
    secret_env_seen: list[dict] = field(default_factory=list)

    def run(self, host, script, timeout_s, env, stream_to, stdin_text=None, secret_env=None):
        if secret_env and not host.is_local:
            raise ValueError("secret_env is for the local host only")
        self.calls.append(("run", host.name, _env_prefix(env) + script))
        if stdin_text is not None:
            self.stdin_seen.append(stdin_text)
        if secret_env:
            self.secret_env_seen.append(dict(secret_env))
        rc, out, err = self.responder(host, script)
        if stream_to:
            Path(stream_to).write_text(out)
        return Result(rc, out, err, 0.01)

    def put(self, host, local, remote, excludes=None):
        self.calls.append(("put", host.name, f"{local} -> {remote}" + (f" excluding {excludes}" if excludes else "")))
        return Result(0, "", "", 0.0)

    def get(self, host, remote, local):
        self.calls.append(("get", host.name, f"{remote} -> {local}"))
        return Result(0, "", "", 0.0)


_backend: Backend = SshBackend()


def set_backend(b: Backend) -> Backend:
    global _backend
    old, _backend = _backend, b
    return old


def _resolve(host_name: str | Host, allow_users_box: bool) -> Host:
    host = host_name if isinstance(host_name, Host) else hostsfile.get(host_name)
    if host.is_users_box and not allow_users_box:
        raise RemoteRefused(f"{host.name} is marked owner: user (someone's own billed box); "
                            f"refusing to touch it without an explicit override")
    return host


def run(host_name: str | Host, script: str, timeout_s: float = 600, env: dict[str, str] | None = None,
        stream_to: Path | str | None = None, allow_users_box: bool = False, stdin_text: str | None = None,
        secret_env: dict[str, str] | None = None) -> Result:
    """Run `script` with bash on the host. `env` values are visible in the script text (not for secrets);
    secrets go in `stdin_text` (remote) or `secret_env` (local only)."""
    host = _resolve(host_name, allow_users_box)
    if not host.is_local and host.owner == "claude-bench":
        script = "touch /root/LEASE 2>/dev/null\n" + script   # keeps a held rental alive while amo uses it (hosts.IDLE_MIN)
    return _backend.run(host, script, timeout_s, env, Path(stream_to) if stream_to else None,
                        stdin_text=stdin_text, secret_env=secret_env)


def put(host_name: str | Host, local: str, remote_path: str, allow_users_box: bool = False,
        excludes: list[str] | None = None) -> Result:
    return _backend.put(_resolve(host_name, allow_users_box), local, remote_path, excludes=excludes)


def get(host_name: str | Host, remote_path: str, local: str, allow_users_box: bool = False) -> Result:
    return _backend.get(_resolve(host_name, allow_users_box), remote_path, local)
