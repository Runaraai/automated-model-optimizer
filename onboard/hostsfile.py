"""hosts/hosts.yaml: where GPU work can run.

The file stores ssh key PATHS, never keys. Each entry:

    name, provider (own|vast|aws|gcp|other), vendor (nvidia|amd|google|aws|qualcomm),
    card (an id from config/cards.yaml, or null), gpus, ssh {host, port, user, key_path},
    workdir, hf_cache, docker (bool), container_runtime (docker|podman|none),
    owner (user|claude-bench), status (unverified|ok|gone), notes

`owner: user` marks someone's own billed box. Nothing in this repo probes or
runs on such a host unless the caller passes an explicit override flag: those
boxes are never touched without asking.

The pseudo-host `local` (this machine) always exists and needs no entry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import paths

LOCAL = "local"
OWNERS = ("user", "claude-bench")
PROVIDERS = ("own", "vast", "aws", "gcp", "other", "local")


@dataclass
class Host:
    name: str
    provider: str = "other"
    vendor: str | None = None
    card: str | None = None
    gpus: int = 0
    ssh: dict[str, Any] = field(default_factory=dict)
    workdir: str = "/root/onboard"
    hf_cache: str = "/root/hf"
    docker: bool = False
    container_runtime: str = "none"
    owner: str = "user"
    status: str = "unverified"
    notes: str = ""

    @property
    def is_local(self) -> bool:
        return self.name == LOCAL

    @property
    def is_users_box(self) -> bool:
        return self.owner == "user" and not self.is_local

    def ssh_target(self) -> str:
        user = self.ssh.get("user") or "root"
        host = self.ssh.get("host")
        if not host:
            raise ValueError(f"host {self.name} has no ssh.host")
        return f"{user}@{host}"


def local_host() -> Host:
    return Host(name=LOCAL, provider="local", owner="claude-bench", status="ok", workdir=str(paths.repo_root() / "runs" / "_local"),
                hf_cache=str(Path.home() / ".cache" / "huggingface"), notes="this machine")


def load(path: Path | None = None) -> dict[str, Host]:
    """All hosts by name, plus `local`. A missing hosts.yaml is not an error (only `local` exists)."""
    path = path or paths.hosts_file()
    hosts: dict[str, Host] = {LOCAL: local_host()}
    if not Path(path).exists():
        return hosts
    data = yaml.safe_load(Path(path).read_text()) or {}
    entries = data.get("hosts", data if isinstance(data, list) else [])
    for e in entries:
        h = from_dict(e)
        if h.name in hosts:
            raise ValueError(f"duplicate host name {h.name!r} in {path}")
        hosts[h.name] = h
    return hosts


def from_dict(e: dict[str, Any]) -> Host:
    if "name" not in e:
        raise ValueError(f"host entry without a name: {e}")
    known = set(Host.__dataclass_fields__)
    extra = set(e) - known
    if extra:
        raise ValueError(f"host {e['name']}: unknown fields {sorted(extra)}")
    h = Host(**e)
    if h.owner not in OWNERS:
        raise ValueError(f"host {h.name}: owner must be one of {OWNERS}")
    if h.provider not in PROVIDERS:
        raise ValueError(f"host {h.name}: provider must be one of {PROVIDERS}")
    for bad in ("key", "private_key", "password", "token"):
        if bad in (h.ssh or {}):
            raise ValueError(f"host {h.name}: ssh.{bad} is not allowed; store key_path only")
    return h


def get(name: str, path: Path | None = None) -> Host:
    hosts = load(path)
    if name not in hosts:
        raise KeyError(f"unknown host {name!r}; known: {', '.join(sorted(hosts))}")
    return hosts[name]
