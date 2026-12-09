"""Shared fixtures: a temporary repo root (config copied in), a hosts file, a dummy HF token, and a fake remote."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from onboard import remote

REPO = Path(__file__).resolve().parent.parent
DUMMY_TOKEN = "hf_DUMMYtokenVALUEfor_tests_0123456789abcdef"

HOSTS_YAML = """
hosts:
  - name: rented
    provider: vast
    vendor: nvidia
    card: nvidia-h100-80gb-hbm3
    gpus: 1
    ssh: {host: 198.51.100.7, port: 40022, user: root, key_path: ~/.ssh/id_test}
    workdir: /root/onboard
    hf_cache: /root/hf
    docker: false
    container_runtime: none
    owner: claude-bench
    status: ok
  - name: dockerbox
    provider: own
    vendor: amd
    card: amd-mi355x
    gpus: 8
    ssh: {host: 198.51.100.8, port: 22, user: ubuntu, key_path: ~/.ssh/id_test}
    workdir: /data/onboard
    hf_cache: /data/hf
    docker: true
    container_runtime: docker
    owner: claude-bench
    status: ok
  - name: usersbox
    provider: vast
    vendor: nvidia
    card: nvidia-h100-80gb-hbm3
    gpus: 4
    ssh: {host: 198.51.100.9, port: 12345, user: root, key_path: ~/.ssh/id_test}
    owner: user
    status: unverified
"""


@pytest.fixture
def root(tmp_path, monkeypatch):
    shutil.copytree(REPO / "config", tmp_path / "config")
    (tmp_path / "runs").mkdir()
    hosts = tmp_path / "hosts.yaml"
    hosts.write_text(HOSTS_YAML)
    tok = tmp_path / "hf_token"
    tok.write_text(DUMMY_TOKEN + "\n")
    tok.chmod(0o600)
    monkeypatch.setenv("ONBOARD_ROOT", str(tmp_path))
    monkeypatch.setenv("ONBOARD_HOSTS", str(hosts))
    monkeypatch.setenv("ONBOARD_HF_TOKEN_FILE", str(tok))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return tmp_path


@pytest.fixture
def fake(root):
    f = remote.FakeRemote()
    old = remote.set_backend(f)
    yield f
    remote.set_backend(old)
