"""paths, cli dispatch, hosts file, remote execution rules, registry checks, versions config."""
from __future__ import annotations

import json
import stat

import pytest
import yaml

from onboard import cli, config, hostsfile, paths, registry, remote
from onboard.remote import Result


# ---------- paths ----------
def test_slug_rule():
    assert paths.slug("Qwen/Qwen3-30B-A3B") == "qwen3-30b-a3b"
    assert paths.slug("deepseek-ai/DeepSeek-V4-Flash") == "deepseek-v4-flash"
    assert paths.slug("zai-org/GLM-5.3_Flash ") == "glm-5-3-flash"
    with pytest.raises(ValueError):
        paths.slug("org/!!!")


def test_write_json_atomic_and_readable(root):
    p = paths.model_dir("b1", "Qwen/Qwen3-8B") / "x.json"
    paths.write_json(p, {"a": 1})
    assert paths.read_json(p) == {"a": 1}
    assert stat.S_IMODE(p.stat().st_mode) == 0o644
    assert p.parent == root / "runs" / "b1" / "qwen3-8b"
    assert not [q for q in p.parent.iterdir() if q.name.startswith(".")]


# ---------- cli ----------
def test_cli_discovers_part_a_verbs():
    names = cli.discover()
    for v in ("bench", "env", "hf", "hosts", "launch", "quality", "tune", "versions"):
        assert v in names


def test_global_flags_before_or_after_verb(root, capsys):
    p = cli.build_parser()
    a = p.parse_args(["--batch", "b1", "hosts", "list"])
    assert a.batch == "b1" and a.execute is False
    a = p.parse_args(["hosts", "list", "--batch", "b2", "--execute", "--json"])
    assert a.batch == "b2" and a.execute is True and a.json is True


# ---------- hosts ----------
def test_hosts_load_and_local(root):
    hs = hostsfile.load()
    assert {"local", "rented", "dockerbox", "usersbox"} <= set(hs)
    assert hs["usersbox"].is_users_box and not hs["rented"].is_users_box and not hs["local"].is_users_box


def test_hosts_refuse_secret_fields(tmp_path):
    f = tmp_path / "h.yaml"
    f.write_text(yaml.safe_dump({"hosts": [{"name": "x", "ssh": {"host": "h", "password": "p"}}]}))
    with pytest.raises(ValueError, match="key_path only"):
        hostsfile.load(f)


def test_example_hosts_file_is_valid():
    from tests.conftest import REPO
    hs = hostsfile.load(REPO / "hosts" / "hosts.example.yaml")
    assert all(h.owner in hostsfile.OWNERS for h in hs.values())


def test_hosts_check_refuses_users_box(fake, capsys):
    rc = cli.main(["hosts", "check", "usersbox", "--execute"])
    assert rc == 2 and fake.calls == []
    rc = cli.main(["hosts", "check", "usersbox", "--execute", "--i-own-this-check"])
    assert fake.calls and fake.calls[0][1] == "usersbox"


def test_hosts_check_parses_probe(fake, root):
    fake.responder = lambda h, s: (0, "== whoami: root@box\n== vendor: nvidia\n0, NVIDIA H100 80GB HBM3, 81559 MiB, 580.1\n"
                                      "== disk /root/onboard: 123456 KiB free\n== runtime: docker Docker version 27\nRUNARA_STATE=probed\n",
                                   "Welcome banner\nRUNARA_STATE=fake-in-stderr\n")
    rc = cli.main(["hosts", "check", "rented", "--execute"])
    assert rc == 0
    rec = paths.read_json(root / "runs" / "_hosts" / "rented.json")
    assert rec["reachable"] and rec["probe"]["vendor"] == "nvidia" and len(rec["probe"]["gpus"]) == 1
    assert rec["probe"]["disk_free_kib"]["/root/onboard"] == 123456


# ---------- remote ----------
def test_state_comes_from_stdout_only():
    r = Result(0, "work\nRUNARA_STATE=done\n", "banner\nRUNARA_STATE=failed\n", 1.0)
    assert r.state == "done"
    assert Result(0, "no marker", "RUNARA_STATE=done", 1.0).state is None


def test_remote_refuses_users_box(fake):
    with pytest.raises(remote.RemoteRefused):
        remote.run("usersbox", "echo hi")
    remote.run("usersbox", "echo hi", allow_users_box=True)
    assert fake.calls[-1][1] == "usersbox"


def test_ssh_argv_shape(root, monkeypatch):
    seen = {}

    def fake_exec(argv, timeout_s, stdin_text, stream_to, cwd=None, extra_env=None):
        seen["argv"], seen["stdin"] = argv, stdin_text
        return Result(0, "RUNARA_STATE=done\n", "", 0.1)

    monkeypatch.setattr(remote, "_exec", fake_exec)
    b = remote.SshBackend()
    h = hostsfile.get("rented")
    b.run(h, "echo hi", 10, None, None)
    a = seen["argv"]
    assert a[0] == "ssh" and "-n" in a and "IdentitiesOnly=yes" in a and "BatchMode=yes" in a
    assert "ServerAliveInterval=30" in a and "ConnectTimeout=20" in a and a[-2] == "root@198.51.100.7"
    b.run(h, "cat > f", 10, None, None, stdin_text="data")
    assert "-n" not in seen["argv"] and seen["stdin"] == "data"
    with pytest.raises(ValueError):
        b.run(h, "x", 10, None, None, secret_env={"HF_TOKEN": "x"})


# ---------- registry ----------
def test_split_image():
    assert registry.split_image("lmsysorg/sglang:v0.5.23-cu130") == ("docker.io", "lmsysorg/sglang", "v0.5.23-cu130")
    assert registry.split_image("ubuntu:24.04") == ("docker.io", "library/ubuntu", "24.04")
    assert registry.split_image("nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc16") == ("nvcr.io", "nvidia/tensorrt-llm/release", "1.3.0rc16")
    with pytest.raises(ValueError):
        registry.split_image("vastai/vllm")          # untagged: the image that cost three rentals


def test_registry_checks(monkeypatch):
    calls = []

    def fetch(method, url, headers):
        calls.append((method, url, headers))
        if "hub.docker.com" in url:
            return (200, b"{}") if url.endswith("/v0.34.0") else (404, b"")
        if "proxy_auth" in url:
            return 200, json.dumps({"token": "anon"}).encode()
        if "nvcr.io/v2" in url:
            assert headers["Authorization"] == "Bearer anon"
            return 200, b""
        if "pypi.org" in url:
            return (200, b"{}") if "0.34.0" in url else (404, b"")
        return 500, b""

    monkeypatch.setattr(registry, "fetch", fetch)
    assert registry.image_exists("vllm/vllm-openai:v0.34.0")[0] is True
    assert registry.image_exists("vastai/vllm:latest")[0] is False
    assert registry.image_exists("vastai/vllm")[0] is False
    assert registry.image_exists("nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc16")[0] is True
    assert registry.wheel_exists("vllm==0.34.0")[0] is True
    assert registry.wheel_exists("vllm==9.9.9")[0] is False
    assert all(m in ("GET", "HEAD") for m, _, _ in calls)   # read-only


# ---------- versions config ----------
def test_choose_pin_rules(root):
    pins = config.load_pins()
    p = config.choose_pin("vllm", "nvidia", pins=pins)
    assert p["version"] == "0.34.0"
    with pytest.raises(config.PinError, match="not verified"):
        config.choose_pin("atom", "amd", pins=pins)            # no image recorded
    with pytest.raises(config.PinError, match="in_scope"):
        config.choose_pin("vllm_tpu", "google", pins=pins)
    with pytest.raises(config.PinError, match="no pin"):
        config.choose_pin("vllm", "nvidia", "0.0.1", pins=pins)


def test_record_verification_keeps_comments(root):
    path = root / "config" / "versions.yaml"
    before = path.read_text()
    n = len(config.load_pins(path))
    config.record_verification([config.Verification(0, False, "2030-01-01T00:00:00Z", None, "x: y")], path)
    after = path.read_text()
    assert before.splitlines()[0] == after.splitlines()[0]          # header comment survives
    pins = config.load_pins(path)
    assert len(pins) == n and pins[0]["verified"] is False and pins[0]["checked_at"] == "2030-01-01T00:00:00Z"
    assert pins[0]["verify_detail"] == "x: y" and "verified_image" not in pins[0]


def test_versions_verify_verb(root, monkeypatch, capsys):
    monkeypatch.setattr(registry, "fetch", lambda m, u, h: (200, json.dumps({"token": "t"}).encode()))
    rc = cli.main(["versions", "verify"])
    assert rc == 0
    pins = config.load_pins()
    by = {(p["engine"], p["vendor"], str(p["version"])): p for p in pins}
    assert by[("vllm", "nvidia", "0.34.0")]["verified"] is True
    assert by[("atom", "amd", "0.1.8.dev77+gdf86c4829")]["verified"] is False   # no image: stays unverified


def test_cards_ids():
    from tests.conftest import REPO
    cards = config.load_cards(REPO / "config" / "cards.yaml")
    for cid in ("nvidia-h100-80gb-hbm3", "nvidia-b200", "nvidia-rtx-pro-6000-blackwell-server-edition",
                "nvidia-a100-sxm4-80gb", "nvidia-l40s", "nvidia-gb10", "amd-mi325x", "amd-mi350x", "amd-mi355x",
                "google-tpu-v6e", "aws-neuron-trn2"):
        assert cid in cards
    assert cards["nvidia-b200"]["memory_bytes"] == 191503007744
