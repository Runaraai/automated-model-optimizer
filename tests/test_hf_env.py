"""hf resolve/download (incl. the token never leaking), env create."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from amo import cli, envs, hf_api, hostsfile, paths, secrets
from tests.conftest import DUMMY_TOKEN, REPO

FIX = REPO / "tests" / "fixtures"


def _hub(gated_config=False, seen_headers=None):
    """Fake Hub built from the live-resolved Qwen3-8B fixture."""
    rec = json.loads((FIX / "hf_qwen_qwen3-8b.json").read_text())
    info = {"sha": rec["revision"], "siblings": [{"rfilename": f["name"], "size": f["size"]} for f in rec["selected"]]
            + [{"rfilename": "original/consolidated.pth", "size": 999}],
            "gated": "manual" if gated_config else False, "cardData": {"license": "apache-2.0"}, "tags": []}
    cfg = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "torch_dtype": "bfloat16"}

    def get(url, headers):
        if seen_headers is not None:
            seen_headers.append(headers)
        if "/api/models/" in url:
            return 200, json.dumps(info).encode()
        if url.endswith("config.json"):
            return (403, b"") if gated_config else (200, json.dumps(cfg).encode())
        return 404, b""
    return get, rec


def test_resolve_from_fixture(root, monkeypatch):
    headers = []
    get, rec = _hub(seen_headers=headers)
    monkeypatch.setattr(hf_api, "get", get)
    r = hf_api.resolve("Qwen/Qwen3-8B")
    assert r["revision"] == rec["revision"] and r["weights_files"] == 5
    assert r["download_bytes"] == rec["download_bytes"]          # subfolder files excluded
    assert r["trust_remote_code"] is False and r["precision"]["dtype"] == "bfloat16"
    assert all(h.get("Authorization") == f"Bearer {DUMMY_TOKEN}" for h in headers)   # token used as a header
    assert DUMMY_TOKEN not in json.dumps(r)


def test_live_fixture_sizes():
    a = json.loads((FIX / "hf_qwen_qwen3-30b-a3b.json").read_text())
    assert a["weights_files"] == 16 and 60e9 < a["download_bytes"] < 62e9     # 61.1 GB, matches runara-bench B1
    b = json.loads((FIX / "hf_qwen_qwen3-8b.json").read_text())
    assert b["weights_files"] == 5 and 16e9 < b["download_bytes"] < 17e9


def test_gated_reports_blocked(root, monkeypatch, capsys):
    get, _ = _hub(gated_config=True)
    monkeypatch.setattr(hf_api, "get", get)
    rc = cli.main(["--batch", "b1", "hf", "resolve", "meta-llama/Llama-3.1-8B-Instruct"])
    assert rc == 3
    rec = paths.read_json(root / "runs" / "b1" / "llama-3-1-8b-instruct" / "hf.json")
    assert rec["status"] == "blocked" and "blocked: token lacks gated access" in rec["reason"]
    assert "meta-llama/Llama-3.1-8B-Instruct" in rec["reason"] and DUMMY_TOKEN not in json.dumps(rec)


def test_token_resolution_order(root, monkeypatch, tmp_path):
    assert secrets.hf_token() == (DUMMY_TOKEN, "file")
    monkeypatch.setenv("HF_TOKEN", "hf_fromenv")
    assert secrets.hf_token() == ("hf_fromenv", "env")
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("AMO_HF_TOKEN_FILE", str(tmp_path / "missing"))
    assert secrets.hf_token() == (None, "none")
    assert secrets.redact(f"x {DUMMY_TOKEN} y", DUMMY_TOKEN) == "x [REDACTED] y"


def _all_text(root: Path) -> str:
    return "\n".join(p.read_text(errors="ignore") for p in root.rglob("*") if p.is_file() and p.name != "hf_token")


@pytest.mark.parametrize("host", ["rented", "local"])
def test_download_never_leaks_token(root, fake, monkeypatch, capsys, host):
    get, rec = _hub()
    monkeypatch.setattr(hf_api, "get", get)
    # the "host" echoes everything it can see, including its env, to prove the token is not in any of it
    fake.responder = lambda h, s: (0, f"AMO_DOWNLOAD {{\"bytes\": {rec['download_bytes']}, \"t0\": 0, \"t1\": 50, \"dest\": \"/root/hf/Qwen/Qwen3-8B\"}}\n"
                                      f"AMO_SHA abc  model-00001-of-00005.safetensors\nRUNARA_STATE=done\n", "")
    rc = cli.main(["--batch", "b1", "hf", "resolve", "Qwen/Qwen3-8B"])
    assert rc == 0
    rc = cli.main(["--batch", "b1", "hf", "download", "Qwen/Qwen3-8B", "--host", host, "--execute", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    scripts_and_argv = json.dumps(fake.calls)
    assert DUMMY_TOKEN not in scripts_and_argv, "token in a remote script/argv"
    assert DUMMY_TOKEN not in captured.out + captured.err, "token printed"
    assert DUMMY_TOKEN not in _all_text(root / "runs"), "token written to runs/"
    d = paths.read_json(root / "runs" / "b1" / "qwen3-8b" / "download.json")
    assert d["gb_per_s"] == round(rec["download_bytes"] / 50 / 1e9, 3) and d["sha256"]
    if host == "rented":
        assert fake.stdin_seen == [DUMMY_TOKEN + "\n"] and d["token_delivery"].startswith("ssh stdin")
        script = fake.calls[-1][2]
        assert "umask 077" in script and "trap 'rm -f \"$TOKF\"' EXIT" in script and 'export HF_TOKEN="$(cat "$TOKF")"' in script
    else:
        assert fake.secret_env_seen == [{"HF_TOKEN": DUMMY_TOKEN}] and fake.stdin_seen == []


def test_download_script_contents(root):
    host = hostsfile.get("rented")
    rec = json.loads((FIX / "hf_qwen_qwen3-8b.json").read_text())
    script, dest = __import__("amo.verbs.hf", fromlist=["x"]).download_script(host, rec)
    assert dest == "/root/hf/Qwen/Qwen3-8B"
    assert "HF_HUB_DISABLE_XET=1" in script and "max_workers=16" in script and rec["revision"] in script
    assert "RUNARA_STATE=refused-disk" in script and str(int(rec["download_bytes"] * 1.1)) in script
    assert "HF_TOKEN" not in script


def test_download_dry_run_does_nothing(root, fake, monkeypatch, capsys):
    get, _ = _hub()
    monkeypatch.setattr(hf_api, "get", get)
    assert cli.main(["--batch", "b1", "hf", "download", "Qwen/Qwen3-8B", "--host", "rented"]) == 0
    assert fake.calls == [] and DUMMY_TOKEN not in capsys.readouterr().out


def test_download_refuses_users_box(root, fake, monkeypatch):
    get, _ = _hub()
    monkeypatch.setattr(hf_api, "get", get)
    assert cli.main(["--batch", "b1", "hf", "download", "Qwen/Qwen3-8B", "--host", "usersbox", "--execute"]) == 2
    assert fake.calls == []


# ---------- env ----------
def _verify_all(root):
    p = root / "config" / "versions.yaml"
    p.write_text(p.read_text().replace("verified: false", "verified: true"))


def test_env_create_docker_and_venv(root, fake, capsys):
    _verify_all(root)
    fake.responder = lambda h, s: (0, 'AMO_SMOKE {"engine_version": "0.31.0+rocm723", "torch": "2.13", "hip": "7.2", "gpus": ["MI355X"]}\nRUNARA_STATE=done\n', "")
    # AMD pins have no image: refused even when marked verified
    assert cli.main(["env", "create", "vllm", "--vendor", "amd", "--host", "dockerbox", "--execute"]) == 2
    fake.responder = lambda h, s: (0, 'AMO_SMOKE {"engine_version": "0.34.0", "torch": "2.14.0", "cuda": "13.0", "gpus": ["H100"]}\nRUNARA_STATE=done\n', "")
    assert cli.main(["env", "create", "vllm", "--vendor", "nvidia", "--host", "rented", "--execute"]) == 0
    rec = paths.read_json(root / "runs" / "_envs" / "rented" / "vllm.json")
    assert rec["runtime"] == "venv" and rec["ok"] and rec["smoke"]["engine_version"] == "0.34.0"
    assert "uv pip install" in fake.calls[-1][2] and "vllm==0.34.0" in fake.calls[-1][2]


def test_env_refuses_unverified(root, fake):
    p = root / "config" / "versions.yaml"
    p.write_text(p.read_text().replace("verified: true", "verified: false"))
    assert cli.main(["env", "create", "vllm", "--vendor", "nvidia", "--host", "rented", "--execute"]) == 2
    assert fake.calls == []


def test_container_script(root):
    pin = {"engine": "sglang", "vendor": "nvidia", "version": "0.5.23", "verified_image": "lmsysorg/sglang:v0.5.23-cu130",
           "install": {"kind": "image", "image": "lmsysorg/sglang:v0.5.23-cu130"}}
    h = hostsfile.Host(name="d", docker=True, container_runtime="docker", owner="claude-bench", ssh={"host": "x"})
    script, rec = envs.create_script(pin, h)
    assert "docker pull lmsysorg/sglang:v0.5.23-cu130" in script and "--gpus all" in script and rec["runtime"] == "docker"
    assert envs.gpu_flags("amd")[:2] == ["--device", "/dev/kfd"]
    assert envs.parse_smoke('x\nAMO_SMOKE {"a": 1}\n') == {"a": 1}


def test_venv_script_apt_index_and_adopt(root):
    h = hostsfile.Host(name="v", docker=False, container_runtime="none", owner="claude-bench", ssh={"host": "x"},
                       workdir="/root/onboard")
    pin = {"engine": "trtllm", "vendor": "nvidia", "version": "1.3.0rc16",
           "install": {"kind": "image", "wheel": "tensorrt_llm==1.3.0rc16", "extra_index_url": "https://pypi.nvidia.com",
                       "apt": ["libopenmpi-dev", "bad;rm -rf /"]}}
    script, rec = envs.create_script(pin, h)
    assert "apt-get install -y -qq libopenmpi-dev" in script and "rm -rf" not in script       # unsafe package names dropped
    assert "--extra-index-url https://pypi.nvidia.com" in script and rec["runtime"] == "venv"
    s2, r2 = envs.create_script({**pin, "engine": "vllm", "version": "0.34.0", "_adopt": "/venv/main/"}, h)
    assert r2["adopted"] and r2["python"] == "/venv/main/bin/python" and "uv pip install" not in s2
