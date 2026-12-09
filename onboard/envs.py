"""Engine environments on a host: a pinned container image, or a uv venv where there is no container runtime.

An env record (runs/_envs/<host>/<engine>.json) is what launch/tune/bench use to run an engine:

    {"host": "h100-a", "engine": "vllm", "version": "0.34.0", "vendor": "nvidia",
     "runtime": "docker" | "podman" | "venv",
     "image": "vllm/vllm-openai:v0.34.0" | null, "python": "/root/onboard/envs/vllm-0.34.0/bin/python" | null,
     "smoke": {"engine_version": ..., "torch": ..., "cuda": ..., "hip": ..., "gpus": [...]}, ...}

`container_prefix()` builds the `docker run ...` words for a GPU container on that vendor.
"""
from __future__ import annotations

import json
import shlex
from typing import Any

from .hostsfile import Host

IMPORT_NAME = {"vllm": "vllm", "sglang": "sglang", "trtllm": "tensorrt_llm", "atom": "atom"}

SMOKE_PY = r"""
import json, importlib
r = {}
try:
    m = importlib.import_module(%(mod)r); r["engine_version"] = getattr(m, "__version__", None)
except Exception as e:
    r["engine_error"] = f"{type(e).__name__}: {e}"[:500]
try:
    import torch
    r["torch"] = torch.__version__; r["cuda"] = torch.version.cuda; r["hip"] = getattr(torch.version, "hip", None)
    r["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
except Exception as e:
    r["torch_error"] = f"{type(e).__name__}: {e}"[:500]
print("ONBOARD_SMOKE " + json.dumps(r))
"""


def gpu_flags(vendor: str) -> list[str]:
    if vendor == "nvidia":
        return ["--gpus", "all"]
    if vendor == "amd":
        return ["--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video",
                "--security-opt", "seccomp=unconfined", "--cap-add", "SYS_PTRACE"]
    raise ValueError(f"no container GPU flags for vendor {vendor!r}")


def container_prefix(runtime: str, vendor: str, image: str, host: Host, name: str | None = None,
                     env: dict[str, str] | None = None, detach: bool = False) -> list[str]:
    words = [runtime, "run", "--rm", "--ipc=host", "--network", "host", "--shm-size", "32g",
             *gpu_flags(vendor), "-v", f"{host.hf_cache}:{host.hf_cache}", "-v", f"{host.workdir}:{host.workdir}"]
    if name:
        words += ["--name", name]
    if detach:
        words.append("-d")
    for k, v in (env or {}).items():
        words += ["-e", f"{k}={v}"]
    return words + [image]


def smoke_cmd(engine: str) -> str:
    return SMOKE_PY % {"mod": IMPORT_NAME.get(engine, engine)}


def create_script(pin: dict[str, Any], host: Host) -> tuple[str, dict[str, Any]]:
    """(bash script, partial env record). Container hosts pull the image; others build a uv venv."""
    engine, vendor, version = pin["engine"], pin["vendor"], str(pin["version"])
    inst = pin.get("install") or {}
    runtime = host.container_runtime if host.docker and host.container_runtime in ("docker", "podman") else "venv"
    smoke = smoke_cmd(engine)
    if runtime != "venv":
        image = pin.get("verified_image") or inst.get("image")
        if not image:
            raise ValueError(f"{engine}/{vendor} {version} has no image")
        run = container_prefix(runtime, vendor, image, host) + ["python3", "-c", smoke]
        script = "\n".join([
            "set -euo pipefail",
            f"{runtime} pull {shlex.quote(image)}",
            " ".join(shlex.quote(w) for w in run),
            "echo RUNARA_STATE=done",
        ])
        return script, {"runtime": runtime, "image": image, "python": None}
    wheel = inst.get("wheel")
    if not wheel:
        raise ValueError(f"{host.name} has no container runtime and {engine}/{vendor} {version} has no wheel to install "
                         f"into a venv; give the host a container runtime or add install.wheel to the pin")
    venv = f"{host.workdir.rstrip('/')}/envs/{engine}-{version}"
    py = f"{venv}/bin/python"
    script = "\n".join([
        "set -euo pipefail",
        "command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }",
        f"[ -x {shlex.quote(py)} ] || uv venv -q --python 3.12 {shlex.quote(venv)}",
        f"uv pip install -q --python {shlex.quote(py)} {shlex.quote(wheel)}",
        f"{shlex.quote(py)} -c {shlex.quote(smoke)}",
        "echo RUNARA_STATE=done",
    ])
    return script, {"runtime": "venv", "image": None, "python": py, "venv": venv, "wheel": wheel}


def parse_smoke(stdout: str) -> dict[str, Any] | None:
    for ln in stdout.splitlines():
        if ln.startswith("ONBOARD_SMOKE "):
            return json.loads(ln[len("ONBOARD_SMOKE "):])
    return None
