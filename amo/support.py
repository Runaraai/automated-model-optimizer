"""`support`: does an engine support this architecture and quantization?

The engine is asked, not guessed. `probe_script(engine)` returns a Python
program that runs INSIDE the engine's environment on a host, imports the
engine's own model registry and quantization list, and prints one JSON line.
`parse_probe` turns that line into a support record; anything the probe could
not import is reported with the error text verbatim and `supported: null`
(unknown), which is different from `false` (the registry does not list it).

`from_source` is an offline first pass against local source checkouts
(../vllm, ../sglang/sglang): it reads the registries as text, so it needs no
GPU and no environment, but it reflects the checkout's version, not the pinned
engine version. Its records say which.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from .paths import sibling_dir

ENGINE_PROBES = {
    # (module, attribute or callable) tried in order; the first that imports wins.
    "vllm": {
        "version": "vllm.__version__",
        "registry": ["vllm.model_executor.models:ModelRegistry.get_supported_archs()"],
        "quant": ["vllm.model_executor.layers.quantization:QUANTIZATION_METHODS"],
    },
    "sglang": {
        "version": "sglang.__version__",
        "registry": ["sglang.srt.models.registry:ModelRegistry.get_supported_archs()"],
        "quant": ["sglang.srt.layers.quantization:QUANTIZATION_METHODS"],
    },
    "trtllm": {
        # Import paths for the PyTorch backend's auto-model table; unverified against a
        # pinned TRT-LLM install from this laptop (no local checkout). A failed import is
        # reported verbatim, never read as "unsupported".
        "version": "tensorrt_llm.__version__",
        "registry": ["tensorrt_llm._torch.models.modeling_utils:MODEL_CLASS_MAPPING",
                     "tensorrt_llm._torch.models:MODEL_CLASS_MAPPING"],
        "quant": ["tensorrt_llm.quantization:QuantAlgo"],
    },
    "atom": {
        # ROCm ATOM: no local checkout; these candidate paths are best effort. A failed
        # import yields supported=null with the error, and the agent records it.
        "version": "atom.__version__",
        "registry": ["atom.model_engine.model_runner:support_model_arch_dict",
                     "atom.models:MODEL_REGISTRY"],
        "quant": [],
    },
}

_PROBE_TEMPLATE = r'''
import importlib, json, sys, traceback
spec = json.loads(sys.argv[1]); arch = spec["arch"]; quant = spec.get("quant_requested")
out = {"engine": spec["engine"], "arch": arch, "quant_requested": quant, "errors": []}
def resolve(path):
    mod, _, attr = path.partition(":")
    m = importlib.import_module(mod)
    call = attr.endswith("()")
    obj = m
    for part in attr.rstrip("()").split("."):
        obj = getattr(obj, part)
    return obj() if call else obj
def names(obj):
    if isinstance(obj, dict): return sorted(map(str, obj.keys()))
    if hasattr(obj, "__members__"): return sorted(obj.__members__.keys())
    return sorted(map(str, obj))
try:
    mod, _, attr = spec["version"].rpartition(".")
    out["version"] = str(getattr(importlib.import_module(mod), attr))
except Exception as e:
    out["errors"].append("version: " + repr(e))
for key in ("registry", "quant"):
    for path in spec[key]:
        try:
            out[key + "_names"] = names(resolve(path)); out[key + "_source"] = path; break
        except Exception as e:
            out["errors"].append(key + " " + path + ": " + "".join(traceback.format_exception_only(type(e), e)).strip())
print("AMO_SUPPORT_JSON " + json.dumps(out))
'''


def probe_script(engine: str) -> str:
    if engine not in ENGINE_PROBES:
        raise ValueError(f"no probe for engine {engine!r}")
    return _PROBE_TEMPLATE


def probe_command(engine: str, arch: str, quant: str | None, python: str = "python3") -> str:
    """Shell command to run on the host inside the engine env: `python` is the engine env's own interpreter
    (its venv python, or the system python3 inside a container already built with the engine), resolved by
    the caller from runs/_envs/<host>/<engine>.json (env create) -- never the host's bare system python."""
    spec = {"engine": engine, "arch": arch, "quant_requested": quant, **ENGINE_PROBES[engine]}
    import shlex
    return f"{shlex.quote(python)} - {shlex.quote(json.dumps(spec))} <<'AMO_PY'\n{probe_script(engine)}\nAMO_PY\n"


QUANT_ALIASES = {
    # checkpoint format -> engine method names that load it
    "fp8": ["fp8", "fp8_per_block", "compressed-tensors", "modelopt"],
    "fp8_block": ["fp8", "fp8_per_block"],
    "mxfp4": ["mxfp4", "gpt_oss_mxfp4", "quark"],
    "nvfp4": ["modelopt_fp4", "nvfp4", "compressed-tensors", "NVFP4"],
    "awq": ["awq", "awq_marlin"],
    "gptq": ["gptq", "gptq_marlin"],
    "compressed-tensors": ["compressed-tensors"],
}


def parse_probe(stdout: str, stderr: str = "", rc: int = 0) -> dict:
    line = next((l for l in stdout.splitlines() if l.startswith("AMO_SUPPORT_JSON ")), None)
    if line is None:
        return {"supported": None, "method": "probe", "refusal": None,
                "error": f"probe printed no result (rc={rc}): {(stderr or stdout)[-2000:]}"}
    d = json.loads(line[len("AMO_SUPPORT_JSON "):])
    rec = {"engine": d["engine"], "engine_version": d.get("version"), "arch": d["arch"], "method": "probe",
           "registry_source": d.get("registry_source"), "errors": d.get("errors", [])}
    names = d.get("registry_names")
    if names is None:
        rec.update(supported=None, refusal=None, error="registry not importable: " + "; ".join(d.get("errors", [])))
    else:
        ok = d["arch"] in names
        rec.update(supported=ok, refusal=None if ok else f"{d['arch']} is not in the {d['engine']} model registry ({len(names)} architectures)")
    q = d.get("quant_requested")
    if q:
        qn = d.get("quant_names")
        if qn is None:
            rec["quant_supported"] = None
        else:
            hits = [m for m in QUANT_ALIASES.get(q, [q]) if m in qn]
            rec["quant_supported"] = bool(hits)
            rec["quant_methods"] = hits
    return rec


# ---- offline pass over local source checkouts ----------------------------------------------

DEFAULT_SOURCES = {
    "vllm": sibling_dir("vllm"),
    "sglang": sibling_dir("sglang") / "sglang",
}


def _git_describe(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "describe", "--tags", "--always"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def vllm_archs_from_source(root: Path) -> set[str]:
    text = (root / "vllm/model_executor/models/registry.py").read_text()
    return set(re.findall(r'^\s*"([A-Za-z0-9_]+)":\s*\(', text, re.M))


def vllm_quant_from_source(root: Path) -> set[str]:
    text = (root / "vllm/model_executor/layers/quantization/__init__.py").read_text()
    m = re.search(r"QuantizationMethods\s*=\s*Literal\[(.*?)\]", text, re.S)
    return set(re.findall(r'"([A-Za-z0-9_-]+)"', m.group(1))) if m else set()


def sglang_archs_from_source(root: Path) -> set[str]:
    out: set[str] = set()
    for f in (root / "python/sglang/srt/models").glob("*.py"):
        for m in re.finditer(r"^EntryClass\s*=\s*(\[.*?\]|[A-Za-z0-9_]+)", f.read_text(errors="ignore"), re.M | re.S):
            out.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", m.group(1)))
    return out


def sglang_quant_from_source(root: Path) -> set[str]:
    text = (root / "python/sglang/srt/layers/quantization/__init__.py").read_text()
    m = re.search(r"BASE_QUANTIZATION_METHODS[^{]*\{(.*?)\n\}", text, re.S)
    return set(re.findall(r'"([A-Za-z0-9_-]+)"\s*:', m.group(1))) if m else set()


def from_source(arch: str, quant_format: str | None, sources: dict | None = None) -> list[dict]:
    sources = {**DEFAULT_SOURCES, **(sources or {})}
    readers = {"vllm": (vllm_archs_from_source, vllm_quant_from_source),
               "sglang": (sglang_archs_from_source, sglang_quant_from_source)}
    out = []
    for engine, (ra, rq) in readers.items():
        root = Path(sources[engine])
        rec = {"engine": engine, "arch": arch, "method": "from_source", "source": str(root),
               "source_version": _git_describe(root) if root.exists() else None,
               "caveat": "source checkout, not the pinned engine version; confirm with a probe in the env"}
        try:
            if not root.exists():
                raise FileNotFoundError(f"no checkout at {root}")
            archs = ra(root)
            ok = arch in archs
            rec.update(supported=ok, refusal=None if ok else f"{arch} not found in the {engine} source registry ({len(archs)} architectures)")
            if quant_format:
                qn = rq(root)
                hits = [m for m in QUANT_ALIASES.get(quant_format, [quant_format]) if m in qn]
                rec.update(quant_supported=bool(hits), quant_methods=hits)
        except FileNotFoundError as e:
            rec.update(supported=None, refusal=None, error=f"source not readable: {e}")
        out.append(rec)
    for engine in ("trtllm", "atom"):
        out.append({"engine": engine, "arch": arch, "method": "from_source", "supported": None,
                    "error": "no local source checkout; run the probe inside the engine env"})
    return out
