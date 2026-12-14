"""Read-only Hugging Face Hub queries: pinned revision, files and sizes, gating, licence, config.json.

The token (amo.secrets.hf_token: env HF_TOKEN, then ~/.config/amo/hf_token) is sent only as an
Authorization header. It never appears in a URL, an error message or a returned dict. A gated repo that answers
401/403 is reported as `blocked: token lacks gated access` (fine-grained tokens often lack gated-repo access),
not as a generic failure.
"""
from __future__ import annotations

import fnmatch
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from . import secrets

HF = "https://huggingface.co"
UA = "automated-model_optimizer/0.1 (hf resolve)"

# files every serving engine needs from a checkpoint
BASE_PATTERNS = ["*.safetensors", "*.safetensors.index.json", "config.json", "generation_config.json",
                 "tokenizer*", "special_tokens_map.json", "*.tiktoken", "*.model", "vocab*", "merges.txt",
                 "chat_template*", "preprocessor_config.json", "*.jinja"]
REMOTE_CODE_PATTERNS = ["*.py"]

Getter = Callable[[str, dict], tuple[int, bytes]]


def _get(url: str, headers: dict) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, **headers})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


get: Getter = _get


class HFError(RuntimeError):
    pass


class HFBlocked(HFError):
    """The repo exists but our token cannot read it (gated, or private)."""


def _auth() -> dict:
    tok, _ = secrets.hf_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _fetch(url: str) -> tuple[int, bytes]:
    return get(url, _auth())


BLOCKED = "blocked: token lacks gated access"


def model_info(repo: str, revision: str | None = None) -> dict[str, Any]:
    path = f"/api/models/{repo}" + (f"/revision/{urllib.parse.quote(revision, safe='')}" if revision else "")
    st, body = _fetch(f"{HF}{path}?blobs=true")
    if st == 401 or st == 403:
        _, src = secrets.hf_token()
        raise HFBlocked(f"{repo}: {BLOCKED} (HTTP {st}; token source: {src})")
    if st == 404:
        raise HFError(f"{repo}: not found on the Hub")
    if st != 200:
        raise HFError(f"{repo}: HTTP {st}")
    return json.loads(body)


def config_json(repo: str, sha: str) -> dict[str, Any] | None:
    st, body = _fetch(f"{HF}/{repo}/resolve/{sha}/config.json")
    if st in (401, 403):
        _, src = secrets.hf_token()
        raise HFBlocked(f"{repo}: {BLOCKED} (config.json HTTP {st}; token source: {src})")
    if st != 200:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


def matches(name: str, patterns: list[str]) -> bool:
    base = name.rsplit("/", 1)[-1]
    # top-level files only for weights: sub-folders often hold other formats (gguf/, original/, onnx/)
    if "/" in name and not name.endswith(".py"):
        return False
    return any(fnmatch.fnmatch(base, p) for p in patterns)


def detect_precision(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not cfg:
        return {"dtype": None, "quantization": None}
    q = cfg.get("quantization_config") or {}
    tcfg = cfg.get("text_config") or {}
    dtype = cfg.get("torch_dtype") or cfg.get("dtype") or tcfg.get("torch_dtype") or tcfg.get("dtype")
    method = q.get("quant_method")
    fmt = None
    if method == "fp8" or q.get("fmt") == "e4m3":
        fmt = "fp8"
    elif method in ("modelopt",):
        algo = str(q.get("quant_algo") or (q.get("quantization") or {}).get("quant_algo") or "").lower()
        if algo == "mixed_precision" and isinstance(q.get("quantized_layers"), dict):
            algos = {str((v or {}).get("quant_algo") or "").lower() for v in q["quantized_layers"].values()}
            algo = "nvfp4" if any("fp4" in a for a in algos) else ("fp8" if "fp8" in algos else algo)
        fmt = "nvfp4" if "fp4" in algo else ("fp8" if "fp8" in algo else algo or "modelopt")
    elif method == "mxfp4":
        fmt = "mxfp4"
    elif method:
        fmt = method
    return {"dtype": dtype, "quantization": fmt, "quant_method": method}


def resolve(repo: str, revision: str | None = None) -> dict[str, Any]:
    info = model_info(repo, revision)
    sha = info.get("sha")
    if not sha:
        raise HFError(f"{repo}: the Hub returned no revision sha")
    siblings = info.get("siblings") or []
    files = [{"name": s["rfilename"], "size": s.get("size")} for s in siblings]
    cfg = config_json(repo, sha)
    auto_map = (cfg or {}).get("auto_map") or {}
    trust_remote_code = bool(auto_map)
    patterns = BASE_PATTERNS + (REMOTE_CODE_PATTERNS if trust_remote_code else [])
    selected = [f for f in files if matches(f["name"], patterns)]
    weights = [f for f in selected if f["name"].endswith(".safetensors")]
    unknown_sizes = [f["name"] for f in selected if f["size"] is None]
    card = info.get("cardData") or {}
    return {
        "repo": repo,
        "revision": sha,
        "requested_revision": revision or "main",
        "last_modified": info.get("lastModified"),
        "gated": info.get("gated") or False,
        "private": info.get("private") or False,
        "license": card.get("license") or next((t.split(":", 1)[1] for t in info.get("tags", []) if t.startswith("license:")), None),
        "library_name": info.get("library_name"),
        "pipeline_tag": info.get("pipeline_tag"),
        "architectures": (cfg or {}).get("architectures"),
        "model_type": (cfg or {}).get("model_type"),
        "trust_remote_code": trust_remote_code,
        "auto_map": auto_map or None,
        "precision": detect_precision(cfg),
        "allow_patterns": patterns,
        "files_total": len(files),
        "files_selected": len(selected),
        "weights_files": len(weights),
        "weights_bytes": sum(f["size"] or 0 for f in weights),
        "safetensors_total_bytes": sum(f["size"] or 0 for f in weights),
        "config": cfg,
        "download_bytes": sum(f["size"] or 0 for f in selected),
        "unknown_sizes": unknown_sizes,
        "selected": selected,
        "files": selected,
        "has_safetensors": bool(weights),
    }


def safetensors_headers(repo: str, sha: str, files: list[str], workers: int = 16) -> dict[str, dict]:
    """Every tensor's {dtype, shape} at a pinned revision, read from the safetensors headers with two HTTP
    range requests per shard (8-byte length, then the JSON header). No weights are downloaded."""
    import concurrent.futures as cf
    import struct

    def rng(name: str, a: int, b: int) -> bytes:
        st, body = get(f"{HF}/{repo}/resolve/{sha}/{urllib.parse.quote(name)}", {**_auth(), "Range": f"bytes={a}-{b}"})
        if st in (401, 403):
            raise HFBlocked(f"{repo}: {BLOCKED} ({name} HTTP {st})")
        if st not in (200, 206) or len(body) < b - a + 1:
            raise HFError(f"{repo}: {name} header read failed (HTTP {st}, {len(body)} bytes)")
        return body[: b - a + 1]

    def one(name: str) -> dict:
        n = struct.unpack("<Q", rng(name, 0, 7))[0]
        if n > 512 * 1024 * 1024:
            raise HFError(f"{repo}: {name} declares a {n}-byte header")
        h = json.loads(rng(name, 8, 8 + n - 1))
        h.pop("__metadata__", None)
        return {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in h.items()}

    out: dict[str, dict] = {}
    with cf.ThreadPoolExecutor(max(1, min(workers, len(files)))) as ex:
        for part in ex.map(one, files):
            out.update(part)
    return out
