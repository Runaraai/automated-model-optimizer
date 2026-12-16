"""Candidate -> engine serve command. The flag tables are the contract with the app.

THE CANDIDATE JSON (PART B's `candidates` writes these; `launch`, `tune`, `bench`, `quality` read them):

    {"id": "c3",                                  # unique within the model's candidates.json
     "engine": "vllm" | "sglang" | "trtllm" | "atom",
     "version": "0.34.0", "vendor": "nvidia",     # must match a pin in config/versions.yaml
     "image": "vllm/vllm-openai:v0.34.0",         # optional; default = the pin's verified image
     "card": "nvidia-h100-80gb-hbm3",
     "model": {"repo": "Qwen/Qwen3-30B-A3B", "revision": "<40-hex sha>", "path": "/root/hf/Qwen/Qwen3-30B-A3B"},
     "precision": "bf16",
     "parallelism": {"tp": 4, "pp": 1, "dp": 1, "ep": false, "dp_attention": false,
                     "eplb": {"enabled": false, "num_redundant_experts": 0}},
     "engine_kwargs": {"max_model_len": 8192, "max_num_seqs": 64, "kv_cache_dtype": "fp8", ...},
     "env": {"VLLM_USE_DEEP_GEMM": "1"}}          # optional engine env vars (non-secret)

engine_kwargs keys must be in that engine's flag table below; anything else is an ERROR (a silently dropped
setting changes what is measured). Tables:

- `VLLM`, `SGLANG`: ported 1:1 from app-runara-ai/convex/lib/optimizerServing.ts (same keys, flags and value
  kinds). `APP_KEYS[engine]` is that set: only these keys can appear in an option the app can turn into a
  command. The app's builder accepts only vllm 0.29.0 and sglang 0.5.20 today (see `APP_VERIFIED_VERSIONS`).
- `*_EXTRA`: flags verified from the engine source at the pinned version (vLLM local checkout 0.33.0rc0+331 /
  0.34.0 arg_utils.py; SGLang v0.5.23 server_args dataclass fields; TRT-LLM v1.3.0rc16 commands/serve.py;
  ATOM df86c4829 model_engine/arg_utils.py). Usable for measurement; an emitted option that uses one is an
  app gap to report, not something to drop.
- parallelism is translated separately (`_parallel_args`).
"""
from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Flag:
    name: str
    kind: str                      # string | number | integer | boolean | number-list | json
    negative: str | None = None    # flag emitted for False (None: False emits nothing)
    allow_zero: bool = False


# ---- ported from app-runara-ai/convex/lib/optimizerServing.ts (keep in sync) ----
VLLM = {
    "revision": Flag("--revision", "string"),
    "attention_backend": Flag("--attention-backend", "string"),
    "moe_backend": Flag("--moe-backend", "string"),
    "linear_backend": Flag("--linear-backend", "string"),
    "kv_cache_dtype": Flag("--kv-cache-dtype", "string"),
    "quantization": Flag("--quantization", "string"),
    "dtype": Flag("--dtype", "string"),
    "block_size": Flag("--block-size", "number"),
    "max_model_len": Flag("--max-model-len", "number"),
    "max_num_seqs": Flag("--max-num-seqs", "number"),
    "max_num_batched_tokens": Flag("--max-num-batched-tokens", "number"),
    "gpu_memory_utilization": Flag("--gpu-memory-utilization", "number"),
    "kv_cache_memory_bytes": Flag("--kv-cache-memory-bytes", "number"),
    "compilation_config": Flag("--compilation-config", "json"),
    "seed": Flag("--seed", "number", allow_zero=True),
    "enforce_eager": Flag("--enforce-eager", "boolean", negative="--no-enforce-eager"),
    "enable_prefix_caching": Flag("--enable-prefix-caching", "boolean", negative="--no-enable-prefix-caching"),
    "trust_remote_code": Flag("--trust-remote-code", "boolean", negative="--no-trust-remote-code"),
}
SGLANG = {
    "revision": Flag("--revision", "string"),
    "attention_backend": Flag("--attention-backend", "string"),
    "moe_runner_backend": Flag("--moe-runner-backend", "string"),
    "kv_cache_dtype": Flag("--kv-cache-dtype", "string"),
    "quantization": Flag("--quantization", "string"),
    "dtype": Flag("--dtype", "string"),
    "page_size": Flag("--page-size", "number"),
    "mem_fraction_static": Flag("--mem-fraction-static", "number"),
    "max_total_tokens": Flag("--max-total-tokens", "number"),
    "max_running_requests": Flag("--max-running-requests", "number"),
    "context_length": Flag("--context-length", "number"),
    "cuda_graph_bs_decode": Flag("--cuda-graph-bs-decode", "number-list"),
    "cuda_graph_max_bs_decode": Flag("--cuda-graph-max-bs-decode", "number"),
    "cuda_graph_backend_decode": Flag("--cuda-graph-backend-decode", "string"),
    "stream_interval": Flag("--stream-interval", "number"),
    "random_seed": Flag("--random-seed", "number", allow_zero=True),
    # store-true flags (default false in SGLang 0.5.20)
    "disable_cuda_graph": Flag("--disable-cuda-graph", "boolean"),
    "disable_radix_cache": Flag("--disable-radix-cache", "boolean"),
    "trust_remote_code": Flag("--trust-remote-code", "boolean"),
}
APP_KEYS = {"vllm": frozenset(VLLM), "sglang": frozenset(SGLANG), "trtllm": frozenset(), "atom": frozenset()}
APP_VERIFIED_VERSIONS = {"vllm": {"0.29.0"}, "sglang": {"0.5.20"}}

# ---- verified from engine source at the pinned versions; measurement-only until the app maps them ----
VLLM_EXTRA = {
    # a repo whose tokenizer_config needs remote code can ship a plain tokenizer (Qwen4: tokenizer-compat/)
    "tokenizer": Flag("--tokenizer", "string"),
    "language_model_only": Flag("--language-model-only", "boolean"),   # multimodal checkpoint served as text-only
    "enable_eplb": Flag("--enable-eplb", "boolean"),
    "eplb_config": Flag("--eplb-config", "json"),
    "enable_chunked_prefill": Flag("--enable-chunked-prefill", "boolean", negative="--no-enable-chunked-prefill"),
    # speculative decoding (amo spec): one JSON, e.g. {"method": "eagle3"|"mtp"|"ngram", "num_speculative_tokens": k,
    # "model": <draft path>}. From vLLM's docs; `spec measure` starts the server, which is the check at the pin.
    "speculative_config": Flag("--speculative-config", "json"),
}
SGLANG_EXTRA = {
    "tokenizer_path": Flag("--tokenizer-path", "string"),
    "disable_multimodal": Flag("--disable-multimodal", "boolean"),
    "chunked_prefill_size": Flag("--chunked-prefill-size", "integer"),
    "enable_eplb": Flag("--enable-eplb", "boolean"),
    "ep_num_redundant_experts": Flag("--ep-num-redundant-experts", "integer", allow_zero=True),
    "expert_distribution_recorder_mode": Flag("--expert-distribution-recorder-mode", "string"),
    # speculative decoding (amo spec), from SGLang's server args docs; checked by starting the server at the pin
    "speculative_algorithm": Flag("--speculative-algorithm", "string"),          # EAGLE (MTP heads) | EAGLE3 | NGRAM
    "speculative_draft_model_path": Flag("--speculative-draft-model-path", "string"),
    "speculative_draft_model_revision": Flag("--speculative-draft-model-revision", "string"),
    "speculative_num_steps": Flag("--speculative-num-steps", "integer"),
    "speculative_eagle_topk": Flag("--speculative-eagle-topk", "integer"),
    "speculative_num_draft_tokens": Flag("--speculative-num-draft-tokens", "integer"),
}
TRTLLM = {
    "max_batch_size": Flag("--max_batch_size", "integer"),
    "max_num_tokens": Flag("--max_num_tokens", "integer"),
    "max_seq_len": Flag("--max_seq_len", "integer"),
    "kv_cache_free_gpu_memory_fraction": Flag("--kv_cache_free_gpu_memory_fraction", "number"),
    "kv_cache_dtype": Flag("--kv_cache_dtype", "string"),          # auto | fp8 | nvfp4
    "trust_remote_code": Flag("--trust_remote_code", "boolean"),
    "enable_chunked_prefill": Flag("--enable_chunked_prefill", "boolean"),
    "revision": Flag("--revision", "string"),
    "extra_llm_api_options": Flag("--extra_llm_api_options", "string"),   # path to a YAML file on the host
}
ATOM = {
    "max_model_len": Flag("--max-model-len", "integer"),
    "gpu_memory_utilization": Flag("--gpu-memory-utilization", "number"),
    "max_num_seqs": Flag("--max-num-seqs", "integer"),
    "max_num_batched_tokens": Flag("--max-num-batched-tokens", "integer"),
    "kv_cache_dtype": Flag("--kv_cache_dtype", "string"),
    "block_size": Flag("--block-size", "integer"),
    "enable_prefix_caching": Flag("--enable_prefix_caching", "boolean", negative="--no-enable_prefix_caching"),
    "enforce_eager": Flag("--enforce-eager", "boolean"),
    "cudagraph_capture_sizes": Flag("--cudagraph-capture-sizes", "string"),   # e.g. "[1,2,4,8]"
    "moe_backend": Flag("--moe-backend", "string"),
    "trust_remote_code": Flag("--trust-remote-code", "boolean"),
}
TABLES = {
    "vllm": {**VLLM, **VLLM_EXTRA},
    "sglang": {**SGLANG, **SGLANG_EXTRA},
    "trtllm": TRTLLM,
    "atom": ATOM,
}
# ATOM reads these at import time; Layer 1's ATOM adapters were measured under them (layer4-m0/layer4/server.py)
ATOM_ENV = {"ATOM_FORCE_ATTN_TRITON": "1", "ATOM_USE_UNIFIED_ATTN": "1"}

SERVED_NAME = "m"   # the name clients use; same as the M0 harness and runara-bench probes


class CandidateError(ValueError):
    pass


def _check_value(key: str, flag: Flag, value: Any) -> None:
    k = flag.kind
    ok = ((k == "string" and isinstance(value, str) and value != "")
          or (k == "boolean" and isinstance(value, bool))
          or (k == "number" and isinstance(value, (int, float)) and not isinstance(value, bool))
          or (k == "integer" and isinstance(value, int) and not isinstance(value, bool))
          or (k == "number-list" and isinstance(value, list) and value and all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in value))
          or (k == "json" and isinstance(value, dict)))
    if not ok:
        raise CandidateError(f"engine_kwargs.{key}={value!r} does not match flag kind {k}")
    if k in ("number", "integer") and (value < 0 or (value == 0 and not flag.allow_zero)):
        raise CandidateError(f"engine_kwargs.{key}={value!r} must be {'>= 0' if flag.allow_zero else '> 0'}")


def kwarg_args(engine: str, kwargs: dict[str, Any]) -> list[str]:
    table = TABLES.get(engine)
    if table is None:
        raise CandidateError(f"unknown engine {engine!r}")
    unknown = sorted(set(kwargs) - set(table))
    if unknown:
        raise CandidateError(f"{engine} has no verified flag for engine_kwargs {unknown}; add it to engines.py "
                             f"after checking the engine source, never drop it silently")
    words: list[str] = []
    for key in sorted(kwargs):
        flag, value = table[key], kwargs[key]
        _check_value(key, flag, value)
        if flag.kind == "boolean":
            if value:
                words.append(flag.name)
            elif flag.negative:
                words.append(flag.negative)
        elif flag.kind == "number-list":
            words += [flag.name, *map(str, value)]
        elif flag.kind == "json":
            words += [flag.name, json.dumps(value, separators=(",", ":"), sort_keys=True)]
        else:
            words += [flag.name, str(value)]
    return words


def _parallel_args(engine: str, par: dict[str, Any]) -> list[str]:
    tp, pp, dp = int(par.get("tp", 1)), int(par.get("pp", 1)), int(par.get("dp", 1))
    ep = par.get("ep", False)
    dpa = bool(par.get("dp_attention", False))
    eplb = par.get("eplb") or {}
    if min(tp, pp, dp) < 1:
        raise CandidateError(f"parallel sizes must be >= 1: {par}")
    w: list[str] = []
    if engine == "vllm":
        w += ["--tensor-parallel-size", str(tp)]
        if pp > 1:
            w += ["--pipeline-parallel-size", str(pp)]
        if dp > 1:
            w += ["--data-parallel-size", str(dp)]
        if ep:
            w.append("--enable-expert-parallel")
        if eplb.get("enabled"):
            cfg = {"num_redundant_experts": int(eplb.get("num_redundant_experts", 0))}
            for k in ("window_size", "step_interval", "log_balancedness"):
                if k in eplb:
                    cfg[k] = eplb[k]
            w += ["--enable-eplb", "--eplb-config", json.dumps(cfg, separators=(",", ":"), sort_keys=True)]
        if dpa:
            raise CandidateError("vllm: dp_attention is expressed as dp>1 with expert parallel, not a separate flag")
    elif engine == "sglang":
        w += ["--tp-size", str(tp)]
        if pp > 1:
            w += ["--pp-size", str(pp)]
        if dp > 1:
            w += ["--dp-size", str(dp)]
        if ep:
            w += ["--ep-size", str(ep if isinstance(ep, int) and not isinstance(ep, bool) else tp)]
        if dpa:
            w.append("--enable-dp-attention")
        if eplb.get("enabled"):
            w += ["--enable-eplb", "--ep-num-redundant-experts", str(int(eplb.get("num_redundant_experts", 0)))]
    elif engine == "trtllm":
        w += ["--tp_size", str(tp)]
        if pp > 1:
            w += ["--pp_size", str(pp)]
        if ep:
            w += ["--ep_size", str(ep if isinstance(ep, int) and not isinstance(ep, bool) else tp)]
        if dpa:
            w.append("--enable_attention_dp")
        if dp > 1 or eplb.get("enabled"):
            raise CandidateError("trtllm: dp>1 / EPLB go through extra_llm_api_options YAML; not mapped yet")
    elif engine == "atom":
        w += ["--tensor-parallel-size", str(tp)]
        if pp > 1:
            w += ["--pipeline-parallel-size", str(pp)]
        if dp > 1:
            w += ["--data-parallel-size", str(dp)]
        if ep:
            w.append("--enable-expert-parallel")
        if dpa:
            w.append("--enable-dp-attention")
        if eplb.get("enabled"):
            w.append("--enable-eplb")
    return w


def gpu_count(candidate: dict[str, Any]) -> int:
    par = candidate.get("parallelism") or {}
    return int(par.get("tp", 1)) * int(par.get("pp", 1)) * int(par.get("dp", 1))


def validate(candidate: dict[str, Any]) -> None:
    for k in ("id", "engine", "version", "vendor", "model", "parallelism", "engine_kwargs"):
        if k not in candidate:
            raise CandidateError(f"candidate missing {k!r}")
    m = candidate["model"]
    if not m.get("path") and not m.get("repo"):
        raise CandidateError("candidate.model needs path (on the host) or repo")
    rev = m.get("revision")
    if rev is not None and not re.fullmatch(r"[0-9a-f]{40,64}", str(rev)):
        raise CandidateError(f"model.revision must be a pinned commit sha, got {rev!r}")
    kw = candidate["engine_kwargs"]
    if "revision" in kw and rev and kw["revision"] != rev:
        raise CandidateError("engine_kwargs.revision disagrees with model.revision")


def serve_argv(candidate: dict[str, Any], port: int = 8000, host: str = "127.0.0.1") -> list[str]:
    """The engine's server command as argv words (no shell)."""
    validate(candidate)
    engine = candidate["engine"]
    model = candidate["model"].get("path") or candidate["model"]["repo"]
    kwargs = dict(candidate["engine_kwargs"])
    rev = candidate["model"].get("revision")
    if rev and "revision" not in kwargs and "revision" in TABLES[engine]:
        kwargs["revision"] = rev
    if engine == "vllm":
        head = ["vllm", "serve", model, "--served-model-name", SERVED_NAME]
        tail = ["--host", host, "--port", str(port)]
    elif engine == "sglang":
        head = ["python3", "-m", "sglang.launch_server", "--model-path", model, "--served-model-name", SERVED_NAME]
        tail = ["--host", host, "--port", str(port)]
    elif engine == "trtllm":
        head = ["trtllm-serve", "serve", model, "--backend", "pytorch", "--served_model_name", SERVED_NAME]
        tail = ["--host", host, "--port", str(port)]
    elif engine == "atom":
        head = ["python3", "-m", "atom.entrypoints.openai_server", "--model", model, "--served-model-name", SERVED_NAME]
        tail = ["--host", host, "--server-port", str(port)]
    else:
        raise CandidateError(f"unknown engine {engine!r}")
    return head + _parallel_args(engine, candidate["parallelism"]) + kwarg_args(engine, kwargs) + tail


def serve_command(candidate: dict[str, Any], port: int = 8000) -> str:
    return " ".join(shlex.quote(w) for w in serve_argv(candidate, port))


def engine_env(candidate: dict[str, Any]) -> dict[str, str]:
    env = dict(ATOM_ENV) if candidate["engine"] == "atom" else {}
    env.update({str(k): str(v) for k, v in (candidate.get("env") or {}).items()})
    return env


def app_gaps(candidate: dict[str, Any]) -> list[str]:
    """Why the app could not yet build this candidate's command (empty = it could)."""
    engine, gaps = candidate["engine"], []
    if engine not in APP_VERIFIED_VERSIONS:
        gaps.append(f"the app has no command builder for {engine}")
    elif str(candidate["version"]) not in APP_VERIFIED_VERSIONS[engine]:
        gaps.append(f"the app's {engine} flag table is verified for {sorted(APP_VERIFIED_VERSIONS[engine])}, not {candidate['version']}")
    extra = sorted(set(candidate.get("engine_kwargs") or {}) - APP_KEYS.get(engine, frozenset()))
    if extra and engine in APP_VERIFIED_VERSIONS:
        gaps.append(f"engine_kwargs not mapped by the app: {extra}")
    par = candidate.get("parallelism") or {}
    if any([int(par.get("pp", 1)) > 1, int(par.get("dp", 1)) > 1, par.get("ep"), par.get("dp_attention"),
            (par.get("eplb") or {}).get("enabled")]):
        gaps.append("the app's command builder emits tensor parallelism only (no pp/dp/ep/eplb)")
    return gaps
