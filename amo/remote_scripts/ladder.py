#!/usr/bin/env python3
"""Runs ON the GPU host, inside ONE arm's engine environment, with layer4-m0 and layer2 on PYTHONPATH.

The before/after measurement of DESIGN.md "Before and after": one arm (baseline | engine-default | optimised),
every workload, a closed-loop concurrency ladder, then open-loop points for the planner. It reuses layer4-m0's
own pieces (Server, ServerConfig, workloads.PRESETS/build/fit_to_context, client.run, metrics.compute) instead
of re-implementing them; the only difference from `layer4.cli bench` is that EVERY workload is driven closed-loop
over the ladder (the harness drives chat/rag open-loop only).

Spec (argv[1], JSON):
    {"arm": "optimised", "engine": "sglang", "model_key": "qwen3-32b", "precision": "bf16",
     "server": {<layer4.server.ServerConfig fields>},       # model = local checkpoint path
     "workloads": ["chat", "rag", "batch"], "ladder": [1, 4, 16, 32, 64, 128, 256],
     "min_requests": 200, "per_concurrency": 10, "open_loop_fractions": [0.25, 0.6, 0.9, 1.0, 1.1],
     "open_loop_min_requests": 1000, "open_loop_seconds": 90,
     "out_root": "/root/onboard/runs/B/m/bench/c3/<card>/m0", "port": 8731, "gpu_query": "nvidia"}

Writes <out_root>/<engine>/<model_key>/<precision>/<workload>/<arm>/run.json (+ server.log, load-*/metrics.json,
raw.jsonl) in layer4-m0's layout, with "arm" and "ladder" added. Prints RUNARA_STATE=done|failed.
"""
import asyncio
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from dataclasses import replace

from layer4 import client, metrics, workloads            # noqa: E402  (layer4-m0 on PYTHONPATH)
from layer4.server import SERVED_NAME, Server, ServerConfig

KV_PATTERNS = [r"GPU KV cache size:\s*([\d,]+)\s*tokens", r"max_total_num_tokens\s*=\s*(\d+)",
               r"#?\s*max[_ ]total[_ ]num[_ ]tokens[:=]\s*(\d+)"]


def gpu_used_mib(kind):
    try:
        if kind == "nvidia":
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
            return [int(x) for x in out.split()]
        if kind == "amd":
            out = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"], capture_output=True, text=True, timeout=20).stdout
            return [int(int(v.get("VRAM Total Used Memory (B)", 0)) / 2**20) for v in json.loads(out or "{}").values() if isinstance(v, dict)]
    except Exception:
        return None
    return None


def kv_tokens(log_path):
    try:
        text = open(log_path, errors="replace").read()
    except OSError:
        return None
    for rx in KV_PATTERNS:
        m = re.findall(rx, text)
        if m:
            return int(m[-1].replace(",", ""))
    return None


def summary(m):
    g = lambda k, q: (m.get(k) or {}).get(q)
    return {"output_tok_per_s": m.get("output_tok_per_s"), "request_per_s": m.get("request_per_s"),
            "ttft_p50_ms": g("ttft_ms", "p50"), "ttft_p99_ms": g("ttft_ms", "p99"),
            "tpot_p50_ms": g("tpot_ms", "p50"), "tpot_p90_ms": g("tpot_ms", "p90"),
            "itl_p99_ms": g("itl_ms", "p99"), "e2e_p50_ms": g("e2el_ms", "p50"), "e2e_p99_ms": g("e2el_ms", "p99"),
            "failures": m.get("requests_failed")}


class CmdServer:
    """Start an engine server from an explicit argv (engines layer4-m0's Server does not know, e.g. TRT-LLM's
    `trtllm-serve`), log to a file, wait for GET /health == 200, stop it on exit."""

    def __init__(self, cmd, log_path, port, timeout_s=1800):
        self.cmd, self.log_path, self.port, self.timeout_s = cmd, log_path, port, timeout_s

    def __enter__(self):
        import urllib.request
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < self.timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with {self.proc.returncode} before /health (see {self.log_path})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                    if r.status == 200:
                        return self
            except Exception:
                pass
            time.sleep(3)
        raise RuntimeError(f"no /health after {self.timeout_s} s")

    def __exit__(self, *exc):
        import signal
        try:
            os.killpg(self.proc.pid, signal.SIGINT)
            self.proc.wait(timeout=60)
        except Exception:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except Exception:
                pass
        self.log.close()
        return False


SHAPE_RE = re.compile(r"^isl(\d+)-osl(\d+)$")


def shape_spec(name):
    """`isl<N>-osl<M>`: fixed N-token prompts (no reuse) and exactly M output tokens (the client sends ignore_eos)."""
    m = SHAPE_RE.match(name)
    if not m:
        return None
    return workloads.WorkloadSpec(name=name, traffic="closed", input_tokens=int(m.group(1)),
                                  output_tokens=int(m.group(2)), length_jitter=0.0,
                                  notes=["fixed input/output shape from amo bench (RUN-100 style ISL/OSL)"])


def versions(engine):
    mod = {"vllm": "vllm", "sglang": "sglang", "atom": "atom", "trtllm": "tensorrt_llm"}.get(engine, engine)
    v = {}
    for name in (mod, "torch", "transformers"):
        try:
            v[name] = __import__(name).__version__
        except Exception:
            v[name] = None
    return v


def main():
    spec = json.load(open(sys.argv[1]))
    from transformers import AutoTokenizer
    server_cmd = spec.get("server_cmd")          # explicit argv (TRT-LLM); else layer4-m0's Server builds it
    srv = dict(spec["server"])
    if server_cmd:
        srv["engine"] = "vllm"                     # ServerConfig only validates the name; the command is server_cmd
    cfg = ServerConfig(**srv)
    cfg.label = spec["arm"]
    port = int(spec.get("port", 8731))
    tok = AutoTokenizer.from_pretrained(spec.get("tokenizer") or cfg.model, trust_remote_code=True)
    corpus_path = spec.get("corpus") or str(pathlib.Path(__import__("layer2").__file__).resolve().parent.parent
                                            / "corpora/wikitext-2-raw.train.slice.txt")
    corpus = workloads.load_corpus_ids(tok, corpus_path)
    root = pathlib.Path(spec["out_root"]) / spec["engine"] / spec["model_key"] / spec["precision"]
    all_ok = True
    for wname in spec["workloads"]:
        base = shape_spec(wname) or workloads.PRESETS[wname]
        wspec = replace(base, traffic="closed", seed=0)
        out = root / wname / spec["arm"]
        out.mkdir(parents=True, exist_ok=True)
        per_req = base.input_tokens + base.history_tokens + base.output_tokens
        record = {"engine": spec["engine"], "model": spec["model_key"], "precision": spec["precision"], "arm": spec["arm"],
                  "workload": base.to_dict(), "driven": "closed-loop ladder (onboard ladder.py over layer4-m0 pieces)",
                  "config": {**cfg.to_dict(), "engine": spec["engine"]} if server_cmd else cfg.to_dict(),
                  "command": server_cmd or cfg.command(port), "versions": versions(spec["engine"]),
                  "gpus": spec.get("gpus"), "host": spec.get("host"), "session_id": spec.get("session_id"),
                  "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ladder": [], "loads": []}

        def go(reqs, concurrency=None):
            reqs, _ = workloads.fit_to_context(reqs, cfg.max_model_len)
            return asyncio.run(client.run(f"http://127.0.0.1:{port}/v1/completions", SERVED_NAME, reqs,
                                          concurrency=concurrency))
        try:
            server = CmdServer(server_cmd, out / "server.log", port) if server_cmd else Server(cfg, out / "server.log", port=port)
            with server:
                go(workloads.build(replace(wspec, seed=999), corpus, 16), concurrency=8)       # warm-up
                kv = kv_tokens(out / "server.log")
                record["kv_capacity_tokens"] = kv
                record["gpu_used_mib_after_warmup"] = gpu_used_mib(spec.get("gpu_query"))
                best_rps = 0.0
                for i, c in enumerate(spec["ladder"]):
                    over_kv = kv is not None and c * per_req > kv
                    kv_note = f"KV capacity {kv} tokens < {c} x ~{per_req} tokens per request"
                    if over_kv and not spec.get("measure_over_kv"):
                        record["ladder"].append({"concurrency": c, "status": "unsupported", "reason": kv_note})
                        continue
                    n = max(int(spec.get("min_requests", 200)), int(spec.get("per_concurrency", 10)) * c)
                    reqs = workloads.build(replace(wspec, seed=1000 * (i + 1)), corpus, n)
                    obs, wall = go(reqs, concurrency=c)
                    m = metrics.compute([o.to_dict() for o in obs], warmup_s=0.1 * wall, cooldown_s=0.1 * wall)
                    m.update({"load_kind": "conc", "load": c, "requests": n, "wall_s": wall,
                              "requests_sha256": workloads.requests_hash(reqs)})
                    d = out / f"load-conc-{c}"
                    d.mkdir(exist_ok=True)
                    (d / "metrics.json").write_text(json.dumps(m, indent=1))
                    entry = {"concurrency": c, "status": "measured" if m.get("requests_ok") else "failed",
                             "requests": n, **summary(m), "gpu_used_mib": gpu_used_mib(spec.get("gpu_query"))}
                    if over_kv:
                        # the engine queued what did not fit: this level measures the server at its KV limit
                        entry["kv_limited"] = kv_note + "; the engine queues the rest, so fewer run at once"
                        m["kv_limited"] = entry["kv_limited"]
                    record["ladder"].append(entry)
                    record["loads"].append(m)
                    best_rps = max(best_rps, m.get("request_per_s") or 0.0)
                # open-loop points for the planner, at fractions of the best closed-loop request rate
                if best_rps and spec.get("open_loop_fractions"):
                    record["saturation_rps_from_ladder"] = best_rps
                    ospec = replace(base, seed=0)
                    for j, f in enumerate(spec["open_loop_fractions"]):
                        rate = round(best_rps * f, 3)
                        floor = int(spec.get("open_loop_min_requests", 1000)) if f >= 0.9 else 300
                        n = int(max(floor, rate * float(spec.get("open_loop_seconds", 90))))
                        reqs = workloads.build(replace(ospec, traffic="open", seed=50000 + 1000 * j), corpus, n, rate=rate)
                        obs, wall = go(reqs)
                        m = metrics.compute([o.to_dict() for o in obs], warmup_s=0.1 * wall, cooldown_s=0.1 * wall)
                        m.update({"load_kind": "rate", "load": rate, "fraction_of_saturation": f, "requests": n, "wall_s": wall})
                        d = out / f"load-rate-{rate}"
                        d.mkdir(exist_ok=True)
                        (d / "metrics.json").write_text(json.dumps(m, indent=1))
                        record["loads"].append(m)
        except Exception as e:  # noqa: BLE001
            record["error"] = f"{type(e).__name__}: {e}"[:800]
            all_ok = False
        record["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (out / "run.json").write_text(json.dumps(record, indent=1))
        print(f"AMO_ARM {json.dumps({'workload': wname, 'arm': spec['arm'], 'error': record.get('error'), 'levels': len(record['ladder'])})}")
    print("RUNARA_STATE=" + ("done" if all_ok else "failed"))


if __name__ == "__main__":
    main()
