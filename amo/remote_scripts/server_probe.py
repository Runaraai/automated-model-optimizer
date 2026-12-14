#!/usr/bin/env python3
"""Runs ON the GPU host (stdlib only). Start one engine server, time its start-up phases, check it answers,
optionally load it, stop it, and report. Driven by a JSON spec file given as argv[1]:

    {"cmd": ["docker", "run", ...] | ["vllm", "serve", ...],     # the server command, argv words
     "stop_cmd": ["docker", "stop", "-t", "30", "onboard-x"] | null, # null: SIGINT the process group
     "engine": "vllm", "port": 8000, "health_timeout_s": 1800, "out_dir": "/root/onboard/runs/.../launch/c3",
     "smoke_prompts": 3,
     "probes": [{"concurrency": 32, "duration_s": 60, "input_tokens": 512, "output_tokens": 256}],
     "greedy": {"prompts": [...], "max_tokens": 64, "repeats": 2},   # quality mode: deterministic completions, repeated
     "while_up": [["lm_eval", "--model", "local-completions", ...]],  # commands run while the server is up (e.g. lm-eval)
     "gpu_query": "nvidia" | "amd" | null}

Prints `AMO_RESULT <json>` and finally `RUNARA_STATE=done` (or `failed`). Start-up phase times are seconds
since Popen, taken from the server's own log lines (same idea as runara-bench B1: the exact wording changes between
versions, so match broadly and keep the raw stamped lines). Full server log: <out_dir>/server.log.
"""
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import http.client

PHASES = {
    "vllm": [("weights_loaded", r"(Loading weights took|Model loading took)"),
             ("compile_done", r"torch\.compile takes|Compil(ation|ing).*(finished|took|done)"),
             ("graphs_captured", r"Graph capturing finished|CUDA graphs? captur.*(finished|took)"),
             ("kv_cache", r"(Available KV cache memory|GPU KV cache size|# GPU blocks)"),
             ("api_up", r"(Application startup complete|Uvicorn running)")],
    "sglang": [("weights_loaded", r"Load weight end"),
               ("kv_cache", r"(KV Cache is allocated|Memory pool end|max_total_num_tokens)"),
               ("graphs_captured", r"Capture (cuda|CUDA) graph end"),
               ("api_up", r"(The server is fired up|Uvicorn running|Application startup complete)")],
    "trtllm": [("weights_loaded", r"(Loading weights|load.*weights).*(done|took|finished)"),
               ("kv_cache", r"(KV cache|kv_cache).*(memory|tokens|blocks)"),
               ("graphs_captured", r"(CUDA graph|cuda graph).*(captur|warmup)"),
               ("api_up", r"(Application startup complete|Uvicorn running)")],
    "atom": [("weights_loaded", r"(load|Load).*(weight|model).*(took|done|finish)"),
             ("graphs_captured", r"(cudagraph|CUDA graph|cuda graph).*(captur|finish)"),
             ("api_up", r"(Application startup complete|Uvicorn running)")],
}
KEY = re.compile(r"(weight|Model loading|compil|[Gg]raph|KV|kv cache|startup complete|fired up|Uvicorn|"
                 r"Error|error|Traceback|OOM|out of memory)", re.I)


def http_ok(port, path, timeout=2.0):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def complete(port, prompt, max_tokens, temperature=0.0, timeout=300):
    body = json.dumps({"model": "m", "prompt": prompt, "max_tokens": max_tokens, "temperature": temperature}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.loads(r.read())
    return time.time() - t, j["choices"][0].get("text", ""), j.get("usage")


def stream_one(port, prompt, max_tokens, timeout=600):
    """One streaming request: (ttft_s, e2e_s, n_tokens, n_chunks) or raises.

    Tokens come from the engine's usage report (stream_options.include_usage), not from counting chunks: with
    speculative decoding one chunk carries every token accepted in a step, so chunks undercount (an EAGLE-3 run
    that was 3x faster per request read as 8% slower). Without a usage report, ignore_eos makes the request
    produce exactly max_tokens."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = json.dumps({"model": "m", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
                       "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}})
    t0 = time.time()
    conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}")
    ttft, n, usage_tokens = None, 0, None
    for raw in resp:
        line = raw.decode(errors="ignore").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            j = json.loads(data)
        except ValueError:
            j = {}
        if (j.get("usage") or {}).get("completion_tokens") is not None:
            usage_tokens = int(j["usage"]["completion_tokens"])
        if not any((c.get("text") or (c.get("delta") or {}).get("content")) for c in j.get("choices") or []):
            continue                     # the usage-only chunk carries no text: not a token chunk
        if ttft is None:
            ttft = time.time() - t0
        n += 1
    conn.close()
    e2e = time.time() - t0
    return ttft if ttft is not None else e2e, e2e, (usage_tokens if usage_tokens is not None else max_tokens), n


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1)))))
    return round(xs[k] * 1000, 1)


def closed_loop(port, concurrency, duration_s, input_tokens, output_tokens, seed=0):
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "omega", "tensor", "kernel", "router", "expert", "cache"]
    prompts = [" ".join(rng.choice(words) for _ in range(input_tokens)) for _ in range(64)]
    stop_at = time.time() + duration_s
    lock = threading.Lock()
    ttfts, e2es, toks, chunks, fails = [], [], [0], [0], [0]

    def worker(i):
        j = i
        while time.time() < stop_at:
            try:
                ttft, e2e, n, nc = stream_one(port, prompts[j % len(prompts)], output_tokens)
                with lock:
                    ttfts.append(ttft); e2es.append(e2e); toks[0] += n; chunks[0] += nc
            except Exception:
                with lock:
                    fails[0] += 1
            j += concurrency

    t0 = time.time()
    th = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(concurrency)]
    for t in th:
        t.start()
    for t in th:
        t.join(timeout=duration_s + 900)
    wall = time.time() - t0
    return {"concurrency": concurrency, "duration_s": round(wall, 1), "requests": len(e2es), "failures": fails[0],
            "req_per_s": round(len(e2es) / wall, 3), "output_tok_per_s": round(toks[0] / wall, 1),
            "tokens_per_chunk": round(toks[0] / chunks[0], 2) if chunks[0] else None,
            "ttft_p50_ms": pct(ttfts, 50), "ttft_p99_ms": pct(ttfts, 99), "e2e_p50_ms": pct(e2es, 50),
            "input_tokens_words": input_tokens, "output_tokens": output_tokens}


def gpu_used_mib(kind):
    try:
        if kind == "nvidia":
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
            return [int(x) for x in out.split()]
        if kind == "amd":
            out = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"], capture_output=True, text=True, timeout=20).stdout
            d = json.loads(out or "{}")
            return [int(int(v.get("VRAM Total Used Memory (B)", 0)) / 2**20) for v in d.values() if isinstance(v, dict)]
    except Exception:
        return None
    return None


def main():
    spec = json.load(open(sys.argv[1]))
    out_dir = spec["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    port, engine = int(spec.get("port", 8000)), spec.get("engine", "vllm")
    res = {"engine": engine, "cmd": spec["cmd"], "phases_s": {}, "key_lines": [], "smoke": [], "probes": [], "greedy": None}
    log = open(os.path.join(out_dir, "server.log"), "w")
    t0 = time.time()
    proc = subprocess.Popen(spec["cmd"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            text=True, bufsize=1, start_new_session=True)
    pats = [(name, re.compile(rx, re.I)) for name, rx in PHASES.get(engine, PHASES["vllm"])]

    def reader():
        for line in proc.stdout:
            dt = time.time() - t0
            log.write(f"[{dt:9.2f}] {line}")
            for name, rx in pats:
                if name not in res["phases_s"] and rx.search(line):
                    res["phases_s"][name] = round(dt, 2)
            if KEY.search(line) and len(res["key_lines"]) < 400:
                res["key_lines"].append(f"{dt:.2f} {line.rstrip()[:300]}")
        log.flush()

    rt = threading.Thread(target=reader, daemon=True)
    rt.start()
    ok = False
    deadline = t0 + float(spec.get("health_timeout_s", 1800))
    while time.time() < deadline:
        if proc.poll() is not None:
            res["error"] = f"server exited with code {proc.returncode} before /health"
            break
        if http_ok(port, "/health"):
            res["phases_s"]["health_ok"] = round(time.time() - t0, 2)
            ok = True
            break
        time.sleep(0.5)
    else:
        res["error"] = f"/health not OK within {spec.get('health_timeout_s', 1800)} s"
    try:
        if ok:
            dt, text, usage = complete(port, "The capital of France is", 16)
            res["phases_s"]["first_answer"] = round(time.time() - t0, 2)
            res["first_answer_latency_s"] = round(dt, 3)
            prompts = ["Write one sentence about the ocean.", "List three prime numbers.", "What is 17 * 23?"]
            for p in prompts[: int(spec.get("smoke_prompts", 3))]:
                dt, text, usage = complete(port, p, 32)
                res["smoke"].append({"prompt": p, "latency_s": round(dt, 3), "text": text[:200], "usage": usage,
                                     "nonempty": bool(text.strip())})
            res["gpu_used_mib_serving"] = gpu_used_mib(spec.get("gpu_query"))
            for pr in spec.get("probes") or []:
                res["probes"].append(closed_loop(port, int(pr["concurrency"]), float(pr["duration_s"]),
                                                 int(pr.get("input_tokens", 512)), int(pr.get("output_tokens", 256))))
            g = spec.get("greedy")
            if g:
                runs = []
                for _ in range(int(g.get("repeats", 1))):
                    outs = []
                    for p in g["prompts"]:
                        _, text, _ = complete(port, p, int(g.get("max_tokens", 64)))
                        outs.append(text)
                    runs.append(outs)
                res["greedy"] = {"max_tokens": int(g.get("max_tokens", 64)), "runs": runs}
            for argv in spec.get("while_up") or []:
                w0 = time.time()
                cp = subprocess.run(argv, capture_output=True, text=True, timeout=float(spec.get("while_up_timeout_s", 3600)))
                res.setdefault("while_up", []).append({"argv": argv, "rc": cp.returncode, "seconds": round(time.time() - w0, 1),
                                                       "stdout_tail": cp.stdout[-4000:], "stderr_tail": cp.stderr[-1500:]})
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:500]
        ok = False
    # stop and time the scale-down
    ts = time.time()
    try:
        if spec.get("stop_cmd"):
            subprocess.run(spec["stop_cmd"], capture_output=True, timeout=120)
        else:
            os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=120)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
    res["stop_s"] = round(time.time() - ts, 2)
    kind = spec.get("gpu_query")
    if kind:
        tf = time.time()
        while time.time() - tf < 60:
            used = gpu_used_mib(kind)
            if used is not None and max(used or [0]) < 1024:
                res["gpu_free_after_stop_s"] = round(time.time() - ts, 2)
                break
            time.sleep(0.5)
    rt.join(timeout=10)
    log.close()
    res["ok"] = ok and all(s["nonempty"] for s in res["smoke"])
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=2)
    print("AMO_RESULT " + json.dumps(res))
    print("RUNARA_STATE=" + ("done" if res["ok"] else "failed"))


if __name__ == "__main__":
    main()
