"""spec plan / spec measure (speculative decoding) and the bench `speculative` arm, with the fake remote."""
from __future__ import annotations

import json

from amo import cli, engines, execution, paths
from amo.verbs import bench, spec
from tests.test_execution import _setup, cand, probe_reply

SLUG = "qwen3-30b-a3b"


def test_overlays_map_to_verified_flags():
    for eng in ("vllm", "sglang"):
        for method in ("mtp", "eagle3", "ngram"):
            kw = spec.overlay(eng, method, 3, {"repo": "x/draft", "revision": "a" * 40})
            c = cand(engine=eng, version="0.5.23" if eng == "sglang" else "0.34.0", engine_kwargs=dict(kw))
            engines.serve_argv(c)                       # every key has a flag; unknown keys would raise
    a = engines.serve_argv(cand(engine_kwargs={"speculative_config": spec.overlay("vllm", "mtp", 2)["speculative_config"]}))
    assert json.loads(a[a.index("--speculative-config") + 1]) == {"method": "mtp", "num_speculative_tokens": 2}
    assert spec.overlay("sglang", "eagle3", 4, None)["speculative_algorithm"] == "EAGLE3"


def test_plan_options_per_model():
    dense = spec.plan_options({"mtp_layers_excluded": 0}, ["vllm", "sglang", "trtllm"], [], [2, 4], ngram=True)
    assert {o["method"] for o in dense} == {"ngram"} and {o["engine"] for o in dense} == {"vllm", "sglang"}
    draft = {"repo": "org/qwen3-eagle3", "revision": "b" * 40, "bytes": 1_500_000_000}
    mtp = spec.plan_options({"mtp_layers_excluded": 1}, ["vllm"], [draft], [3], ngram=False)
    assert [o["id"] for o in mtp] == ["vllm-mtp-k3", "vllm-eagle3-qwen3-eagle3-k3"]
    assert all(o["requires_quality_gate"] and not o["app_mapped"] for o in mtp)
    assert mtp[1]["memory_bytes_extra"] == 1_500_000_000


def test_decide_keeps_only_above_the_noise_floor():
    d = spec.decide({1: 100.0, 64: 1000.0}, {1: 160.0, 64: 900.0}, noise=0.03)
    assert d["keep"] and d["wins_at"] == [1] and round(d["gain_by_concurrency"][64], 2) == -0.1
    assert not spec.decide({1: 100.0}, {1: 102.0}, noise=0.03)["keep"]
    assert spec.decide({1: 100.0}, {1: None}, noise=None)["gain_by_concurrency"][1] is None


def test_measure_keeps_mtp_at_low_concurrency_and_bench_serves_it(root, fake, monkeypatch):
    host = _setup(root)
    md = paths.model_dir("b1", SLUG)
    paths.write_json(md / "profile.json", {"mtp_layers_excluded": 1})
    assert cli.main(["--batch", "b1", "spec", "plan", SLUG, "--k", "2", "--no-ngram"]) == 0
    paths.write_json(md / "tune" / "c0.json", {"winner": {"engine_kwargs": {"max_model_len": 8192, "max_num_seqs": 64}},
                                               "noise_floor": 0.02})
    specs = []

    def put_capture(h, local, rem, excludes=None):
        if local.endswith("spec.json"):
            specs.append(json.loads(open(local).read()))
        return execution.remote.Result(0, "", "", 0)

    def reply(h, s):
        if "server_probe.py" not in s:
            return 0, "", ""
        is_spec = "--speculative-config" in " ".join(map(str, specs[-1]["cmd"]))
        probes = [{"concurrency": c, "requests": 50, "failures": 0, "ttft_p99_ms": 80.0, "e2e_p50_ms": 900.0,
                   "output_tok_per_s": base * (1.5 if is_spec and c == 1 else 0.85 if is_spec else 1.0)}
                  for c, base in ((1, 40.0), (64, 900.0))]
        return 0, probe_reply(probes=probes), ""

    fake.put, fake.responder = put_capture, reply
    assert cli.main(["--batch", "b1", "spec", "measure", SLUG, "--candidate", "c0", "--host", host, "--ladder", "1,64",
                     "--execute"]) == 0
    rec = paths.read_json(md / "spec" / "c0.json")
    assert rec["winner"]["option"] == "vllm-mtp-k2" and rec["winner"]["wins_at"] == [1]
    assert rec["winner"]["engine_kwargs"]["max_num_seqs"] == 64          # on top of the tuned config
    assert rec["requires_quality_gate"] and rec["app_gap"] and len(specs) == 2   # tune's noise floor: no repeat baseline

    c = execution.load_candidate("b1", SLUG, "c0")
    arms = bench.plan_arms(c, [c], ["optimised", "speculative"])
    sc = bench.with_spec(c, "b1", SLUG)
    cfg = bench.server_config("speculative", "vllm", sc)
    assert "--speculative-config" in cfg["extra_args"] and [a["arm"] for a in arms] == ["optimised", "speculative"]


def test_bench_speculative_arm_unsupported_without_a_kept_option(root, fake, capsys):
    host = _setup(root)
    assert cli.main(["--batch", "b1", "bench", SLUG, "--candidate", "c0", "--host", host, "--arms", "optimised,speculative"]) == 0
    assert "UNSUPPORTED: no kept speculative option" in capsys.readouterr().out


def test_measure_context_limit_applies_to_baseline_and_options(root, fake, capsys):
    host = _setup(root)
    md = paths.model_dir("b1", SLUG)
    paths.write_json(md / "profile.json", {"mtp_layers_excluded": 1})
    assert cli.main(["--batch", "b1", "spec", "plan", SLUG, "--k", "2", "--no-ngram"]) == 0
    assert cli.main(["--batch", "b1", "spec", "measure", SLUG, "--candidate", "c0", "--host", host,
                     "--max-model-len", "16384"]) == 0
    assert "context limited to 16384 tokens for every configuration" in capsys.readouterr().out


def test_probe_counts_tokens_not_chunks_under_speculative_decoding():
    """One SSE chunk per speculative step carries several tokens: the probe must use the engine's usage count."""
    import http.server
    import importlib.util
    import threading
    from pathlib import Path
    src = Path(__file__).resolve().parent.parent / "amo" / "remote_scripts" / "server_probe.py"
    sp = importlib.util.spec_from_file_location("server_probe", src)
    probe = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(probe)

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for _ in range(4):        # 4 chunks x 4 accepted tokens
                self.wfile.write(b'data: {"choices": [{"text": "a b c d"}]}\n\n')
            self.wfile.write(b'data: {"choices": [], "usage": {"completion_tokens": 16}}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ttft, e2e, n_tokens, n_chunks = probe.stream_one(srv.server_address[1], "x", 16)
    finally:
        srv.shutdown()
    assert (n_tokens, n_chunks) == (16, 4)


def test_quality_speculative_needs_a_kept_option_and_checks_it(root, fake, capsys):
    host = _setup(root)
    md = paths.model_dir("b1", SLUG)
    assert cli.main(["--batch", "b1", "quality", SLUG, "--candidate", "c0", "--host", host, "--speculative"]) == 2
    paths.write_json(md / "spec" / "c0.json", {"winner": {"engine_kwargs": {
        "speculative_config": {"method": "eagle3", "model": "/d", "num_speculative_tokens": 5}}}})
    capsys.readouterr()
    assert cli.main(["--batch", "b1", "--json", "quality", SLUG, "--candidate", "c0", "--host", host, "--speculative"]) == 0
    assert '"candidate": "c0-spec"' in capsys.readouterr().out


def test_lm_eval_runs_from_the_engine_venv():
    from amo.verbs import quality
    argv = quality.lm_eval_cmd("gsm8k", 10, 8000, {"python": "/root/onboard/envs/vllm-0.34.0/bin/python"})
    assert argv[0] == "/root/onboard/envs/vllm-0.34.0/bin/lm_eval"
    assert quality.lm_eval_cmd("gsm8k", 10, 8000, None, "/root/hf/Q")[-1].endswith(",tokenizer=/root/hf/Q")
    assert quality.lm_eval_cmd("gsm8k", 10, 8000, {"image": "x"})[0] == "lm_eval"
