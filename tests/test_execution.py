"""engines flag tables, launch / tune / bench / quality with the fake remote."""
from __future__ import annotations

import json

import pytest

from amo import cli, engines, execution, hostsfile, paths
from amo.verbs import bench, quality, tune

SHA = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"


def cand(**kw):
    c = {"id": "c0", "engine": "vllm", "version": "0.34.0", "vendor": "nvidia", "card": "nvidia-h100-80gb-hbm3",
         "model": {"repo": "Qwen/Qwen3-30B-A3B", "revision": SHA, "path": "/root/hf/Qwen/Qwen3-30B-A3B"},
         "precision": "bf16", "parallelism": {"tp": 1}, "engine_kwargs": {"max_model_len": 8192, "max_num_seqs": 32}}
    c.update(kw)
    return c


# ---------- engines ----------
def test_vllm_matches_app_semantics():
    c = cand(engine_kwargs={"max_model_len": 8192, "enforce_eager": False, "enable_prefix_caching": True,
                            "compilation_config": {"level": 3}, "kv_cache_dtype": "fp8"})
    a = engines.serve_argv(c, 8000)
    assert a[:3] == ["vllm", "serve", "/root/hf/Qwen/Qwen3-30B-A3B"]
    assert "--no-enforce-eager" in a and "--enable-prefix-caching" in a
    assert a[a.index("--compilation-config") + 1] == '{"level":3}'
    assert a[a.index("--tensor-parallel-size") + 1] == "1" and a[-4:] == ["--host", "127.0.0.1", "--port", "8000"]
    keys = [w for w in a if w.startswith("--") and w not in ("--served-model-name", "--tensor-parallel-size", "--host", "--port")]
    assert keys == sorted(keys, key=lambda f: [k for k, v in engines.TABLES["vllm"].items() if v.name == f or v.negative == f][0])


def test_unknown_or_bad_kwargs_are_errors():
    with pytest.raises(engines.CandidateError, match="no verified flag"):
        engines.serve_argv(cand(engine_kwargs={"made_up_knob": 1}))
    with pytest.raises(engines.CandidateError):
        engines.serve_argv(cand(engine_kwargs={"max_num_seqs": 0}))
    with pytest.raises(engines.CandidateError):
        engines.serve_argv(cand(engine_kwargs={"max_num_seqs": "32"}))
    with pytest.raises(engines.CandidateError, match="sha"):
        engines.serve_argv(cand(model={"repo": "x/y", "revision": "main"}))


def test_sglang_store_true_false_is_omitted_and_parallel():
    c = cand(engine="sglang", version="0.5.23", engine_kwargs={"disable_radix_cache": False, "cuda_graph_bs_decode": [1, 2, 4],
             "ep_num_redundant_experts": 0, "enable_eplb": True},
             parallelism={"tp": 4, "ep": True, "dp_attention": True})
    a = engines.serve_argv(c)
    assert "--disable-radix-cache" not in a
    assert a[a.index("--cuda-graph-bs-decode") + 1:a.index("--cuda-graph-bs-decode") + 4] == ["1", "2", "4"]
    assert ["--tp-size", "4"] == a[a.index("--tp-size"):a.index("--tp-size") + 2] and "--enable-dp-attention" in a
    assert a[a.index("--ep-size") + 1] == "4"


def test_trtllm_and_atom_commands():
    t = engines.serve_argv(cand(engine="trtllm", version="1.3.0rc16", engine_kwargs={"max_batch_size": 64, "kv_cache_dtype": "fp8"},
                                parallelism={"tp": 2, "ep": 2}))
    assert t[:4] == ["trtllm-serve", "serve", "/root/hf/Qwen/Qwen3-30B-A3B", "--backend"] and "--ep_size" in t
    a = engines.serve_argv(cand(engine="atom", version="0.1.8.dev77+gdf86c4829", vendor="amd",
                                engine_kwargs={"max_num_seqs": 64, "enable_prefix_caching": False}))
    assert "--server-port" in a and "--no-enable_prefix_caching" in a
    assert engines.engine_env(cand(engine="atom"))["ATOM_FORCE_ATTN_TRITON"] == "1"


def test_vllm_eplb_config():
    a = engines.serve_argv(cand(parallelism={"tp": 8, "ep": True, "eplb": {"enabled": True, "num_redundant_experts": 32, "window_size": 500}}))
    assert "--enable-expert-parallel" in a
    assert json.loads(a[a.index("--eplb-config") + 1]) == {"num_redundant_experts": 32, "window_size": 500}


def test_app_gaps():
    assert any("verified for ['0.29.0']" in g for g in engines.app_gaps(cand()))
    assert engines.app_gaps(cand(version="0.29.0")) == []
    g = engines.app_gaps(cand(version="0.29.0", engine_kwargs={"enable_eplb": True}, parallelism={"tp": 2, "ep": True}))
    assert any("not mapped" in x for x in g) and any("tensor parallelism only" in x for x in g)
    assert engines.app_gaps(cand(engine="trtllm", version="1.3.0rc16"))[0].startswith("the app has no command builder")


# ---------- execution plumbing ----------
def _setup(root, c=None, env_runtime="venv"):
    md = paths.model_dir("b1", "qwen3-30b-a3b")
    paths.write_json(md / "candidates.json", {"candidates": [c or cand()]})
    host = "rented" if env_runtime == "venv" else "dockerbox"
    rec = {"ok": True, "runtime": env_runtime, "venv": "/root/onboard/envs/vllm-0.34.0", "python": "/root/onboard/envs/vllm-0.34.0/bin/python",
           "image": "vllm/vllm-openai:v0.34.0" if env_runtime != "venv" else None}
    paths.write_json(paths.envs_dir(host) / f"{(c or cand())['engine']}.json", rec)
    p = root / "config" / "versions.yaml"
    p.write_text(p.read_text().replace("verified: false", "verified: true"))
    return host


def probe_reply(phases=None, probes=None, greedy=None, ok=True):
    res = {"phases_s": phases or {"weights_loaded": 30.0, "health_ok": 48.1, "first_answer": 48.2}, "stop_s": 0.5,
           "smoke": [{"prompt": "p", "nonempty": True, "text": "x"}], "probes": probes or [], "greedy": greedy, "ok": ok}
    return f"AMO_RESULT {json.dumps(res)}\nRUNARA_STATE={'done' if ok else 'failed'}\n"


def test_wrap_container_and_venv(root):
    c = cand()
    cmd, stop, how = execution.wrap(c, hostsfile.get("dockerbox"), {"runtime": "docker", "image": "img:1"}, 8000, "t")
    assert cmd[:2] == ["docker", "run"] and "img:1" in cmd and stop == ["docker", "stop", "-t", "30", "onboard-t"]
    cmd, stop, how = execution.wrap(c, hostsfile.get("rented"), {"runtime": "venv", "venv": "/v"}, 8000, "t")
    assert cmd[0] == "bash" and "source /v/bin/activate" in cmd[2] and stop is None


def test_launch_dry_run_and_execute(root, fake, capsys):
    host = _setup(root)
    assert cli.main(["--batch", "b1", "launch", "qwen3-30b-a3b", "--candidate", "c0", "--host", host]) == 0
    assert fake.calls == []
    assert "vllm serve" in capsys.readouterr().out
    fake.responder = lambda h, s: (0, probe_reply(), "") if "server_probe.py" in s else (0, "", "")
    assert cli.main(["--batch", "b1", "launch", "qwen3-30b-a3b", "--candidate", "0", "--host", host, "--execute"]) == 0
    rec = paths.read_json(root / "runs" / "b1" / "qwen3-30b-a3b" / "launch" / "c0.json")
    assert rec["ok"] and rec["phases_s"]["health_ok"] == 48.1 and rec["app_gaps"]
    kinds = [k for k, _, _ in fake.calls]
    assert kinds.count("put") == 2 and "get" in kinds


def test_tune_successive_halving(root, fake, capsys):
    host = _setup(root)
    (root / "config" / "knobs.yaml").write_text("engines:\n  vllm:\n    max_num_seqs: [32, 64, 128, 256]\n")
    space, src = tune.search_space("vllm")
    assert space == {"max_num_seqs": [32, 64, 128, 256]} and src.endswith("knobs.yaml")
    assert tune.plan_rounds(4, 3) == [4, 2, 1]

    def responder(h, s):
        if "server_probe.py" not in s:
            return 0, "", ""
        spec_id = s  # throughput grows with max_num_seqs; 256 fails
        return 0, "", ""
    # the spec is shipped by put; read the seqs back from the last put'd spec through the call log
    seqs_by_order = []

    def put_capture(h, local, rem, excludes=None):
        if local.endswith("spec.json"):
            spec = json.loads(open(local).read())
            seqs_by_order.append(int(spec["cmd"][2].split("--max-num-seqs ")[1].split()[0]))
        return execution.remote.Result(0, "", "", 0)

    fake.put = put_capture

    def run_reply(h, s):
        if "server_probe.py" not in s:
            return 0, "", ""
        n = seqs_by_order[-1]
        pr = {"requests": 100, "failures": 5 if n == 256 else 0, "output_tok_per_s": float(n), "ttft_p99_ms": 100.0,
              "req_per_s": n / 10, "concurrency": 64}
        return 0, probe_reply(probes=[pr]), ""
    fake.responder = run_reply
    assert cli.main(["--batch", "b1", "tune", "qwen3-30b-a3b", "--candidate", "c0", "--host", host, "--execute"]) == 0
    rec = paths.read_json(root / "runs" / "b1" / "qwen3-30b-a3b" / "tune" / "c0.json")
    assert rec["winner"]["engine_kwargs"]["max_num_seqs"] == 128          # 256 had failures
    # round 0: the candidate twice (noise floor) + 64, 128, 256
    assert [e["round"] for e in rec["evaluations"]].count(0) == 5
    assert rec["noise_floor"] == 0 and "beats the candidate" in rec["decision"]


def test_tune_winner_must_hold_up_on_reconfirmation(root, fake, capsys):
    """Successive halving re-measures a surviving variant with a longer probe specifically to screen out
    noise -- the winner's gain must come from its LAST (most-confirmed) round, not the best of its noisy
    draws. Mirrors a real false "tuned" verdict the verifier caught during a real onboarding run: round 0
    gave a variant a 0.31% gain (just above a 0.21% noise floor), but round 1's reconfirmation of that same
    variant came in at only 0.17% -- below the floor -- so the decision must keep the candidate's own
    settings, not the knob."""
    host = _setup(root, cand(engine="sglang", version="0.5.23", engine_kwargs={}))
    (root / "config" / "knobs.yaml").write_text("engines:\n  sglang:\n    max_running_requests: [32]\n")
    calls = []

    def put_capture(h, local, rem, excludes=None):
        if local.endswith("spec.json"):
            calls.append(local)
        return execution.remote.Result(0, "", "", 0)
    fake.put = put_capture
    # t0, t0rep, t1(round 0), then round 1 (the final round): t1 reconfirmed, then t0 and t0rep both re-run
    # at the same duration for a same-length baseline pair -- the real session's own numbers, plus that pair
    scores = [290.5, 291.1, 291.4, 291.0, 290.5, 291.1]

    def run_reply(h, s):
        if "server_probe.py" not in s:
            return 0, "", ""
        n = scores[len(calls) - 1]
        pr = {"requests": 100, "failures": 0, "output_tok_per_s": n, "ttft_p99_ms": 100.0, "req_per_s": 10, "concurrency": 64}
        return 0, probe_reply(probes=[pr]), ""
    fake.responder = run_reply
    assert cli.main(["--batch", "b1", "tune", "qwen3-30b-a3b", "--candidate", "c0", "--host", host, "--execute"]) == 0
    rec = paths.read_json(root / "runs" / "b1" / "qwen3-30b-a3b" / "tune" / "c0.json")
    assert rec["winner"]["engine_kwargs"] == {}                            # kept the candidate's own settings
    assert "kept the candidate" in rec["decision"]
    assert round(rec["gain_over_candidate"], 5) == round(291.0 / 290.8 - 1, 5)   # the LAST round's score, not 291.4


def test_tune_baseline_remeasured_at_final_round_duration(root, fake, capsys):
    """A longer probe in a later round can lift every score by about the same amount (seen for real: a
    confirmed winner's final-round score jumped ~12 tok/s over round 0, and so did the runner-up's) -- so
    the gain must never be computed between a final-round winner and a round-0 baseline. The fix re-measures
    the baseline at the FINAL round's own duration, so a uniform duration-driven lift cancels out and the
    decision reflects the knob's real (near-zero) effect, not the probe simply getting longer."""
    host = _setup(root, cand(engine="sglang", version="0.5.23", engine_kwargs={}))
    (root / "config" / "knobs.yaml").write_text("engines:\n  sglang:\n    cuda_graph_max_bs_decode: [32]\n")
    calls = []

    def put_capture(h, local, rem, excludes=None):
        if local.endswith("spec.json"):
            calls.append(local)
        return execution.remote.Result(0, "", "", 0)
    fake.put = put_capture
    # round 0: t0, t0rep, t1 -- a modest, inconclusive edge. round 1 (final): t1 reconfirmed, then t0 and
    # t0rep both re-run at the same (longer) duration -- all three jump by about the same amount, the real
    # confound this fix targets.
    scores = [285.0, 286.0, 286.5, 298.0, 297.8, 298.0]

    def run_reply(h, s):
        if "server_probe.py" not in s:
            return 0, "", ""
        n = scores[len(calls) - 1]
        pr = {"requests": 100, "failures": 0, "output_tok_per_s": n, "ttft_p99_ms": 100.0, "req_per_s": 10, "concurrency": 64}
        return 0, probe_reply(probes=[pr]), ""
    fake.responder = run_reply
    assert cli.main(["--batch", "b1", "tune", "qwen3-30b-a3b", "--candidate", "c0", "--host", host, "--execute"]) == 0
    rec = paths.read_json(root / "runs" / "b1" / "qwen3-30b-a3b" / "tune" / "c0.json")
    assert rec["winner"]["engine_kwargs"] == {}                            # kept the candidate's own settings
    assert "kept the candidate" in rec["decision"]
    # the gain is the final round's own baseline pair (297.8, 298.0), never round 0's 285.0 -- which would
    # have looked like a huge, bogus ~4.6% win purely from the probe getting longer
    assert round(rec["gain_over_candidate"], 5) == round(298.0 / 297.9 - 1, 5)
    final_round_t0 = [e for e in rec["evaluations"] if e["variant"] == "c0-t0" and e["round"] == 1]
    assert len(final_round_t0) == 1 and final_round_t0[0]["score"] == 297.8


def test_tune_noise_floor_measured_at_final_round_duration(root, fake, capsys):
    """round 0's noise floor comes from a short, noisy probe and can badly understate the real spread at a
    longer duration (seen for real: a round-0 noise floor of 0.035% was an order of magnitude smaller than
    the ~0.3-0.4% spread the same final round actually showed). If a gain were judged against round 0's tiny
    noise floor, almost anything would look like a win. The fix re-measures BOTH t0 and t0rep at the final
    round's own duration, so the noise floor used for the decision reflects that duration's real variance."""
    host = _setup(root, cand(engine="sglang", version="0.5.23", engine_kwargs={}))
    (root / "config" / "knobs.yaml").write_text("engines:\n  sglang:\n    mem_fraction_static: [0.8]\n")
    calls = []

    def put_capture(h, local, rem, excludes=None):
        if local.endswith("spec.json"):
            calls.append(local)
        return execution.remote.Result(0, "", "", 0)
    fake.put = put_capture
    # round 0: a tiny, tight noise floor (0.05%). round 1 (final): the SAME configs show a much wider spread
    # (~1%) at the longer duration -- t1's 0.7% edge over the final-round baseline pair is well inside that
    # wider spread, even though it would have cleared round 0's tiny floor by 14x.
    scores = [200.0, 200.1, 200.3, 212.5, 210.0, 212.0]

    def run_reply(h, s):
        if "server_probe.py" not in s:
            return 0, "", ""
        n = scores[len(calls) - 1]
        pr = {"requests": 100, "failures": 0, "output_tok_per_s": n, "ttft_p99_ms": 100.0, "req_per_s": 10, "concurrency": 64}
        return 0, probe_reply(probes=[pr]), ""
    fake.responder = run_reply
    assert cli.main(["--batch", "b1", "tune", "qwen3-30b-a3b", "--candidate", "c0", "--host", host, "--execute"]) == 0
    rec = paths.read_json(root / "runs" / "b1" / "qwen3-30b-a3b" / "tune" / "c0.json")
    assert rec["winner"]["engine_kwargs"] == {}                            # kept the candidate's own settings
    assert "kept the candidate" in rec["decision"]
    # the noise floor reported is the final round's real (wide) spread, not round 0's tiny one
    assert round(rec["noise_floor"], 4) == round(abs(210.0 - 212.0) / ((210.0 + 212.0) / 2), 4)
    assert rec["noise_floor"] > 0.005                                      # nowhere near round 0's ~0.0005


def test_tune_builtin_when_no_knobs(root):
    (root / "config" / "knobs.yaml").unlink(missing_ok=True)   # PART B ships knobs.yaml; this test is about its absence
    space, src = tune.search_space("sglang")
    assert "max_running_requests" in space and src.startswith("built-in")
    with pytest.raises(engines.CandidateError):
        tune.variants(cand(), {"not_a_knob": [1]}, 4)


def test_bench_arm_plan_and_configs(root):
    c = cand(engine="sglang", version="0.5.23", parallelism={"tp": 2, "ep": True},
             engine_kwargs={"max_running_requests": 128, "chunked_prefill_size": 8192})
    allc = [cand(id="v"), c, cand(id="t", engine="trtllm", version="1.3.0rc16", engine_kwargs={})]
    arms = bench.plan_arms(c, allc, ["baseline", "engine-default", "optimised"])
    assert [(a["arm"], a["engine"]) for a in arms] == [("baseline", "vllm"), ("engine-default", "sglang"),
                                                        ("engine-default", "trtllm"), ("optimised", "sglang")]
    assert "unsupported" not in arms[2]                               # TRT-LLM runs through ladder.py's CmdServer
    tcmd = bench.trtllm_cmd("engine-default", c, 8731)
    assert tcmd[:3] == ["trtllm-serve", "serve", "/root/hf/Qwen/Qwen3-30B-A3B"] and tcmd[tcmd.index("--tp_size") + 1] == "2"
    assert "--max_batch_size" not in tcmd                              # defaults: model + GPU count only
    base = bench.server_config("baseline", "vllm", c)
    # model.revision flows into config; layer4-m0's own ServerConfig.command() adds --revision to the actual
    # launch command whenever it is set, even for a local path -- the harness contract (contracts.py) requires
    # checkpoint/revision on every run record, and the launch command itself should prove it
    assert base == {"engine": "vllm", "model": "/root/hf/Qwen/Qwen3-30B-A3B", "revision": SHA, "tensor_parallel_size": 2}
    dp = cand(parallelism={"tp": 1, "dp": 2})
    assert bench.server_config("baseline", "vllm", dp)["tensor_parallel_size"] == 2
    assert "--data-parallel-size" in bench.server_config("optimised", "vllm", dp)["extra_args"]
    ed = bench.server_config("engine-default", "sglang", c)
    assert "extra_args" not in ed                                   # defaults: model + GPU count only
    opt = bench.server_config("optimised", "sglang", c)
    assert opt["tensor_parallel_size"] == 2 and "--tp-size" not in opt["extra_args"]
    assert opt["extra_args"][:2] == ["--ep-size", "2"] and "--max-running-requests" in opt["extra_args"]


def test_bench_optimised_arm_uses_tuned_knobs(root, fake, capsys):
    """DESIGN.md: the optimised arm carries the tuned knobs (tune/<id>.json's winner), not just
    candidates.json's own engine_kwargs -- a gap the verifier found during a real onboarding run."""
    host = _setup(root)
    paths.write_json(paths.model_dir("b1", "qwen3-30b-a3b") / "tune" / "c0.json",
                      {"winner": {"id": "c0-t1", "engine_kwargs": {"max_model_len": 8192, "max_num_seqs": 64}}})
    assert cli.main(["--batch", "b1", "bench", "qwen3-30b-a3b", "--candidate", "c0", "--host", host]) == 0
    o = capsys.readouterr().out
    opt_line = next(ln for ln in o.splitlines() if "optimised" in ln)
    assert "--max-num-seqs 64" in opt_line                            # tuned override, not candidates.json's 32
    base_line = next(ln for ln in o.splitlines() if "baseline" in ln)
    assert "engine defaults" in base_line                             # baseline/engine-default never see tuning


def test_bench_estimate_grows_with_ladder():
    small = bench.estimate_arm_s(["chat"], [1, 4], 200, 10, False)
    big = bench.estimate_arm_s(["chat", "rag", "batch"], list(bench.LADDER), 200, 10, True)
    assert 0 < small < big


def test_bench_dry_run_prints_ladder(root, fake, capsys):
    host = _setup(root)
    assert cli.main(["--batch", "b1", "bench", "qwen3-30b-a3b", "--candidate", "c0", "--host", host]) == 0
    o = capsys.readouterr().out
    assert "ladder [1, 4, 16, 32, 64, 128, 256]" in o and "c=256: 2560" in o and "c=1: 200" in o
    assert "baseline" in o and "optimised" in o and "min" in o and fake.calls == []


def test_bench_execute_layout(root, fake):
    host = _setup(root)
    fake.responder = lambda h, s: (0, 'AMO_ARM {"workload": "chat", "arm": "x", "error": null, "levels": 7}\nRUNARA_STATE=done\n', "")
    rc = cli.main(["--batch", "b1", "bench", "qwen3-30b-a3b", "--candidate", "c0", "--host", host, "--execute",
                   "--workloads", "chat"])
    rec = paths.read_json(root / "runs" / "b1" / "qwen3-30b-a3b" / "bench" / "c0.json")
    arms = {(a["arm"], a["engine"]): a for a in rec["arms"]}
    assert arms[("baseline", "vllm")]["state"] == "done" and arms[("optimised", "vllm")]["state"] == "done"
    assert arms[("optimised", "vllm")]["result_dir"].startswith("bench/c0/nvidia-h100-80gb-hbm3/m0/vllm/qwen3-30b-a3b/bf16/")
    specs = [p for k, _, p in fake.calls if k == "put" and "spec-" in p]
    assert len(specs) == 2 and rc == 0


def test_bench_runs_trtllm_arm_with_its_own_command(root, fake):
    host = _setup(root, cand(engine="trtllm", version="1.3.0rc16", engine_kwargs={}))
    cli.main(["--batch", "b1", "bench", "qwen3-30b-a3b", "--candidate", "c0", "--host", host, "--execute", "--workloads", "chat"])
    rec = paths.read_json(root / "runs" / "b1" / "qwen3-30b-a3b" / "bench" / "c0.json")
    opt = [a for a in rec["arms"] if a["arm"] == "optimised"][0]
    assert opt["engine"] == "trtllm" and "no trtllm engine" not in str(opt.get("unsupported"))


def test_quality_judge():
    same = [["a b c d", "x y"], ["a b c d", "x y"]]
    noisy = [["a b c d", "x y"], ["a b c e", "x y"]]
    r = quality.judge(same, same, 0.15)
    assert r["pass"] and r["cross_agreement"] == 1.0
    r = quality.judge([["totally different", "words"]] * 2, same, 0.15)
    assert not r["pass"] and not r["checks"]["agreement"]
    r = quality.judge(noisy, noisy, 0.15)                     # noise in both: judged against the noise floor
    assert r["floor"] == round(0.875 - 0.15, 4) and r["pass"]
    r = quality.judge([["", "x"], ["", "x"]], same, 0.15)
    assert not r["checks"]["nonempty"]
    assert quality.judge(same, same, 0.15, lm=(0.80, 0.83), lm_tol=0.02)["pass"] is False


def test_quality_default_arm_and_lm_eval_parse():
    d = quality.default_arm(cand(engine_kwargs={"max_model_len": 8192, "kv_cache_dtype": "fp8", "max_num_seqs": 64}))
    assert d["engine_kwargs"] == {"max_model_len": 8192} and d["id"] == "c0-default"
    table = "|Tasks|Version|Filter|n-shot|Metric|Value|Stderr|\n|gsm8k|3|strict-match|5|exact_match|0.8150|±|0.0275|"
    assert quality.parse_lm_eval(table) == 0.815


def test_quality_execute(root, fake):
    host = _setup(root)
    g = {"max_tokens": 64, "runs": [["Paris", "blue"], ["Paris", "blue"]]}
    fake.responder = lambda h, s: (0, probe_reply(greedy=g), "") if "server_probe.py" in s else (0, "", "")
    assert cli.main(["--batch", "b1", "quality", "qwen3-30b-a3b", "--candidate", "c0", "--host", host, "--execute"]) == 0
    rec = paths.read_json(root / "runs" / "b1" / "qwen3-30b-a3b" / "quality" / "c0.json")
    assert rec["pass"] and rec["cross_agreement"] == 1.0


def test_server_probe_compiles_and_helpers():
    import importlib.util
    spec = importlib.util.spec_from_file_location("sp", execution.PROBE_SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.pct([0.1, 0.2, 0.3, 0.4], 50) in (200.0, 300.0)
    assert m.pct([], 99) is None
    import re
    assert re.search(m.PHASES["vllm"][0][1], "INFO Model loading took 57.0 GiB and 31.0 seconds", re.I)
    assert re.search(m.PHASES["sglang"][-1][1], "The server is fired up and ready to roll!", re.I)
