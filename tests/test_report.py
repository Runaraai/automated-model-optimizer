import copy
import json
import unittest
from pathlib import Path

import yaml

from amo import batch as B
from amo import report as R
from tests.harness import FIXTURES, TempRuns, run

BENCH = FIXTURES / "bench"
EXAMPLE = Path(__file__).resolve().parent.parent / "batches" / "example.yaml"
BATCH = "example-2026-12"
MODEL = "qwen3-30b-a3b"
CARD = "nvidia-b200"


def place(runs: Path, arm: str, engine: str, *, cand="0", precision="bf16", workload="batch", doc=None, fixture=None):
    d = runs / BATCH / MODEL / "bench" / cand / CARD / "m0" / engine / MODEL / precision / workload / arm
    d.mkdir(parents=True, exist_ok=True)
    doc = doc if doc is not None else json.loads((BENCH / f"{fixture or arm}.run.json").read_text())
    (d / "run.json").write_text(json.dumps(doc))
    return d / "run.json"


def fixture(name):
    return json.loads((BENCH / f"{name}.run.json").read_text())


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.ctx = TempRuns()
        self.runs = self.ctx.__enter__()

    def tearDown(self):
        self.ctx.__exit__(None, None, None)

    def build(self, slo=None):
        return R.build(BATCH, slo)

    def test_real_fixture_ladder_ratios_and_hashes(self):
        pb = place(self.runs, "baseline", "vllm")
        place(self.runs, "engine-default", "sglang")
        po = place(self.runs, "optimised", "sglang")
        rep = self.build()
        g = rep["groups"][0]
        self.assertEqual((g["model"], g["card"], g["workload"]), (MODEL, CARD, "batch"))
        self.assertEqual([a["arm"] for a in g["arms"]], ["baseline", "engine-default", "optimised"])
        base, opt = g["arms"][0], g["arms"][2]
        self.assertEqual(sorted(map(int, base["levels"])), [16, 64, 128])
        b16 = fixture("baseline")["loads"][0]
        o16 = fixture("optimised")["loads"][0]
        r16 = g["comparisons"][0]["ratios"]["16"]
        self.assertAlmostEqual(r16["throughput"], round(o16["output_tok_per_s"] / b16["output_tok_per_s"], 3))
        self.assertAlmostEqual(r16["ttft_p99"], round(o16["ttft_ms"]["p99"] / b16["ttft_ms"]["p99"], 3))
        self.assertAlmostEqual(r16["tpot_p90"], round(o16["tpot_ms"]["p90"] / b16["tpot_ms"]["p90"], 3))
        self.assertEqual(g["comparisons"][0]["ratios"]["1"], "missing")
        self.assertEqual(base["source"]["sha256"], R.sha256(pb))
        self.assertEqual(opt["source"]["run"], str(po.relative_to(self.runs / BATCH)))
        self.assertEqual(g["workload_spec"]["input_tokens"], 1024)
        md = (self.runs / BATCH / "REPORT.md").read_text()
        self.assertIn("| 1 | missing |", md)
        self.assertIn("session not recorded", md)
        self.assertIn(base["source"]["sha256"][:12], md)
        self.assertEqual(json.loads((self.runs / BATCH / "REPORT.json").read_text())["schema"], R.SCHEMA)

    def test_missing_level_is_not_interpolated(self):
        place(self.runs, "baseline", "vllm")
        o = fixture("optimised")
        o["loads"] = [l for l in o["loads"] if l["load"] != 64]
        place(self.runs, "optimised", "sglang", doc=o)
        g = self.build()["groups"][0]
        self.assertEqual(g["comparisons"][0]["ratios"]["64"], "missing")
        self.assertNotIn("64", g["arms"][1]["levels"])
        self.assertIsInstance(g["comparisons"][0]["ratios"]["128"], dict)

    def test_unsupported_level_and_failed_arm(self):
        o = fixture("optimised")
        o["loads"].append({"load_kind": "conc", "load": 256, "unsupported": "KV cache holds 180 sequences at this context"})
        place(self.runs, "baseline", "vllm")
        place(self.runs, "optimised", "sglang", doc=o)
        d = self.runs / BATCH / MODEL / "bench" / "1" / CARD / "m0" / "trtllm" / MODEL / "bf16" / "batch" / "engine-default"
        d.mkdir(parents=True)
        (d / "failed.json").write_text(json.dumps({"cause": "engine refused: unsupported architecture"}))
        rep = self.build()
        g = rep["groups"][0]
        opt = next(a for a in g["arms"] if a["arm"] == "optimised")
        self.assertEqual(opt["levels"]["256"], {"status": "unsupported", "reason": "KV cache holds 180 sequences at this context", "requests": None})
        self.assertEqual(g["comparisons"][0]["ratios"]["256"], "missing")
        trt = next(a for a in g["arms"] if a["engine"] == "trtllm")
        self.assertEqual(trt["status"], "unsupported")
        md = (self.runs / BATCH / "REPORT.md").read_text()
        self.assertIn("| 256 | unsupported: KV cache holds 180 sequences", md)
        self.assertIn("Did not start: engine refused", md)

    def test_cross_session_and_host_notes(self):
        b, o = fixture("baseline"), fixture("optimised")
        b.update(host="h100-a", session_id="s1")
        o.update(host="h100-b", session_id="s2")
        place(self.runs, "baseline", "vllm", doc=b)
        place(self.runs, "optimised", "sglang", doc=o)
        notes = self.build()["groups"][0]["comparisons"][0]["notes"]
        self.assertIn("different hosts: h100-b vs h100-a", notes)
        self.assertIn("different sessions: s2 vs s1", notes)
        # Same session and host: no note at all.
        o.update(host="h100-a", session_id="s1")
        place(self.runs, "optimised", "sglang", doc=o)
        self.assertEqual(self.build()["groups"][0]["comparisons"][0]["notes"], [])

    def test_same_session_baseline_preferred(self):
        b1, b2, o = fixture("baseline"), fixture("baseline"), fixture("optimised")
        b1.update(host="h", session_id="old")
        b2.update(host="h", session_id="new")
        o.update(host="h", session_id="new")
        place(self.runs, "baseline", "vllm", cand="0", doc=b1)
        place(self.runs, "baseline", "vllm", cand="1", doc=b2)
        place(self.runs, "optimised", "sglang", cand="1", doc=o)
        cmp_ = self.build()["groups"][0]["comparisons"][0]
        self.assertEqual(cmp_["baseline"]["candidate"], "1")

    def test_slo_crossover(self):
        lv = lambda ttft, tpot, failed=0: {"status": "ok", "ttft_p99_ms": ttft, "tpot_p90_ms": tpot, "requests_ok": 200, "requests_failed": failed}
        slo = {"ttft_p99_ms": 2000, "tpot_p90_ms": 100}
        levels = {1: lv(50, 10), 4: lv(60, 12), 16: lv(300, 40), 32: lv(2500, 60), 64: lv(900, 50)}
        s = R.slo_crossover(levels, slo)
        self.assertEqual((s["max_concurrency_meeting_slo"], s["first_level_missing_slo"]), (16, 32))  # 64 meets, but after a miss
        failing = {1: lv(50, 10), 4: lv(60, 12, failed=5)}       # 5/205 > 1%
        self.assertEqual(R.slo_crossover(failing, slo)["max_concurrency_meeting_slo"], 1)
        gap = R.slo_crossover({1: lv(50, 10), 16: lv(60, 12)}, slo)
        self.assertEqual(gap["max_concurrency_meeting_slo"], 16)
        self.assertIn("c=32 not measured", gap["notes"][0])
        self.assertEqual(R.slo_crossover({4: lv(50, 10)}, slo)["notes"], ["c=16 not measured, so the true limit may be higher than c=4"])
        self.assertIsNone(R.slo_crossover({1: {"status": "unsupported", "reason": "x"}}, slo)["max_concurrency_meeting_slo"])

    def test_slo_defaults_and_batch_override(self):
        self.assertEqual(R.slo_for("chat", None), {"ttft_p99_ms": 2000, "tpot_p90_ms": 100})
        self.assertEqual(R.slo_for("batch", None), {"ttft_p99_ms": None, "tpot_p90_ms": None})
        self.assertEqual(R.slo_for("chat", {"chat": {"ttft_p99_ms": 500}})["ttft_p99_ms"], 500)
        b = yaml.safe_load(EXAMPLE.read_text())
        b["slo"] = {"chat": {"ttft_p99_ms": 500, "tpot_p90_ms": 40}}
        B.validate(b)
        b["slo"] = {"chat": {"p99": 5}}
        with self.assertRaisesRegex(B.BatchError, "only ttft_p99_ms and tpot_p90_ms"):
            B.validate(b)

    def test_precision_change_shown_separately(self):
        place(self.runs, "baseline", "vllm")
        place(self.runs, "optimised", "sglang", cand="0", fixture="optimised")
        place(self.runs, "optimised", "sglang", cand="1", precision="fp8", fixture="optimised")
        (self.runs / BATCH / MODEL / "quality").mkdir(parents=True)
        (self.runs / BATCH / MODEL / "quality" / "1.json").write_text('{"passed": false, "summary": "gsm8k -3.1 pts"}')
        rep = self.build()
        groups = rep["groups"]
        self.assertEqual(len(groups), 1)                       # same model x card x workload
        cmps = groups[0]["comparisons"]
        self.assertEqual(sorted(c["optimised"]["precision"] for c in cmps), ["bf16", "fp8"])
        fp8 = next(c for c in cmps if c["optimised"]["precision"] == "fp8")
        self.assertIn("precision differs: optimised fp8 vs baseline bf16; quality gate NOT passed", fp8["notes"])

    def test_per_gpu_throughput_and_ladder_refusals(self):
        b, o = fixture("baseline"), fixture("optimised")
        o["gpus"] = 2
        o["ladder"] = [{"concurrency": 256, "status": "unsupported", "reason": "KV capacity 40000 tokens < 256 x ~2816 tokens per request"}]
        place(self.runs, "baseline", "vllm", doc=b)
        place(self.runs, "optimised", "sglang", doc=o)
        g = self.build()["groups"][0]
        opt = next(a for a in g["arms"] if a["arm"] == "optimised")
        self.assertEqual(opt["gpus"], 2)
        lv = opt["levels"]["16"]
        self.assertAlmostEqual(lv["output_tok_per_s_per_gpu"], lv["output_tok_per_s"] / 2)
        self.assertEqual(opt["levels"]["256"]["status"], "unsupported")
        self.assertIn("KV capacity", opt["levels"]["256"]["reason"])
        base = next(a for a in g["arms"] if a["arm"] == "baseline")
        self.assertNotIn("output_tok_per_s_per_gpu", base["levels"]["16"])     # GPU count not recorded: no per-GPU number

    def test_no_baseline_note_and_cli(self):
        place(self.runs, "optimised", "sglang")
        B.init(EXAMPLE)
        rc, out = run("--batch", BATCH, "report")
        self.assertIn("1 model x card x workload groups, 1 arms", out)
        rep = json.loads((self.runs / BATCH / "REPORT.json").read_text())
        self.assertIn("no baseline arm measured", rep["groups"][0]["notes"][0])


if __name__ == "__main__":
    unittest.main()
