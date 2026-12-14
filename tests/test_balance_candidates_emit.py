import json
import shutil
import tempfile
import unittest
from pathlib import Path

from amo import balance as BAL
from amo import candidates as CAND
from amo import emit as EMIT
from amo import fit as F
from amo.paths import sibling_dir
from amo.profile import build_profile
from tests.harness import CONFIGS

LAYER4 = sibling_dir("layer4-m0")
APP_CATALOG = sibling_dir("app-runara-ai") / "data/optimizer/m0-multivendor-catalog.json"
REAL_RUN = LAYER4 / "results/amd-mi325x-accepted/m0/sglang/olmoe-1b-7b/bf16/chat/capped/run.json"


def prof(name):
    return build_profile(json.loads((CONFIGS / f"{name}.json").read_text()))


class BalanceTests(unittest.TestCase):
    def test_gamma_and_vllm_log(self):
        self.assertAlmostEqual(BAL.gamma([1, 1, 1, 1]), 1.0)
        self.assertAlmostEqual(BAL.gamma([2, 1, 1, 0]), 2.0)
        log = ("INFO EPLB step: 10 for model m: avg_tokens=100.00, max_tokens=135, balancedness=0.7407, steps until the next rearrangement: 5\n"
               "noise\nINFO EPLB step: 11 for model m: avg_tokens=100.00, max_tokens=120, balancedness=0.8333, steps until the next rearrangement: 4\n")
        rows = BAL.parse_vllm_log(log)
        self.assertEqual([r["step"] for r in rows], [10, 11])
        self.assertAlmostEqual(rows[0]["gamma"], 1.35, places=2)

    def test_replication_lowers_gamma(self):
        loads = [100.0] * 4 + [1.0] * 60     # four hot experts, all on rank 0 when placed contiguously
        self.assertAlmostEqual(BAL.gamma(BAL.place_contiguous(loads, 8)), (400 + 4) / (460 / 8), places=6)
        after = BAL.gamma(BAL.place_balanced(loads, 8, 4))
        self.assertLess(after, 1.2)
        sim = BAL.simulate([[loads]], 8, 4)
        self.assertGreater(sim["gamma_contiguous_mean"], 6)
        self.assertLess(sim["gamma_balanced_mean"], 1.2)

    def test_memory_cost_hand_computed(self):
        p = prof("qwen3-30b-a3b")
        # 16 copies x 48 MoE layers x (3*2048*768 params x 2 bytes) / 4 GPUs
        self.assertEqual(BAL.memory_cost_bytes(p, "bf16", 16, 4), 16 * 48 * 3 * 2048 * 768 * 2 // 4)

    def test_recommend_rules(self):
        p = prof("qwen3-30b-a3b")
        self.assertEqual(BAL.recommend(prof("qwen3-8b"), gammas=[2.0], precision="bf16", gpus=4, redundant=8,
                                       kv_budget_bytes=None, kv_required_bytes=None)["status"], "skipped")
        self.assertIn("not persistent", BAL.recommend(p, gammas=[1.3, 1.0, 1.0, 1.0], precision="bf16", gpus=4, redundant=8,
                                                     kv_budget_bytes=None, kv_required_bytes=None)["reason"])
        self.assertIn("KV budget", BAL.recommend(p, gammas=[1.3] * 5, precision="bf16", gpus=4, redundant=8,
                                                 kv_budget_bytes=1e9, kv_required_bytes=0.99e9)["reason"])
        on = BAL.recommend(p, gammas=[1.3] * 5, precision="bf16", gpus=4, redundant=8, kv_budget_bytes=None, kv_required_bytes=None)
        self.assertTrue(on["eplb"])
        blocked = BAL.analyse(p)
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(BAL.analyse(prof("qwen3-8b"))["status"], "skipped")

    def test_analyse_counts(self):
        p = prof("qwen3-30b-a3b")
        counts = {"counts": [[10.0] * 120 + [200.0] * 8]}
        doc = BAL.analyse(p, counts_doc=counts, ep_sizes=(8,), redundant_options=(0, 8))
        self.assertEqual(doc["status"], "done")
        r0 = next(s for s in doc["simulations"] if s["redundant_experts"] == 0)
        r8 = next(s for s in doc["simulations"] if s["redundant_experts"] == 8)
        self.assertGreater(r0["gamma_contiguous_mean"], r8["gamma_balanced_mean"])


BATCH = {"id": "t", "cards": ["nvidia-h100-80gb-hbm3", "amd-mi355x"],
         "engines": {"nvidia": ["vllm", "sglang", "trtllm"], "amd": ["vllm", "sglang", "atom"]},
         "models": [{"repo": "Qwen/Qwen3-30B-A3B", "slug": "qwen3-30b-a3b", "precisions": ["bf16", "nvfp4"]}]}
VERSIONS = {"nvidia": {"vllm": {"version": "0.34.0", "image": "vllm/vllm-openai:v0.34.0", "verified": True},
                       "sglang": {"version": "0.5.23", "image": "lmsysorg/sglang:v0.5.23-cu130", "verified": True},
                       "trtllm": {"version": "1.3.0rc16", "verified": False}},
            "amd": {"vllm": {"version": "0.31.0+rocm723", "verified": True},
                    "sglang": {"version": "0.5.20", "verified": True}}}


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.p = prof("qwen3-30b-a3b")
        self.fit = F.fit_model(self.p, BATCH["cards"], ["bf16", "nvfp4"])
        self.support = {"records": [{"engine": "vllm", "method": "probe", "supported": True},
                                    {"engine": "sglang", "method": "from_source", "supported": True},
                                    {"engine": "atom", "method": "probe", "supported": False, "refusal": "not in ATOM's list"}]}

    def build(self, **kw):
        return CAND.build(profile=self.p, batch=BATCH, model=BATCH["models"][0], fit=self.fit, support=self.support,
                          kernels=None, balance=None, versions=VERSIONS, **kw)

    def test_pruning_reasons(self):
        doc = self.build()
        reasons = [r["reason"] for r in doc["rejected"]]
        self.assertTrue(any("not verified" in r for r in reasons))                       # trtllm
        self.assertTrue(any(r.startswith("unsupported: not in ATOM") for r in reasons))  # atom
        self.assertTrue(any("needs a pre-quantized checkpoint" in r for r in reasons))   # nvfp4 from bf16
        self.assertTrue(any("larger than needed" in r for r in reasons))

    def test_ranking_and_cap(self):
        doc = self.build(cap=3)
        h100 = [c for c in doc["candidates"] if c["card"] == "nvidia-h100-80gb-hbm3"]
        for prec in {c["precision"] for c in h100}:
            self.assertLessEqual(len([c for c in h100 if c["precision"] == prec and not c["wider"]]), 3)
        first = h100[0]
        self.assertEqual((first["gpus"], first["engine"], first["kv_cache_dtype"], first["layout"]), (1, "vllm", "bf16", "single"))
        self.assertTrue(any("per-(card, precision) cap of 3" in r["reason"] for r in doc["rejected"]))
        # wider layouts: native precision, bf16 KV, twice the minimal GPUs, TP and DP, vLLM/SGLang only
        wide = [c for c in h100 if c["wider"]]
        self.assertTrue(wide)
        for c in wide:
            self.assertEqual((c["gpus"], c["precision"], c["kv_cache_dtype"]), (2, "bf16", "bf16"))
            self.assertIn(c["engine"], ("vllm", "sglang"))
        dp = [c for c in wide if c["layout"] == "dp"]
        self.assertTrue(dp and all(c["parallelism"]["dp"] == 2 and c["parallelism"]["tp"] == 1 for c in dp))
        for c in doc["candidates"]:      # execution fields amo/engines.py reads; no parallelism inside engine_kwargs
            self.assertTrue({"version", "vendor", "model", "parallelism", "engine_kwargs"} <= set(c))
            self.assertFalse({"tensor_parallel_size", "tp_size", "data_parallel_size", "dp_size"} & set(c["engine_kwargs"]))
        self.assertEqual([c["id"] for c in doc["candidates"]], list(range(len(doc["candidates"]))))

    def test_kwargs_and_quality_gate(self):
        doc = self.build()
        fp8 = next(c for c in doc["candidates"] if c["kv_cache_dtype"] == "fp8" and c["engine"] == "sglang")
        self.assertEqual(fp8["engine_kwargs"]["kv_cache_dtype"], "fp8_e4m3")
        self.assertTrue(fp8["requires_quality_gate"])
        self.assertIn("support not yet confirmed by a probe in the engine env (seen in a source checkout)", fp8["why_kept"])
        self.assertFalse(fp8["support_confirmed"])
        probed = next(c for c in doc["candidates"] if c["engine"] == "vllm")
        self.assertTrue(probed["support_confirmed"])
        ep = CAND.parallel_kwargs("vllm", {"tp": 4, "ep": 4, "pp": 1, "dp_attention": False, "gpus": 4})
        self.assertEqual(ep, {"tensor_parallel_size": 4, "enable_expert_parallel": True})
        dp = CAND.parallel_kwargs("sglang", {"tp": 1, "ep": 8, "pp": 1, "dp_attention": True, "gpus": 8})
        self.assertEqual(dp, {"tp_size": 8, "dp_size": 8, "enable_dp_attention": True, "ep_size": 8})

    def test_kernel_majority_choice(self):
        kernels = {"results": [{"card": "nvidia-h100-80gb-hbm3", "engine": "vllm", "precision": "bf16", "kv_cache_dtype": "bf16",
                                "tp": 1, "ep": 1, "stacks": [{"stack": "vllm034", "covered": [1, 2], "engine_version_measured": "0.34.0",
                                                               "flags": {"moe_backend": {"value": "triton", "regimes": 4}},
                                                               "varies_by_regime": {"attention_backend": {"FLASH_ATTN": 5, "FLASHINFER": 9}}}]}]}
        doc = CAND.build(profile=self.p, batch=BATCH, model=BATCH["models"][0], fit=self.fit, support=self.support,
                         kernels=kernels, balance=None, versions=VERSIONS)
        c = next(c for c in doc["candidates"] if c["engine"] == "vllm" and c["gpus"] == 1 and c["kv_cache_dtype"] == "bf16"
                 and c["card"].startswith("nvidia"))
        self.assertEqual(c["engine_kwargs"]["moe_backend"], "triton")
        self.assertEqual(c["engine_kwargs"]["attention_backend"], "FLASHINFER")
        self.assertEqual(c["kernel_source"]["alternatives"], {"attention_backend": ["FLASH_ATTN"]})
        self.assertFalse(c["kernel_source"]["version_mismatch"])
        # A stack measured on another engine version is used only as a fallback, and flagged.
        kernels["results"][0]["stacks"][0]["engine_version_measured"] = "0.29.0"
        doc = CAND.build(profile=self.p, batch=BATCH, model=BATCH["models"][0], fit=self.fit, support=self.support,
                         kernels=kernels, balance=None, versions=VERSIONS)
        c = next(c for c in doc["candidates"] if c["engine"] == "vllm" and c["gpus"] == 1 and c["kv_cache_dtype"] == "bf16"
                 and c["card"].startswith("nvidia"))
        self.assertTrue(c["kernel_source"]["version_mismatch"])
        self.assertIn("re-check the winners", c["kernel_source"]["note"])


@unittest.skipUnless(REAL_RUN.exists() and APP_CATALOG.exists(), "layer4-m0 results or the app catalog not on disk")
class EmitTests(unittest.TestCase):
    def _bench(self, d: Path, cid: int, engine="sglang", card="amd-mi325x"):
        tgt = d / "bench" / str(cid) / card / "m0" / engine / "olmoe-1b-7b" / "bf16" / "chat" / "capped"
        tgt.mkdir(parents=True)
        shutil.copy(REAL_RUN, tgt / "run.json")

    def test_real_run_round_trips_to_app_schema(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._bench(d, 0)
            cands = {"candidates": [{"id": 0, "engine": "sglang", "requires_quality_gate": False}]}
            doc = EMIT.emit(d, model_slug="olmoe-1b-7b", candidates=cands, hf={"repo": "allenai/OLMoE-1B-7B-0924-Instruct", "revision": "7f1c" * 10})
            self.assertEqual(doc["refused"], [])
            o = doc["groups"][0]["options"][0]
            self.assertTrue(set(EMIT.REQUIRED_KEYS) <= set(o))
            self.assertTrue(set(o) <= set(EMIT.REQUIRED_KEYS) | set(EMIT.OPTIONAL_KEYS))
            self.assertEqual(set(o["points"][0]), set(EMIT.POINT_KEYS))
            self.assertEqual(o["provenance"]["sha256"], EMIT.sha256(REAL_RUN))
            self.assertEqual(o["vendor"], "amd")
            self.assertEqual(EMIT.app_validate(o, doc["groups"][0]), [])
            self.assertTrue((d / "emit" / "options.json").exists())

    def test_real_app_options_pass_the_mirror_validator(self):
        cat = json.loads(APP_CATALOG.read_text())
        n = 0
        for g in cat["groups"]:
            for o in g["options"]:
                self.assertEqual(EMIT.app_validate(o, g), [], (o["card"], o["engine"], o["arm"]))
                self.assertTrue(set(EMIT.REQUIRED_KEYS) <= set(o))
                n += 1
        self.assertGreater(n, 500)

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._bench(d, 0, engine="sglang")
            self._bench(d, 1, engine="sglang")
            (d / "bench" / "7").mkdir()
            cands = {"candidates": [{"id": 0, "engine": "trtllm", "requires_quality_gate": False},
                                    {"id": 1, "engine": "sglang", "requires_quality_gate": True}]}
            doc = EMIT.emit(d, model_slug="olmoe-1b-7b", candidates=cands)
            reasons = " | ".join(r["reason"] for r in doc["refused"])
            self.assertIn("the app also rejects trtllm", reasons)
            self.assertIn("quality/1.json missing", reasons)
            self.assertIn("no matching candidate", reasons)
            self.assertEqual(doc["options"], 0)
            (d / "quality").mkdir()
            (d / "quality" / "1.json").write_text('{"passed": true}')
            doc = EMIT.emit(d, model_slug="olmoe-1b-7b", candidates=cands)
            self.assertEqual(doc["options"], 1)

    def test_amo_arm_names_map_to_app_arms_and_speculative_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for arm in ("baseline", "speculative"):
                tgt = d / "bench" / "0" / "amd-mi325x" / "m0" / "sglang" / "olmoe-1b-7b" / "bf16" / "chat" / arm
                tgt.mkdir(parents=True)
                shutil.copy(REAL_RUN, tgt / "run.json")
            cands = {"candidates": [{"id": 0, "engine": "sglang", "requires_quality_gate": False}]}
            doc = EMIT.emit(d, model_slug="olmoe-1b-7b", candidates=cands)
            self.assertEqual(doc["options"], 1)
            o = doc["groups"][0]["options"][0]
            self.assertEqual(o["arm"], "default")
            self.assertTrue(o["provenance"]["run"].endswith("chat/baseline/run.json"))
            self.assertEqual([r["arm"] for r in doc["refused"]], ["speculative"])
            self.assertIn("no speculative-decoding arm", doc["refused"][0]["reason"])

    def test_atom_rule(self):
        g = {"model": "qwen3-8b", "precision": "bf16", "workload": "chat"}
        o = {k: None for k in EMIT.REQUIRED_KEYS} | {"model": "qwen3-8b", "precision": "bf16", "workload": "chat",
                                                     "engine": "atom", "arm": "default", "card": "amd-mi355x",
                                                     "launch": "x", "points": [{"request_per_s": 1.0, "output_tok_per_s": 2.0}]}
        self.assertIn("ATOM", " ".join(EMIT.app_validate(o, g)))


if __name__ == "__main__":
    unittest.main()
