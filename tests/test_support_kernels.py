import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from amo import kernels as K
from amo import support as SUP
from amo.paths import sibling_dir
from amo.profile import build_profile
from tests.harness import CONFIGS

LAYER1 = sibling_dir("layer1")


def prof(name):
    return build_profile(json.loads((CONFIGS / f"{name}.json").read_text()))


class ProbeTests(unittest.TestCase):
    def _fake_engine(self, root: Path, archs, quant):
        pkg = root / "fakeeng"
        (pkg / "models").mkdir(parents=True)
        (pkg / "__init__.py").write_text("__version__ = '9.9.9'\n")
        (pkg / "models" / "__init__.py").write_text(textwrap.dedent(f"""
            class _R:
                def get_supported_archs(self):
                    return set({archs!r})
            ModelRegistry = _R()
            QUANTIZATION_METHODS = {quant!r}
        """))

    def test_probe_runs_and_parses(self):
        with tempfile.TemporaryDirectory() as d:
            self._fake_engine(Path(d), ["Qwen3MoeForCausalLM"], ["fp8", "mxfp4"])
            SUP.ENGINE_PROBES["fakeeng"] = {"version": "fakeeng.__version__",
                                            "registry": ["missing.module:X", "fakeeng.models:ModelRegistry.get_supported_archs()"],
                                            "quant": ["fakeeng.models:QUANTIZATION_METHODS"]}
            try:
                cmd = SUP.probe_command("fakeeng", "Qwen3MoeForCausalLM", "fp8_block")
            finally:
                SUP.ENGINE_PROBES.pop("fakeeng")
            r = subprocess.run(["bash", "-c", cmd.replace("python3", sys.executable, 1)], cwd=d, capture_output=True, text=True)
            rec = SUP.parse_probe(r.stdout, r.stderr, r.returncode)
            self.assertIsNone(rec.get("error"), r.stderr)
            self.assertTrue(rec["supported"])
            self.assertEqual(rec["engine_version"], "9.9.9")
            self.assertTrue(any("missing.module" in e for e in rec["errors"]))

    def test_parse_unsupported_and_broken(self):
        line = 'AMO_SUPPORT_JSON ' + json.dumps({"engine": "vllm", "arch": "FancyForCausalLM", "quant_requested": "nvfp4",
                                                     "registry_names": ["A", "B"], "quant_names": ["fp8"], "errors": []})
        rec = SUP.parse_probe(line)
        self.assertFalse(rec["supported"])
        self.assertIn("not in the vllm model registry (2 architectures)", rec["refusal"])
        self.assertFalse(rec["quant_supported"])
        broken = SUP.parse_probe("", "ModuleNotFoundError: No module named 'vllm'", 1)
        self.assertIsNone(broken["supported"])
        self.assertIn("No module named 'vllm'", broken["error"])

    def test_from_source_against_fake_checkouts(self):
        with tempfile.TemporaryDirectory() as d:
            v = Path(d) / "vllm"
            (v / "vllm/model_executor/models").mkdir(parents=True)
            (v / "vllm/model_executor/layers/quantization").mkdir(parents=True)
            (v / "vllm/model_executor/models/registry.py").write_text('X = {\n    "Qwen3ForCausalLM": ("qwen3", "Qwen3ForCausalLM"),\n}\n')
            (v / "vllm/model_executor/layers/quantization/__init__.py").write_text('QuantizationMethods = Literal[\n "fp8",\n "mxfp4",\n]\n')
            s = Path(d) / "sglang"
            (s / "python/sglang/srt/models").mkdir(parents=True)
            (s / "python/sglang/srt/layers/quantization").mkdir(parents=True)
            (s / "python/sglang/srt/models/m.py").write_text("EntryClass = [Qwen3ForCausalLM, Other]\n")
            (s / "python/sglang/srt/layers/quantization/__init__.py").write_text('BASE_QUANTIZATION_METHODS: Dict = {\n    "fp8": X,\n}\n')
            recs = SUP.from_source("Qwen3ForCausalLM", "mxfp4", {"vllm": v, "sglang": s})
            by = {r["engine"]: r for r in recs}
            self.assertTrue(by["vllm"]["supported"] and by["vllm"]["quant_supported"])
            self.assertTrue(by["sglang"]["supported"])
            self.assertFalse(by["sglang"]["quant_supported"])
            self.assertIsNone(by["trtllm"]["supported"])


def _lookup(sigs):
    return {"signatures": sigs, "measured_under": {"packages": {"vllm": "0.34.0"}}}


def _sig(unit, geo, prec, regimes):
    return {"unit": unit, "geometry": geo, "geometry_name": "x", "precision": prec, "regimes": regimes}


def _regime(knob, value, lo=1, hi=64, status="resolved"):
    sel = {"knob": knob, "value": value} if knob else None
    return {"work_axis": "M", "work_size_min_measured": lo, "work_size_max_measured": hi, "conditions": {},
            "entry": {"status": status, "best": {"backend": f"b_{value}", "selector": sel}}}


class KernelTests(unittest.TestCase):
    def test_geometries_qwen3_30b_tp2_and_ep(self):
        p = prof("qwen3-30b-a3b")
        g = {(x["unit"], x["name"]): x["geometry"] for x in K.geometries(p, "q30", tp=2)}
        self.assertEqual(g[("gemm", "q30.qkv.tp2")], {"N": (16 + 2 * 2) * 128, "K": 2048})
        self.assertEqual(g[("moe", "q30.moe.tp2")], {"experts": 128, "top_k": 8, "N": 384, "K": 2048})
        self.assertEqual(g[("decode_attention", "q30.attn.tp2")], {"q_heads": 16, "kv_heads": 2, "head_dim": 128, "page_size": 16})
        ep = {x["unit"]: x["geometry"] for x in K.geometries(p, "q30", tp=4, ep=4) if x["unit"] == "moe"}
        self.assertEqual(ep["moe"], {"experts": 32, "top_k": 8, "N": 768, "K": 2048})

    def test_geometries_mla(self):
        p = prof("deepseek-v3-2")
        geos = K.geometries(p, "ds", tp=8)
        mla = next(x for x in geos if x["unit"] == "mla_decode")["geometry"]
        self.assertEqual(mla["q_heads"], 16)
        self.assertEqual(mla["q_lora_rank"], 1536)
        self.assertTrue(any(x["unit"] == "dsa_sparse_mla" and x["geometry"] is None for x in geos))

    def test_coverage_flags_and_unmapped(self):
        p = prof("qwen3-8b")
        need = K.geometries(p, "q8", tp=1)
        qkv = next(x for x in need if x["name"] == "q8.qkv.tp1")["geometry"]
        attn = next(x for x in need if x["unit"] == "decode_attention")["geometry"]
        lk = _lookup([
            _sig("gemm", qkv, {"weights": "bf16", "activations": "bf16", "scheme": "none"},
                 [_regime("linear_backend", "cutlass"), _regime("linear_backend", "cutlass", 128, 4096)]),
            _sig("decode_attention", {**attn, "page_size": 32}, {"weights": "bf16", "activations": "bf16", "scheme": "none"},
                 [_regime("attention_backend", "FLASH_ATTN"), _regime("attention_backend", "FLASHINFER", 128, 512),
                  _regime("fp8_gemm_backend", "x"), _regime(None, "none")]),
        ])
        cov = K.coverage(need, lk, "bf16", "bf16", None)
        self.assertEqual({c["unit"] for c in cov["covered"]}, {"gemm", "decode_attention"})
        self.assertTrue(any(m["unit"] == "prefill_attention" and m["reason"] == "geometry not measured" for m in cov["missing"]))
        fl = K.winners_to_flags(cov["covered"], "vllm", {"vllm": {"linear_backend", "attention_backend"}})
        self.assertEqual(fl["flags"], {"linear_backend": {"value": "cutlass", "regimes": 2}})
        self.assertEqual(fl["varies_by_regime"], {"attention_backend": {"FLASH_ATTN": 1, "FLASHINFER": 1}})
        reasons = sorted(n["reason"][:20] for n in fl["no_engine_flag"])
        self.assertEqual(reasons, ["no_engine_flag: the ", "winner has no engine"])

    def test_precision_mismatch_reported(self):
        p = prof("qwen3-8b")
        need = [x for x in K.geometries(p, "q8") if x["name"] == "q8.o.tp1"]
        lk = _lookup([_sig("gemm", need[0]["geometry"], {"weights": "fp8_e4m3", "activations": "bf16", "scheme": "per_tensor"}, [])])
        cov = K.coverage(need, lk, "bf16", "bf16", None)
        self.assertEqual(cov["missing"][0]["reason"], "geometry measured at other precisions only")
        cov8 = K.coverage(need, lk, "fp8", "bf16", None)
        self.assertEqual(len(cov8["covered"]), 1)
        cov8b = K.coverage(need, lk, "fp8", "bf16", "fp8_block")   # block checkpoints only match block cells
        self.assertEqual(len(cov8b["missing"]), 1)

    def test_sweep_files_use_layer1_format(self):
        p = prof("qwen3-8b")
        miss = [dict(x, reason="geometry not measured") for x in K.geometries(p, "q8")]
        with tempfile.TemporaryDirectory() as d:
            cfgs = K.sweep_configs(miss, root=Path(d))   # no templates there: minimal fallback
            self.assertEqual(set(cfgs), {"gemm.json", "decode_attention.json", "prefill_attention.json"})
            self.assertEqual(cfgs["gemm.json"]["unit"], "gemm")
            self.assertEqual(len(cfgs["gemm.json"]["geometries"]), 5)

    def test_app_knobs_parsed_from_ts(self):
        with tempfile.TemporaryDirectory() as d:
            ts = Path(d) / "s.ts"
            ts.write_text('const VLLM: Record<string, Flag> = {\n  moe_backend: { name: "--moe-backend" },\n};\n'
                          'const SGLANG: Record<string, Flag> = {\n  attention_backend: { name: "x" },\n};\n')
            self.assertEqual(K.app_knobs(ts), {"vllm": {"moe_backend"}, "sglang": {"attention_backend"}})

    @unittest.skipUnless((LAYER1 / "results/nvidia-b200/sglang/lookup.json").exists(), "layer1 results not on disk")
    def test_real_layer1_b200(self):
        p = prof("qwen3-30b-a3b")
        r = K.analyse(p, "qwen3-30b-a3b", "nvidia-b200", "sglang", "bf16", "bf16", 1)
        s = r["stacks"][0]
        self.assertEqual([m["unit"] for m in s["missing"]], ["gemm"])        # only lm_head is unmeasured
        self.assertEqual(s["flags"]["moe_runner_backend"]["value"], "triton")


if __name__ == "__main__":
    unittest.main()
