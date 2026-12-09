"""Per-precision checkpoints (batch `models[].checkpoints`): batch validation, per-precision hf files in the
owning model's folder, profile.checkpoints, fit on real bytes, candidates served from the dedicated repo."""
import json
import unittest
from pathlib import Path

from amo import batch as B
from tests.harness import CONFIGS, TempRuns, run

BATCH_YAML = """
id: ck-test
models:
  - repo: Qwen/Qwen3-8B
    precisions: [bf16]
    checkpoints:
      fp8: {repo: Qwen/Qwen3-8B-FP8}
cards: [nvidia-h100-80gb-hbm3]
engines: {nvidia: [vllm, sglang, trtllm]}
workloads: [chat]
budget: {usd_total: 10, usd_per_model: 10, gpu_hours_per_model: 1}
hosts: ["rent:nvidia-h100-80gb-hbm3"]
"""
SHA_MAIN, SHA_FP8 = "a" * 40, "b" * 40


class CheckpointTests(unittest.TestCase):
    def test_validation(self):
        b = B.validate(__import__("yaml").safe_load(BATCH_YAML))
        self.assertEqual(b["models"][0]["precisions"], ["bf16", "fp8"])   # naming a checkpoint asks for its precision
        bad = __import__("yaml").safe_load(BATCH_YAML.replace("fp8: {repo: Qwen/Qwen3-8B-FP8}", "fp9: {repo: x}"))
        with self.assertRaisesRegex(B.BatchError, "unknown precision"):
            B.validate(bad)

    def test_chain_uses_the_dedicated_checkpoint(self):
        cfg = json.loads((CONFIGS / "qwen3-8b.json").read_text())
        cfg8 = dict(cfg, quantization_config={"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128],
                                              "activation_scheme": "dynamic"})
        with TempRuns() as tmp:
            bf = tmp / "b.yaml"
            bf.write_text(BATCH_YAML)
            run("batch", "init", str(bf))
            d = tmp / "ck-test" / "qwen3-8b"
            self.assertEqual(B.owner_of_repo("ck-test", "Qwen/Qwen3-8B-FP8"), ("qwen3-8b", "fp8"))
            self.assertEqual(B.owner_of_repo("ck-test", "Qwen/Qwen3-8B"), ("qwen3-8b", None))
            (d / "hf.json").write_text(json.dumps({"repo": "Qwen/Qwen3-8B", "revision": SHA_MAIN, "status": "ok",
                                                   "config": cfg, "safetensors_total_bytes": 16_400_000_000}))
            (d / "hf-fp8.json").write_text(json.dumps({"repo": "Qwen/Qwen3-8B-FP8", "revision": SHA_FP8, "status": "ok",
                                                       "config": cfg8, "safetensors_total_bytes": 9_000_000_000}))
            run("--batch", "ck-test", "intake", "qwen3-8b")
            prof = json.loads((d / "profile.json").read_text())
            self.assertEqual(prof["checkpoints"]["fp8"]["revision"], SHA_FP8)
            self.assertEqual(prof["checkpoints"]["fp8"]["native_precision"], "fp8")
            self.assertTrue(prof["checkpoints"]["bf16"]["main"])
            run("--batch", "ck-test", "fit", "qwen3-8b")
            fit = json.loads((d / "fit.json").read_text())
            f8 = next(r for r in fit["results"] if r["precision"] == "fp8" and r["kv_cache_dtype"] == "bf16")
            self.assertAlmostEqual(f8["weights_total_gib"], 9_000_000_000 / 2**30, delta=0.02)
            self.assertIn("Qwen/Qwen3-8B-FP8", f8["weights_source"])
            (d / "support.json").write_text(json.dumps({"records": [{"engine": e, "method": "probe", "supported": True}
                                                                    for e in ("vllm", "sglang", "trtllm")]}))
            run("--batch", "ck-test", "candidates", "qwen3-8b")
            c = json.loads((d / "candidates.json").read_text())["candidates"]
            fp8 = [x for x in c if x["precision"] == "fp8"]
            self.assertEqual({x["engine"] for x in fp8}, {"vllm", "sglang", "trtllm"})  # trtllm too: no load-time quantization
            for x in fp8:
                self.assertEqual(x["model"], {"repo": "Qwen/Qwen3-8B-FP8", "revision": SHA_FP8})
                self.assertNotIn("quantization", x["engine_kwargs"])
                self.assertEqual(x["checkpoint"], "dedicated")
            for x in c:
                if x["precision"] == "bf16":
                    self.assertEqual(x["model"]["repo"], "Qwen/Qwen3-8B")


if __name__ == "__main__":
    unittest.main()
