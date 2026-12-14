import json
import os
import unittest
from pathlib import Path

from amo.paths import sibling_dir
from tests.harness import CONFIGS, TempRuns, run

EXAMPLE = Path(__file__).resolve().parent.parent / "batches" / "example.yaml"


class EndToEnd(unittest.TestCase):
    def test_analysis_chain_through_the_cli(self):
        with TempRuns() as tmp:
            B, M = "example-2026-12", "qwen3-30b-a3b"
            run("batch", "init", str(EXAMPLE))
            run("--batch", B, "intake", M, "--config", str(CONFIGS / "qwen3-30b-a3b.json"))
            run("--batch", B, "fit", M)
            src = sibling_dir("vllm") / "vllm/model_executor/models/registry.py"
            if src.exists():
                run("--batch", B, "support", M, "--from-source")
            else:
                (tmp / B / M / "support.json").write_text(json.dumps({"records": [
                    {"engine": e, "method": "from_source", "supported": True} for e in ("vllm", "sglang")]}))
            run("--batch", B, "kernels", M)
            rc, out = run("--batch", B, "balance", M)
            self.assertIn("blocked", out)
            rc, out = run("--batch", B, "candidates", M)
            c = json.loads((tmp / B / M / "candidates.json").read_text())
            precs = {x["precision"] for x in c["candidates"] if x["card"] == "nvidia-h100-80gb-hbm3"}
            self.assertEqual(precs, {"bf16", "fp8"})                 # fp8 survives the cap
            # AMD pins have no verified container image yet (config/versions.yaml: needs: find image),
            # so every AMD engine is rejected with that reason instead of producing a candidate.
            amd = [x for x in c["rejected"] if x.get("card") == "amd-mi355x"]
            self.assertTrue(amd and all("not verified" in x["reason"] for x in amd))
            self.assertFalse([x for x in c["candidates"] if x["card"] == "amd-mi355x"])
            self.assertTrue(all(x["gpus"] == 1 for x in c["candidates"] if not x["wider"]))
            self.assertTrue(all(x["gpus"] == 2 for x in c["candidates"] if x["wider"]))
            fp8w = next(x for x in c["candidates"] if x["precision"] == "fp8")
            self.assertEqual(fp8w["engine_kwargs"].get("quantization"), "fp8")
            self.assertTrue(fp8w["requires_quality_gate"])
            k = json.loads((tmp / B / M / "kernels.json").read_text())
            self.assertTrue(k["sweep_files"])     # H100 and MI355X have no Layer 1 results yet


if __name__ == "__main__":
    unittest.main()
