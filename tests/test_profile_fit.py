import json
import unittest

from onboard import fit as F
from onboard.profile import build_profile
from tests.harness import CONFIGS, TempRuns, run

from onboard.cards import load_cards

GiB = 1024 ** 3


def prof(name, **kw):
    return build_profile(json.loads((CONFIGS / f"{name}.json").read_text()), **kw)


class ProfileTests(unittest.TestCase):
    def test_qwen3_8b_dense_hand_count(self):
        p = prof("qwen3-8b")
        g = p["params"]["groups"]
        self.assertEqual(g["embed"], 151936 * 4096)
        self.assertEqual(g["attention"], 36 * (4096 * 32 * 128 + 2 * 4096 * 8 * 128 + 32 * 128 * 4096))
        self.assertEqual(g["dense_ffn"], 36 * 3 * 4096 * 12288)
        self.assertEqual(p["params"]["total"], 8_190_427_136)  # published: 8.2B
        self.assertEqual(p["attention"]["kind"], "gqa")
        self.assertFalse(p["is_moe"])

    def test_qwen3_30b_a3b_moe_hand_count(self):
        p = prof("qwen3-30b-a3b")
        m = p["moe"]
        self.assertEqual((m["num_experts"], m["experts_per_token"], m["moe_layers"]), (128, 8, 48))
        self.assertEqual(p["params"]["groups"]["experts"], 48 * 128 * 3 * 2048 * 768)
        self.assertAlmostEqual(p["params"]["total"] / 1e9, 30.53, places=2)   # published 30.5B
        self.assertAlmostEqual(p["params"]["active"] / 1e9, 3.35, places=2)   # published 3.3B

    def test_deepseek_v32_mla_dsa_and_checkpoint_check(self):
        idx = json.loads((CONFIGS / "deepseek-v3-2.index.json").read_text())
        p = prof("deepseek-v3-2", safetensors_total_bytes=idx["metadata"]["total_size"])
        self.assertEqual(p["attention"]["kind"], "mla_dsa")
        self.assertEqual(p["moe"]["first_dense_layers"], 3)
        self.assertEqual(p["moe"]["moe_layers"], 58)
        self.assertAlmostEqual(p["params"]["total"] / 1e9, 671.9, delta=1.0)   # published 671B (+14B MTP excluded)
        self.assertEqual(p["quantization"]["format"], "fp8_block")
        # Real finding: this repo's index declares total_size 1.37e12 bytes (~2 bytes/param) although
        # config.json says fp8. The cross-check reports the gap instead of hiding it.
        cc = p["checkpoint_check"]
        self.assertEqual(cc["actual_bytes"], 1370793842752)
        self.assertGreater(cc["difference_pct"], 90)

    def test_gpt_oss_sliding_and_mxfp4(self):
        p = prof("gpt-oss-120b")
        self.assertEqual(p["attention"]["sliding_layers"], 18)
        self.assertEqual(p["attention"]["sliding_window"], 128)
        self.assertEqual(p["quantization"]["format"], "mxfp4")
        self.assertAlmostEqual(p["params"]["total"] / 1e9, 116.8, delta=0.5)   # published 117B

    def test_hybrid_linear(self):
        p = prof("qwen3-next-80b-a3b")
        self.assertEqual(p["attention"]["kind"], "hybrid_linear_gqa")
        self.assertEqual(p["layer_types"], {"full": 12, "sliding": 0, "linear": 36})
        self.assertAlmostEqual(p["params"]["total"] / 1e9, 79.6, delta=1.0)    # published 80B
        q = prof("qwen3-5-9b")
        self.assertTrue(q["multimodal"])
        self.assertTrue(any("vision" in n for n in q["notes"]))
        self.assertTrue(q["attention"].get("output_gate"))

    def test_glm_moe(self):
        p = prof("glm-4-5")
        self.assertEqual(p["moe"]["moe_layers"], 89)
        self.assertAlmostEqual(p["params"]["total"] / 1e9, 352.8, delta=1.0)   # published 355B incl. MTP

    def test_unknown_architecture_does_not_crash(self):
        p = prof("unknown-arch")
        self.assertFalse(p["class_known"])
        self.assertIsNone(p["params"])
        self.assertTrue(p["notes"])


class FitTests(unittest.TestCase):
    def test_qwen3_8b_on_h100_hand_computed(self):
        p = prof("qwen3-8b")
        r = F.fit_card(p, "nvidia-h100-80gb-hbm3", "bf16", "bf16")
        self.assertEqual(r["kv_bytes_per_token"], 36 * 2 * 8 * 128 * 2)  # 147456
        single = r["configs"][0]
        self.assertEqual(single["layout"], "single")
        mem = load_cards()["nvidia-h100-80gb-hbm3"]["memory_bytes"]   # 85,520,809,984 B (79.6 GiB) from config/cards.yaml
        usable = mem * 0.90
        workspace = 3 * GiB + 0.02 * mem
        budget = usable - 8_190_427_136 * 2 - workspace
        self.assertEqual(single["kv_tokens_per_gpu"], int(budget / 147456))
        self.assertEqual(single["max_context"], 40960)          # capped by max_position_embeddings
        self.assertEqual(r["min_gpus"], 1)

    def test_qwen3_30b_a3b_fp8_and_kv(self):
        p = prof("qwen3-30b-a3b")
        w = F.weight_bytes(p, "fp8")
        g = p["params"]["groups"]
        expected = int(g["embed"] * 2) + int(g["lm_head"] * 2) + int(g["router"] * 2) + \
            sum(int(g[k] * (1 + 4 / 16384)) for k in ("attention", "experts"))
        self.assertEqual(w["total"], expected)
        kv = F.kv_bytes(p, "fp8")
        self.assertEqual(kv["per_token"], 48 * 2 * 4 * 128 * 1)
        r = F.fit_card(p, "nvidia-h100-80gb-hbm3", "bf16")
        layouts = {(c["layout"], c["gpus"]) for c in r["configs"]}
        self.assertIn(("tp+ep", 4), layouts)
        self.assertIn(("dp_attention+ep", 8), layouts)
        # 4 KV heads: TP8 replicates them (8 % 4 == 0), so it is allowed.
        self.assertIn(("tp", 8), layouts)

    def test_mla_kv_and_does_not_fit(self):
        p = prof("deepseek-v3-2")
        kv = F.kv_bytes(p, "bf16")
        self.assertEqual(kv["per_token"], 61 * ((512 + 64) * 2 + 128 + 4))
        r = F.fit_card(p, "nvidia-h100-80gb-hbm3", "fp8")
        self.assertFalse(r["fits"])
        self.assertIn("more than one node", r["reason"])
        self.assertTrue(F.fit_card(p, "nvidia-b200", "fp8")["fits"])

    def test_four_bit_keeps_attention_bf16(self):
        p = prof("gpt-oss-120b")
        w = F.weight_bytes(p, "mxfp4")
        g = p["params"]["groups"]
        self.assertEqual(w["attention"], int(g["attention"] * 2))
        self.assertEqual(w["experts"], int(g["experts"] * 0.53125))

    def test_linear_state_per_sequence(self):
        p = prof("qwen3-next-80b-a3b")
        kv = F.kv_bytes(p, "bf16")
        per_layer = 32 * 128 * 128 * 4 + 3 * (2 * 16 * 128 + 32 * 128) * 2
        self.assertEqual(kv["per_sequence"], 36 * per_layer)
        self.assertEqual(kv["per_token"], 12 * 2 * 2 * 256 * 2)

    def test_cli_intake_and_fit(self):
        with TempRuns():
            run("batch", "init", str(CONFIGS.parent.parent.parent / "batches" / "example.yaml"))
            rc, out = run("--batch", "example-2026-12", "intake", "qwen3-8b", "--config", str(CONFIGS / "qwen3-8b.json"))
            self.assertIn("total 8.19B", out)
            rc, out = run("--batch", "example-2026-12", "fit", "qwen3-8b")
            self.assertIn("nvidia-h100-80gb-hbm3 bf16 kv=bf16: min 1 GPU(s)", out)
            self.assertIn("amd-mi355x bf16 kv=fp8: min 1 GPU(s)", out)


if __name__ == "__main__":
    unittest.main()
