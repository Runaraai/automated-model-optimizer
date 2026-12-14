"""Block-hybrid (NemotronH: Mamba-2 / attention / latent MoE) profiles, exact counts from safetensors headers,
and fit with Mamba state. Fixtures are the real config.json and collapsed safetensors headers of
nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4@02462641 and Qwen/Qwen4-35B-A3B@c93e56b8."""
import json
import unittest

from amo import fit as F
from amo import kernels as K
from amo.profile import attach_tensors, build_profile, collapse, tensor_group, tensor_inventory
from tests.harness import CONFIGS, TempRuns, run

GiB = 1024 ** 3
NEMO, QWEN4 = "nemotron-3-ultra-nvfp4", "qwen4-35b-a3b"
NEMO_SHA = "02462641f13d3af838b904f48195b9bb8a1e4ebc"
INDEX_TOTAL_SIZE = 352_284_061_280      # model.safetensors.index.json metadata.total_size at NEMO_SHA


def load(name):
    return json.loads((CONFIGS / f"{name}.json").read_text())


def prof(name, tensors=False, **kw):
    p = build_profile(load(name), **kw)
    if tensors:
        attach_tensors(p, load(f"{name}.tensors")["patterns"], "fixture")
    return p


class NemotronHProfile(unittest.TestCase):
    def test_blocks_and_attention_kind(self):
        p = prof(NEMO)
        self.assertEqual(p["family"], "nemotron_h")
        self.assertTrue(p["class_known"])
        self.assertEqual(p["num_layers"], 108)
        self.assertEqual(p["block_types"], {"mamba": 48, "attention": 12, "mlp": 0, "moe": 48})
        a = p["attention"]
        self.assertEqual(a["kind"], "hybrid_mamba_gqa")
        self.assertEqual((a["q_heads"], a["kv_heads"], a["head_dim"], a["kv_layers"]), (64, 2, 128, 12))
        self.assertEqual(a["layer_ids"]["attention"], [7, 14, 23, 32, 39, 48, 57, 64, 73, 82, 89, 98])
        self.assertEqual(a["layer_ids"]["mamba"][:3], [0, 2, 4])
        m = a["mamba"]
        self.assertEqual((m["num_heads"], m["head_dim"], m["d_inner"], m["n_groups"], m["state_size"], m["conv_dim"]),
                         (256, 64, 16384, 8, 128, 18432))
        self.assertEqual(p["layer_types"], {"full": 12, "sliding": 0, "linear": 0, "mamba": 48})

    def test_hand_count(self):
        p = prof(NEMO)
        g = p["params"]["groups"]
        H = 8192
        mamba = H * (2 * 16384 + 2 * 8 * 128 + 256) + 4 * 18432 + 18432 + 3 * 256 + 16384 + 16384 * H
        self.assertEqual(g["mamba"], 48 * mamba)
        self.assertEqual(g["attention"], 12 * (H * 64 * 128 + 2 * H * 2 * 128 + 64 * 128 * H))
        self.assertEqual(g["experts"], 48 * 512 * 2 * 2048 * 5120)        # relu2: up + down, in the 2048 latent
        self.assertEqual(g["shared_experts"], 48 * 2 * H * 10240)
        self.assertEqual(g["moe_latent_proj"], 48 * 2 * H * 2048)
        self.assertEqual(g["router"], 48 * H * 512)
        self.assertEqual(g["dense_ffn"], 0)
        self.assertEqual(p["params"]["total"], 549_308_076_032)           # published 550B
        self.assertAlmostEqual(p["params"]["active"] / 1e9, 56.06, places=2)  # published A55B
        self.assertEqual(p["params"]["mtp"], 2 * H * H + 12 * 0 + (H * 64 * 128 + 2 * H * 2 * 128 + 64 * 128 * H)
                         + 512 * 2 * 2048 * 5120 + 2 * H * 10240 + H * 512 + 2 * H * 2048)
        self.assertEqual(p["mtp_layers_excluded"], 1)
        moe = p["moe"]
        self.assertEqual((moe["num_experts"], moe["experts_per_token"], moe["shared_experts"], moe["moe_layers"],
                          moe["dense_layers"], moe["latent_size"], moe["ffn_matrices"]), (512, 22, 1, 48, 0, 2048, 2))

    def test_mixed_precision_map_and_checkpoint_check(self):
        p = prof(NEMO, safetensors_total_bytes=INDEX_TOTAL_SIZE)
        q = p["quantization"]
        self.assertEqual(q["format"], "nvfp4")
        self.assertEqual(q["group_formats"], {"experts": "nvfp4", "mamba": "fp8", "shared_experts": "fp8"})
        self.assertEqual(q["kv_cache"], "fp8")
        cc = p["checkpoint_check"]
        self.assertLess(abs(cc["difference_pct"]), 0.2)                   # MTP (bf16) included in the expectation

    def test_exact_counts_from_headers(self):
        p = prof(NEMO, tensors=True)
        ck = p["params"]["checkpoint"]
        self.assertEqual(ck["bytes_text"] + ck["bytes_mtp"], INDEX_TOTAL_SIZE)   # headers agree with the index
        self.assertEqual(ck["bytes_mtp"], 22_431_221_760)
        self.assertEqual(ck["groups"]["experts"]["params"], p["params"]["groups"]["experts"])
        self.assertEqual(ck["groups"]["mamba"]["params"], p["params"]["groups"]["mamba"])
        # nvfp4 = 0.5625 B/param, plus fp32 weight_scale_2 and input_scale scalars on up and down of every expert
        self.assertEqual(ck["groups"]["experts"]["bytes"], int(p["params"]["groups"]["experts"] * 0.5625) + 48 * 512 * 4 * 4)
        self.assertEqual(ck["groups_not_in_geometry"], {})
        self.assertEqual(ck["groups_differing_from_geometry_gt_1pct"], {})
        self.assertLess(abs(ck["total"] - p["params"]["total"]), 2_000_000)       # norms only

    def test_hybrid_override_pattern(self):
        cfg = {"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", "hidden_size": 64,
               "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 100,
               "intermediate_size": 128, "mlp_hidden_act": "relu2", "hybrid_override_pattern": "M-M*-",
               "mamba_num_heads": 8, "mamba_head_dim": 16, "n_groups": 1, "ssm_state_size": 16, "conv_kernel": 4,
               "tie_word_embeddings": True}
        p = build_profile(cfg)
        self.assertEqual(p["block_types"], {"mamba": 2, "attention": 1, "mlp": 2, "moe": 0})
        self.assertFalse(p["is_moe"])
        self.assertEqual(p["params"]["groups"]["dense_ffn"], 2 * 2 * 64 * 128)
        self.assertEqual(p["params"]["groups"]["lm_head"], 0)
        bad = build_profile({**cfg, "hybrid_override_pattern": "M?*"})
        self.assertFalse(bad["class_known"])
        self.assertIn("block type unknown:?", bad["unknown_fields"])


class NemotronHFit(unittest.TestCase):
    def setUp(self):
        self.p = prof(NEMO, tensors=True, safetensors_total_bytes=INDEX_TOTAL_SIZE)

    def test_kv_and_mamba_state(self):
        kv = F.kv_bytes(self.p, "fp8")
        self.assertEqual(kv["per_token"], 12 * 2 * 2 * 128 * 1)
        self.assertEqual(kv["per_sequence"], 48 * (256 * 64 * 128 * 4 + 3 * 18432 * 2))

    def test_weights_exclude_mtp_and_come_from_headers(self):
        w, src, mtp = F.served_weights(self.p, "nvfp4")
        self.assertIn("safetensors headers", src)
        self.assertEqual(w["total"], INDEX_TOTAL_SIZE - 22_431_221_760)
        self.assertEqual(mtp, 22_431_221_760)
        # Without headers: the per-group formats from quantized_layers land within 0.2% of the real bytes.
        p = prof(NEMO)
        wf = F.weight_bytes(p, "nvfp4")
        self.assertLess(abs(wf["total"] - w["total"]) / w["total"], 0.002)
        self.assertEqual(wf["mtp_excluded"], p["params"]["mtp"] * 2)

    def test_rtx_pro_6000_and_b200(self):
        r = F.fit_card(self.p, "nvidia-rtx-pro-6000-blackwell-server-edition", "nvfp4", "fp8")
        self.assertEqual(r["min_gpus"], 4)
        tp4 = next(c for c in r["configs"] if c["layout"] == "tp" and c["gpus"] == 4)
        self.assertGreater(tp4["kv_budget_per_gpu_gib"], 3)
        self.assertEqual(tp4["max_context"], 262144)
        self.assertIn(("dp_attention+ep", 4), {(c["layout"], c["gpus"]) for c in r["rejected"]})
        b = F.fit_card(self.p, "nvidia-b200", "nvfp4", "fp8")
        self.assertEqual(b["min_gpus"], 2)
        b4 = next(c for c in b["configs"] if c["layout"] == "tp" and c["gpus"] == 4)
        self.assertGreater(b4["kv_budget_per_gpu_gib"], 70)

    def test_tp_checks_mamba_heads_and_groups(self):
        p = dict(self.p, attention=dict(self.p["attention"], mamba=dict(self.p["attention"]["mamba"], n_groups=3)))
        sets = F._parallel_sets(p, 2, "nvfp4")
        self.assertNotIn("tp", {s["layout"] for s in sets})

    def test_kernel_geometry_uses_latent(self):
        geo = K.geometries(self.p, "n", tp=4)
        moe = next(x for x in geo if x["unit"] == "moe")
        self.assertEqual(moe["geometry"]["K"], 2048)
        names = {x["name"] for x in geo}
        self.assertIn("n.mamba.in_proj.tp4", names)


class Qwen4Profile(unittest.TestCase):
    def test_geometry_vs_headers(self):
        p = prof(QWEN4, tensors=True)
        self.assertEqual(p["attention"]["kind"], "hybrid_linear_gqa")
        self.assertTrue(p["attention"]["output_gate"])                  # output_gate_type: sigmoid
        self.assertIn("ngram_vocab_size_base", p["unknown_fields"])
        ck = p["params"]["checkpoint"]
        self.assertEqual(ck["total"] + ck["mtp"] + ck["vision"], 56_823_261_808)
        self.assertAlmostEqual(ck["groups"]["per_layer_embedding"]["params"] / 1e9, 20.48, places=2)
        self.assertAlmostEqual(ck["vision"] / 1e9, 0.447, places=3)
        self.assertAlmostEqual(ck["active"] / 1e9, 3.83, places=2)          # n-gram tables are lookups, not active
        self.assertAlmostEqual(ck["groups"]["attention"]["params"], p["params"]["groups"]["attention"], delta=5120)  # q/k norms
        self.assertIn("per_layer_embedding", ck["groups_not_in_geometry"])
        w, src, mtp = F.served_weights(p, "bf16")
        self.assertEqual(w["total"], ck["bytes_text"] + ck["bytes_vision"])
        self.assertEqual(mtp, ck["bytes_mtp"])


class TensorNames(unittest.TestCase):
    def test_groups(self):
        cases = {
            "backbone.layers.N.mixer.conv1d.weight": "mamba", "backbone.layers.N.mixer.D": "mamba",
            "backbone.layers.N.mixer.experts.N.up_proj.weight": "experts",
            "backbone.layers.N.mixer.shared_experts.up_proj.weight": "shared_experts",
            "backbone.layers.N.mixer.gate.e_score_correction_bias": "router",
            "backbone.layers.N.mixer.fc1_latent_proj.weight": "moe_latent_proj",
            "model.layers.N.mlp.shared_expert_gate.weight": "shared_experts",
            "model.layers.N.mlp.gate_proj.weight": "dense_ffn", "model.layers.N.mlp.gate.weight": "router",
            "model.language_model.layers.N.linear_attn.in_proj_qkv.weight": "linear_attention",
            "mtp.layers.N.mixer.q_proj.weight": "mtp", "model.visual.blocks.N.attn.qkv.weight": "vision",
            "backbone.embeddings.weight": "embed", "lm_head.weight": "lm_head",
        }
        for n, g in cases.items():
            self.assertEqual(tensor_group(n), g, n)
        self.assertEqual(collapse("a.layers.12.mixer.conv1d.weight"), "a.layers.N.mixer.conv1d.weight")
        self.assertEqual(collapse("x.ngram_embedding.shard_7.weight"), "x.ngram_embedding.shard_N.weight")
        self.assertEqual(collapse("e.experts.3.up_proj.weight_scale_2"), "e.experts.N.up_proj.weight_scale_2")

    def test_packed_fp4_and_scales(self):
        pats = {"m.layers.N.mixer.experts.N.up_proj.weight": {"count": 1, "elements": 10, "bytes": 10, "dtypes": ["U8"]},
                "m.layers.N.mixer.experts.N.up_proj.weight_scale": {"count": 1, "elements": 2, "bytes": 2, "dtypes": ["F8_E4M3"]}}
        inv = tensor_inventory(pats, "nvfp4")
        self.assertEqual(inv["groups"]["experts"], {"params": 20, "bytes": 12})


class CliChain(unittest.TestCase):
    def test_intake_reuses_tensors_json_and_fit(self):
        yaml = (f"id: nh-test\nmodels:\n  - repo: nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4\n    revision: {NEMO_SHA}\n"
                "    precisions: [nvfp4]\ncards: [nvidia-rtx-pro-6000-blackwell-server-edition, nvidia-b200]\n"
                "engines: {nvidia: [vllm]}\nworkloads: [chat]\nbudget: {usd_total: 10, usd_per_model: 10, gpu_hours_per_model: 1}\n"
                "hosts: [\"rent:nvidia-b200\"]\n")
        with TempRuns() as tmp:
            bf = tmp / "b.yaml"
            bf.write_text(yaml)
            run("batch", "init", str(bf))
            slug = "nvidia-nemotron-3-ultra-550b-a55b-nvfp4"
            d = tmp / "nh-test" / slug
            repo = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"
            (d / "hf.json").write_text(json.dumps({"repo": repo, "revision": NEMO_SHA, "status": "ok", "config": load(NEMO),
                                                   "safetensors_total_bytes": 352_308_689_576}))
            (d / "tensors.json").write_text(json.dumps(load(f"{NEMO}.tensors")))
            rc, out = run("--batch", "nh-test", "intake", slug)
            self.assertIn("hybrid_mamba_gqa MoE total 549.31B active 56.06B class_known=True", out)
            self.assertIn("safetensors headers: text 549.31B", out)
            rc, out = run("--batch", "nh-test", "fit", slug)
            self.assertIn("nvidia-rtx-pro-6000-blackwell-server-edition nvfp4 kv=fp8: min 4 GPU(s)", out)
            self.assertIn("nvidia-b200 nvfp4 kv=fp8: min 2 GPU(s)", out)


if __name__ == "__main__":
    unittest.main()
