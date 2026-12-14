import json
import multiprocessing as mp
import os
import unittest
from pathlib import Path

import yaml

from amo import batch as B
from amo import state as S
from tests.harness import TempRuns, run

EXAMPLE = Path(__file__).resolve().parent.parent / "batches" / "example.yaml"


def _write_batch(tmp: Path, **over) -> Path:
    b = yaml.safe_load(EXAMPLE.read_text())
    b.update(over)
    p = tmp / "b.yaml"
    p.write_text(yaml.safe_dump(b))
    return p


def _bump(args):
    runs, n = args
    os.environ["AMO_RUNS"] = runs
    for i in range(n):
        S.set_stage("example-2026-12", "qwen3-8b", "resolve", "running" if i % 2 else "pending", by=f"p{os.getpid()}")


class BatchTests(unittest.TestCase):
    def test_example_is_valid(self):
        b = B.load_batch(EXAMPLE)
        self.assertEqual([m["slug"] for m in b["models"]], ["qwen3-30b-a3b", "qwen3-8b", "gpt-oss-120b"])

    def test_every_problem_is_reported(self):
        with TempRuns() as tmp:
            p = _write_batch(tmp, cards=["nvidia-h100-80gb-hbm3", "amd-mi355x"], workloads=["chat", "voice"],
                             engines={"nvidia": ["vllm", "tensorflow"]}, budget={"usd_total": 10, "usd_per_model": 20},
                             hosts=["rent:nvidia-b200"])
            with self.assertRaises(B.BatchError) as e:
                B.load_batch(p)
            msg = str(e.exception)
            for frag in ("tensorflow", "voice", "amd-mi355x is amd", "gpu_hours_per_model", "usd_per_model is larger",
                         "rents a card the batch does not target"):
                self.assertIn(frag, msg)

    def test_duplicate_slugs_rejected(self):
        with TempRuns() as tmp:
            p = _write_batch(tmp, models=[{"repo": "a/Qwen3-8B"}, {"repo": "b/qwen3_8b"}])
            with self.assertRaisesRegex(B.BatchError, "same slug"):
                B.load_batch(p)

    def test_init_creates_states_and_keeps_existing(self):
        with TempRuns() as tmp:
            r = B.init(EXAMPLE)
            self.assertEqual(len(r["created"]), 3)
            S.set_stage(r["batch"], "qwen3-8b", "resolve", "done", by="t")
            r2 = B.init(EXAMPLE)
            self.assertEqual(r2["kept"], ["qwen3-30b-a3b", "qwen3-8b", "gpt-oss-120b"])
            self.assertEqual(S.load(r["batch"], "qwen3-8b")["stages"]["resolve"]["status"], "done")


class StateTests(unittest.TestCase):
    def setUp(self):
        self.ctx = TempRuns()
        self.tmp = self.ctx.__enter__()
        B.init(EXAMPLE)
        self.b = "example-2026-12"

    def tearDown(self):
        self.ctx.__exit__(None, None, None)

    def test_order_is_enforced(self):
        with self.assertRaisesRegex(S.StateError, "earlier stages not done or skipped: resolve"):
            S.set_stage(self.b, "qwen3-8b", "intake", "running")
        for s in ("resolve", "intake", "fit", "support", "kernels"):
            S.set_stage(self.b, "qwen3-8b", s, "done", by="t")
        S.set_stage(self.b, "qwen3-8b", "balance", "skipped", reason="dense model")
        st = S.set_stage(self.b, "qwen3-8b", "candidates", "running", by="planner")
        self.assertEqual(S.next_action(st), f"wait for candidates (running since {st['stages']['candidates']['at']}, by planner)")

    def test_reason_required(self):
        with self.assertRaisesRegex(S.StateError, "needs --reason"):
            S.set_stage(self.b, "qwen3-8b", "resolve", "blocked")
        st = S.set_stage(self.b, "qwen3-8b", "resolve", "blocked", reason="gated repo, no HF_TOKEN")
        self.assertEqual(S.next_action(st), "unblock resolve: gated repo, no HF_TOKEN")

    def test_failed_and_blocked_allowed_out_of_order(self):
        st = S.set_stage(self.b, "qwen3-8b", "bench", "failed", reason="OOM")
        self.assertEqual(st["stages"]["bench"]["status"], "failed")
        self.assertEqual(S.next_action(st), "start resolve")

    def test_history_and_outputs_recorded(self):
        S.set_stage(self.b, "qwen3-8b", "resolve", "running", by="intake-analyst")
        st = S.set_stage(self.b, "qwen3-8b", "resolve", "done", by="intake-analyst", outputs=["hf.json"], revision="a" * 40)
        self.assertEqual(st["revision"], "a" * 40)
        self.assertEqual([h["status"] for h in st["history"]], ["running", "done"])
        self.assertEqual(st["stages"]["resolve"]["outputs"], ["hf.json"])

    def test_parallel_writers_do_not_corrupt(self):
        with mp.get_context("spawn").Pool(4) as pool:
            pool.map(_bump, [(str(self.tmp), 15)] * 4)
        st = json.loads((self.tmp / self.b / "qwen3-8b" / "state.json").read_text())
        self.assertEqual(len(st["history"]), 60)

    def test_cli_state_and_status(self):
        rc, out = run("--batch", self.b, "state", "qwen3-8b", "set", "resolve", "done", "--by", "t")
        self.assertIn("next: start intake", out)
        with self.assertRaises(SystemExit) as e:
            run("--batch", self.b, "state", "qwen3-8b", "set", "fit", "done")
        self.assertIn("refused", str(e.exception))
        rc, out = run("--batch", self.b, "status")
        self.assertIn("qwen3-8b", out)
        self.assertIn("start intake", out)
        self.assertIn("legend", out)


if __name__ == "__main__":
    unittest.main()


def test_state_written_before_a_stage_existed_still_loads(tmp_path, monkeypatch):
    from amo import state as S
    st = S.new_state("m", "b", "org/m")
    del st["stages"]["spec"]
    assert S.upgrade(st)["stages"]["spec"]["status"] == "pending"
