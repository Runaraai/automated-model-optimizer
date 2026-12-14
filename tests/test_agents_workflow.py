"""Checks for the agentic workflow (Part C): agent files, verbs, workflow script.

No network, no GPU. The workflow tests need `node`; they are skipped (with the
reason) when node is missing.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
AGENTS = ROOT / "agents"
CLAUDE_AGENTS = ROOT / ".claude" / "agents"
WORKFLOW = ROOT / ".claude" / "workflows" / "onboard-batch.js"
HARNESS = ROOT / "tests" / "workflow_harness.mjs"
NODE = shutil.which("node")

EXPECTED_ROLES = {
    "coordinator", "intake-analyst", "fit-planner", "engine-scout", "env-builder",
    "kernel-selector", "moe-balancer", "launch-tester", "config-tuner", "benchmarker",
    "quality-gate", "catalog-publisher", "verifier", "spec-decoder",
}
ALLOWED_FRONTMATTER = {"name", "description", "tools", "model"}
KNOWN_TOOLS = {"Read", "Grep", "Glob", "Bash", "WebFetch", "WebSearch", "Edit", "Write"}
KNOWN_MODELS = {"inherit", "sonnet", "opus", "haiku"}
STAGES = ["resolve", "intake", "fit", "support", "kernels", "balance",
          "candidates", "download", "launch", "tune", "spec", "bench", "quality", "emit", "review"]


def split_frontmatter(text: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n\n", text, re.S)
    if not m:
        raise AssertionError("no frontmatter")
    return yaml.safe_load(m.group(1)), text[m.end():]


def design_verbs() -> dict[str, set[str]]:
    """Verbs and sub-verbs from the verb table in DESIGN.md."""
    verbs: dict[str, set[str]] = {}
    in_table = False
    for line in (ROOT / "DESIGN.md").read_text().splitlines():
        if line.startswith("| verb |"):
            in_table = True
            continue
        if in_table and not line.startswith("|"):
            break
        if not in_table or line.startswith("|---"):
            continue
        cell = line.split("|")[1]
        tokens = re.findall(r"`([^`]*)`", cell)[0].replace("/", " ").split()
        verb, subs, skip = tokens[0], set(), False
        for tok in tokens[1:]:
            if skip:
                skip = False
                continue
            if tok.startswith("--"):
                skip = True
                continue
            if tok.startswith(("<", "[")):
                continue
            if re.fullmatch(r"[a-z][a-z-]*", tok):
                subs.add(tok)
        verbs.setdefault(verb, set()).update(subs)
    return verbs


def role_names() -> set[str]:
    return set(yaml.safe_load((AGENTS / "roles.yaml").read_text()))


class AgentFiles(unittest.TestCase):
    def test_roles_are_the_expected_set(self):
        self.assertEqual(role_names(), EXPECTED_ROLES)

    def test_every_role_has_both_files_with_identical_bodies(self):
        for role in EXPECTED_ROLES:
            src = (AGENTS / f"{role}.md").read_text()
            fm, body = split_frontmatter((CLAUDE_AGENTS / f"{role}.md").read_text())
            self.assertEqual(body, src, f"{role}: .claude/agents body differs from agents/{role}.md")
            self.assertEqual(fm["name"], role)

    def test_no_stray_agent_files(self):
        self.assertEqual({p.stem for p in CLAUDE_AGENTS.glob("*.md")}, EXPECTED_ROLES)
        self.assertEqual({p.stem for p in AGENTS.glob("*.md")} - {"_shared"}, EXPECTED_ROLES)

    def test_frontmatter_keys_and_values_are_valid(self):
        for role in EXPECTED_ROLES:
            fm, _ = split_frontmatter((CLAUDE_AGENTS / f"{role}.md").read_text())
            self.assertLessEqual(set(fm), ALLOWED_FRONTMATTER, role)
            self.assertTrue(fm.get("description", "").strip(), f"{role}: empty description")
            tools = {t.strip() for t in fm["tools"].split(",")}
            self.assertLessEqual(tools, KNOWN_TOOLS, role)
            self.assertNotIn("Edit", tools, f"{role}: agents never hand-edit files")
            self.assertNotIn("Write", tools, f"{role}: agents never hand-edit files")
            self.assertIn(fm.get("model", "inherit"), KNOWN_MODELS, role)

    def test_sync_script_reports_in_sync(self):
        out = subprocess.run([sys.executable, str(ROOT / "scripts" / "sync_agents.py"), "--check"],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_every_role_has_the_required_sections(self):
        for role in EXPECTED_ROLES:
            text = (AGENTS / f"{role}.md").read_text()
            for heading in ("## Inputs", "## Outputs", "## Commands you may run", "## Checklist",
                            "## Stop and escalate", "## Budget rules", "## Pitfalls from this programme",
                            "## Rules every onboarding agent follows", "## Report format"):
                self.assertIn(heading, text, f"{role} lacks {heading}")
            checklist = text.split("## Checklist", 1)[1].split("\n## ", 1)[0]
            self.assertRegex(checklist, r"\n1\. ", f"{role}: checklist must be numbered")

    def test_cli_verbs_in_agent_files_exist_in_design(self):
        verbs = design_verbs()
        self.assertIn("state", verbs)
        for role in EXPECTED_ROLES:
            text = (AGENTS / f"{role}.md").read_text()
            for cmd in re.findall(r"python3 -m amo ([^`\n]*)", text):
                tokens = [t for t in cmd.split() if not t.startswith(("<", "["))]
                self.assertTrue(tokens, f"{role}: empty command")
                verb = tokens[0]
                self.assertIn(verb, verbs, f"{role}: `{verb}` is not a verb in DESIGN.md")
                if verbs[verb]:
                    rest = [t for t in tokens[1:] if re.fullmatch(r"[a-z][a-z-]*", t)]
                    self.assertTrue(rest and rest[0] in verbs[verb],
                                    f"{role}: `{cmd}` needs one of {sorted(verbs[verb])}")

    def test_every_stage_is_owned_by_a_role(self):
        owned = set()
        for role in EXPECTED_ROLES:
            text = (AGENTS / f"{role}.md").read_text()
            block = text.split("## Stages owned", 1)[1].split("\n## ", 1)[0]
            owned |= set(re.findall(r"`([a-z]+)`", block))
        self.assertLessEqual(set(STAGES), owned, f"unowned stages: {set(STAGES) - owned}")


@unittest.skipUnless(NODE, "node not installed: workflow syntax and stub runs not checked")
class Workflow(unittest.TestCase):
    def test_workflow_parses_as_the_runtime_runs_it(self):
        # The runtime runs the body inside an async function, so top-level
        # await and return are legal there; check it the same way.
        src = WORKFLOW.read_text().replace("export const meta =", "const meta =", 1)
        wrapped = ("const agent=async()=>null,parallel=async()=>[],pipeline=async()=>[],"
                   "phase=()=>{},log=()=>{},args={batch:'x'};\nexport default (async () => {\n"
                   + src + "\n})\n")
        with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False) as f:
            f.write(wrapped)
        out = subprocess.run([NODE, "--check", f.name], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_meta_is_a_pure_literal_with_matching_phases(self):
        src = WORKFLOW.read_text()
        self.assertTrue(src.startswith("export const meta = {"))
        meta = src.split("\n}\n", 1)[0]
        self.assertNotRegex(meta, r"\$\{|\.\.\.")
        titles = re.findall(r"title: '([^']+)'", meta)
        used = re.findall(r"phase\('([^']+)'\)", src)
        self.assertEqual(set(used), set(titles))
        self.assertNotRegex(src, r"Date\.now\(|Math\.random\(|new Date\(\)")

    def test_workflow_only_uses_defined_roles(self):
        src = WORKFLOW.read_text()
        used = set(re.findall(r"spawn\('([a-z-]+)'", src)) | set(re.findall(r"role: '([a-z-]+)'", src))
        self.assertLessEqual(used, EXPECTED_ROLES)
        self.assertEqual(used, EXPECTED_ROLES, f"roles never called: {EXPECTED_ROLES - used}")

    def _run(self, models, execute, cap=None, bench_spend=None, fail_engine=None, rent_cards=1):
        argv = [NODE, str(HARNESS), str(models), "1" if execute else "0",
                str(cap or 150), str(bench_spend if bench_spend is not None else 1.5)]
        if fail_engine:
            argv.append(fail_engine)
        env = {**os.environ, "HARNESS_RENT_CARDS": str(rent_cards)}
        out = subprocess.run(argv, capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_fifteen_models_execute_stays_under_the_cap(self):
        d = self._run(15, True)
        self.assertLessEqual(d["spawned"], 150)
        self.assertEqual(d["result"]["deferred"], [])
        for role in ("launch-tester", "config-tuner", "spec-decoder", "benchmarker", "quality-gate", "verifier"):
            self.assertEqual(d["roles"][role], 15, role)
        # CPU stages are chunked: 3 chunks of 5, not one agent per model.
        self.assertEqual(d["roles"]["kernel-selector"], 3)
        self.assertEqual(d["roles"]["engine-scout"], 3)

    def test_dry_run_starts_no_gpu_work(self):
        d = self._run(15, False)
        for role in ("env-builder", "launch-tester", "benchmarker", "catalog-publisher"):
            self.assertNotIn(role, d["roles"])
        self.assertTrue(any("Approve GPU work" in a for a in d["result"]["human_actions"]))

    def test_low_cap_defers_models_loudly(self):
        d = self._run(15, True, cap=60)
        self.assertLessEqual(d["spawned"], 60)
        self.assertTrue(d["result"]["deferred"])
        self.assertTrue(any("deferred" in a for a in d["result"]["human_actions"]))

    def test_failed_engine_drops_only_its_candidates_and_every_held_card_is_released(self):
        d = self._run(4, True, fail_engine="trtllm@1.3.0rc16", rent_cards=2)
        # the lane is still measured (2 models on the owned host, 2 on each of 2 rented cards)
        self.assertEqual(d["roles"]["launch-tester"], 2 + 2 * 2)
        launch = [p for p, l in zip(d["prompts"], d["labels"]) if l.startswith("launch-tester")]
        self.assertTrue(all("Not available (skip their candidates" in p and "trtllm@1.3.0rc16" in p for p in launch))
        holds = [p for p, l in zip(d["prompts"], d["labels"]) if l.startswith("env-builder:test-batch-")]
        self.assertEqual(len(holds), 2)
        self.assertTrue(all("amo hosts hold" in p for p in holds))
        releases = [l for l in d["labels"] if l.startswith("env-builder:release:")]
        self.assertEqual(sorted(releases), ["env-builder:release:test-batch-h100-80gb", "env-builder:release:test-batch-rtx-pro"])
        self.assertTrue(any("engine env failed" in a for a in d["result"]["human_actions"]))

    def test_budget_stops_a_model_before_more_gpu_work(self):
        d = self._run(15, True, bench_spend=20)
        self.assertNotIn("quality-gate", d["roles"])
        self.assertTrue(any("budget" in n for n in d["result"]["not_run"]))


if __name__ == "__main__":
    unittest.main()
