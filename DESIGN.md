# automated-model_optimizer: design contract

Onboard 10 to 15 open-weight models at a time. For each model and each target
card, choose the inference engine, engine version, parallelism, kernel backends
and serving settings, prove the choice by measurement, and emit options the
Runara app's measured optimizer catalog already understands.

This file is the contract between the parts of the repo. The CLI, the agent
instructions and the workflow all follow it. Change it first, then the code.

## Principles

1. **Measured or absent.** Every number in an output points at a run file that
   produced it. A missing measurement is recorded as missing, never filled in.
   Unsupported (refused by the engine, out of memory) is a result with the
   engine's own error text, not a skip.
2. **Reuse the layers, do not re-implement them.** Kernel characterization is
   `../layer1`; routing profiles `../layer1.5`; pricing `../layer2`; live
   profiling `../layer3`; request-level serving runs `../layer4-m0` (arms
   default, capped, selected); GPU rental `../runara-bench`. This repo
   orchestrates them for many models at once and owns only what none of them
   does: downloads, environments, the per-model state machine, the knob search
   and the hand-off to the app.
3. **Deterministic tools, judgment in agents.** Everything that can be computed
   (memory fit, support matrices, state transitions, guardrails, output schema)
   is a CLI command with tests. Agents decide what to try next, read errors,
   and write findings. An agent never edits a result file by hand.
4. **Pinned versions, verified tags.** An engine version is only usable after
   its container tag or wheel was checked to exist. An untagged image already
   cost three failed rentals.
5. **Bounded spend.** Every GPU step has a time and cost ceiling stated before
   it starts. Vast rentals go through `runara-bench` and its guardrails.

## Directory layout

```
automated-model_optimizer/
  DESIGN.md                 this contract
  README.md                 quickstart
  amo/                      Python package, CLI: python3 -m amo <verb>
  config/
    versions.yaml           engine x vendor pins (image or wheel, verified flag, evidence)
    cards.yaml              card facts: vendor, memory GB, interconnect, arch
    knobs.yaml              per engine: tunable serving knobs, ranges, app flag names
  hosts/
    hosts.example.yaml      committed template
    hosts.yaml              REAL ssh details, gitignored
  batches/<batch-id>.yaml   a batch: models + target cards + budget
  runs/<batch-id>/<model-slug>/   per-model working state (gitignored except summaries)
     state.json             the state machine record (see below)
     profile.json  fit.json  support.json  kernels.json  balance.json
     launch/  tune/  bench/  quality/  emit/
  agents/<role>.md          human-readable checklist per agent (source of truth)
  .claude/agents/<role>.md  Claude Code subagent definitions (frontmatter + checklist)
  .claude/workflows/onboard-batch.js   the orchestrating workflow
  tests/                    run without GPUs or network
```

## CLI verbs (python3 -m amo ...)

All verbs take `--batch <id>` and/or `--model <slug>` where relevant, write
JSON under `runs/`, print a one-line summary, and exit non-zero on failure.
`--dry-run` is the default for anything that spends money or GPU time;
`--execute` is required to act.

| verb | does | writes |
|---|---|---|
| `batch validate / init <file>` | validate: parse and check the batch file against config/cards.yaml and the precision/workload/budget keys; init: create runs/<id>/batch.json and one state.json per model (idempotent: existing state is kept) | runs/<b>/batch.json, runs/<b>/<m>/state.json |
| `hosts list / check <name>` | read hosts.yaml; ssh reachability, GPU probe (nvidia-smi / rocm-smi / neuron-ls), disk, docker | runs/_hosts/<name>.json |
| `spec plan <model> / measure <model>` | plan: speculative options for the model (MTP heads from profile.json, EAGLE-3 drafts given with --draft and pinned, n-gram) per engine; measure: tuned config vs each option at a concurrency ladder, keep only above the noise floor; needs the quality gate, app gap | runs/<b>/<m>/spec.json, spec/<N>.json |
| `hosts hold <card> / release <name>` | (hold needs --hours and --min-gpu-ram-gb) rent a card through a detached runara-bench job that idles until released (its max_hours deadline still destroys it), add it as a host while held; release ends the job so runara-bench destroys it and closes the ledger line | runs/_rentals/<name>/, runs/_rentals/hosts.yaml |
| `versions verify` | check every pinned image tag / wheel exists (registry API, pip index); set `verified` | config/versions.yaml (verified + checked_at) |
| `env create <engine> --vendor V --host H` | pull the pinned image or build a uv venv on the host; smoke import; record exact versions | runs/_envs/<host>/<engine>.json |
| `hf resolve <repo>` | pin revision sha, list files and sizes per precision variant, gated/licence, trust_remote_code | runs/<b>/<m>/hf.json |
| `hf download <repo> --host H` | download on the HOST (not the laptop), HF_HUB_DISABLE_XET=1, 16 workers, allow-patterns per precision, resume, sha manifest, disk check first | runs/<b>/<m>/download.json |
| `intake <slug>` | parse config.json into a model profile: family, dense or MoE, attention kind (MHA/GQA/MLA/sparse/linear/hybrid), params, active params, experts, layer geometry per Layer 1 unit | profile.json |
| `fit <slug>` | per card: weight memory per precision, KV bytes per token, minimal GPUs, feasible TP / EP / DP-attention / PP, max context at given KV budget | fit.json |
| `support <slug>` | engine x version x card support from the engine's own model registry (run inside the env), quantization support, refusal text | support.json |
| `kernels <slug>` | map operators to Layer 1 units and geometries, check `../layer1/results/<hw>/<stack>/lookup.json` coverage, write the missing-cell sweep config, translate winners to engine flags | kernels.json |
| `balance <slug>` | MoE only: expert-load imbalance (gamma = busiest rank / mean) from a short run with expert-load logging; EPLB on/off and redundant-expert count with its memory cost | balance.json |
| `candidates <slug>` | the pruned candidate list: engine, version, card, parallelism, precision, kernel flags | candidates.json |
| `launch <slug> --candidate N --host H` | start the server, record start-up phases (runara-bench B1 protocol), smoke prompts, stop | launch/<N>.json |
| `tune <slug> --candidate N --host H` | bounded knob search (successive halving on one probe load) over config/knobs.yaml | tune/<N>.json |
| `bench <slug> --candidate N --host H` | layer4-m0 arms at the point-placement load levels | bench/<N>/ |
| `quality <slug> --candidate N` | output quality gate against the default arm and a reference | quality/<N>.json |
| `emit <slug>` | catalog options in the app's `m0-multivendor-catalog.json` option schema plus provenance | emit/options.json |
| `report --batch B` | the before/after comparison: per model x card x workload, the concurrency ladder for baseline, engine-default and optimised arms, ratios, SLO crossover | runs/<batch>/REPORT.json, REPORT.md |
| `status --batch B` | table of every model x stage with state and next action | stdout |
| `state <slug> set <stage> <status> [--reason]` | the only way agents change state | state.json |

## Per-model state machine

`state.json`:

```json
{"model": "qwen3-30b-a3b", "batch": "2026-12-b1", "hf_repo": "Qwen/Qwen3-30B-A3B",
 "revision": "<sha>", "stages": {"intake": {"status": "done", "at": "...", "by": "intake-analyst",
 "outputs": ["profile.json"], "reason": ""}, "...": {}}}
```

Stages in order: `resolve, intake, fit, support, kernels, balance,
candidates, download, launch, tune, spec, bench, quality, emit, review`.
`spec` (speculative decoding: MTP, EAGLE-3 draft, n-gram) is decided per concurrency
from measurements against the tuned config; `skipped` with a reason when no
option applies or none beats the noise floor.
Download comes after candidates: intake through candidates need only the
resolved config (hf.json), and the weights go to the host the schedule picks.

Statuses: `pending, running, done, skipped, blocked, failed`. `skipped` and
`blocked` need a reason (`balance` is skipped for dense models; `blocked` names
what is missing, such as a host or a Layer 1 sweep). A stage may start only
when every earlier stage is `done` or `skipped`. `state set` enforces this.

## Batch file

```yaml
id: 2026-12-b1
models:
  - repo: Qwen/Qwen3-30B-A3B
    precisions: [bf16, fp8]
  - repo: deepseek-ai/DeepSeek-V4-Flash
    precisions: [fp8, nvfp4]
cards: [nvidia-h100-80gb-hbm3, amd-mi355x]
engines: {nvidia: [vllm, sglang, trtllm], amd: [vllm, sglang, atom]}
workloads: [chat, rag]
budget: {usd_total: 150, usd_per_model: 15, gpu_hours_per_model: 4}
hosts: [h100-a, mi355x-a]          # names from hosts.yaml; or "rent:<card>" for runara-bench
```

## Optimisation, in order of how much each step usually matters

1. **Engine and version** that runs the model at all (support), then the one
   that is fastest at the target workload (bench).
2. **Precision and KV cache dtype** (bf16, fp8, nvfp4, mxfp4; fp8 KV), behind the
   quality gate.
3. **Parallelism**: TP, EP, DP-attention, PP; replicas per node.
4. **Kernel backends** from Layer 1 winners: attention, MoE, linear, MLA, mapped
   to engine flags. Only flags the app's `convex/lib/optimizerServing.ts`
   already maps may appear in an emitted option; new flags are a reported gap.
5. **MoE expert balance** (from Impala AI's Wide-EP post, 2026-12-07): measure
   gamma; EPLB with redundant experts only when gamma stays high across the
   window and HBM headroom allows (memory = R x MoE layers x bytes per expert / GPUs).
6. **Serving knobs**: max sequences, batched tokens, chunked prefill, memory
   fraction, CUDA graph sizes, prefix caching.

## Load points (from runara-bench B4 and the G series)

Saturation is measured first in the same session (closed-loop probe), then
open-loop points include at least one at or just above saturation. Use the rule
in `../runara-bench/docs/protocols/point-placement.md` once it exists; until
then 25, 60, 90, 100 and 110 percent of measured saturation with at least 1000
requests per point near the knee.

## Before and after: the results every batch must show

The headline output of a batch is a before/after comparison, per model, per
card, per workload, across a concurrency ladder. Nothing else replaces it.

**Arms measured in the same session on the same host:**

| arm | what it is |
|---|---|
| `baseline` (before) | vLLM at the pinned version with its defaults on the same GPUs and precision: `vllm serve <model> --tensor-parallel-size N` and nothing else. This is what a customer gets without us. |
| `engine-default` | each other candidate engine with its own defaults (SGLang, TRT-LLM, ATOM), so the engine choice alone is visible. |
| `optimised` (after) | the chosen engine, version, parallelism, kernel flags and tuned knobs that `emit` will publish. |

Same model files, same GPUs, same precision unless the optimised arm's
precision change passed the quality gate. When precision changes, both the
bf16-optimised and the lower-precision optimised arm are shown, so the gain
from tuning and the gain from precision are separable.

**Workloads** are layer4-m0's definitions (chat, rag, batch, and any the batch
adds), with input and output length distributions recorded in the report.

**Concurrency ladder** (closed loop): 1, 4, 16, 32, 64, 128 concurrent
requests, plus 256 when the arm's KV capacity allows. A level is recorded as
`unsupported` with the reason when the server cannot admit it. Each level
runs at least max(200, 10 x concurrency) requests after a warm-up. Per level:
output tokens/s, requests/s, TTFT p50/p99, TPOT p50/p90, ITL p99, end-to-end
p50/p99, failures, and GPU memory. The open-loop points in the previous
section are measured as well, for the planner.

**Report:** `report --batch B` writes `runs/<batch>/REPORT.json` and
`REPORT.md`. Per model x card x workload: a table of the ladder for every arm,
the optimised/baseline ratio at each concurrency for throughput and for
p99 TTFT and TPOT, and the concurrency at which each arm stops meeting a
stated SLO. It names the host, the session and the source run files. A
cross-host comparison is never shown without a note. The catalog-publisher
also renders it as a page for people.

## Output to the app

`emit` writes options shaped like the entries of
`../app-runara-ai/data/optimizer/m0-multivendor-catalog.json` groups[].options[]
(model, card, engine, engine_version, arm, kernels, launch, precision,
kv_cache_dtype, max_model_len, workload, points, notes) plus a provenance
block naming every source run file and its sha256. Seeding the app is a
separate, explicit step through the app's existing catalog import; this repo
never writes to Convex.

## Guardrails

- Vast: label `claude-bench`, the runara-bench caps ($300 total, $200 credit
  floor), one instance at a time unless the runner allows more. Owned hosts in
  hosts.yaml are used only when the batch names them.
- Secrets: hosts.yaml stores key PATHS, never keys. HF_TOKEN comes from the
  environment on the host. Nothing secret is printed, logged or committed.
- No pushes, no writes to the app, the buckets or other repos without an
  explicit human step.

## Decisions made while building (2026-12-09)

These come from the three build parts' proposals and override anything above
that disagrees.

1. **Stage additions.** `batch init <file>` creates the run dirs and state.
   `support` has `--from-source` (offline registry grep of local engine
   checkouts, recorded as unconfirmed) and `--host` (probe inside the pinned
   env). Environment and host checks are a per-host step, not a per-model stage.
2. **MoE balance is two steps.** `balance` (CPU) plans placements from the
   profile; the gamma measurement runs after `launch`, because it needs a live
   server. A model may be `balance: planned` until then.
3. **State can go backwards.** The verifier may move a `done` stage to
   `failed` or `pending` with a reason, and a stage can be redone.
4. **One rented GPU job per model.** runara-bench destroys an instance when its
   job ends, so a rented card is never a long-lived host: all GPU stages for one
   model on one rented card run inside one runara-bench job.
5. **Layer 1 sweep files** are JSON, one per unit: `kernels-sweep/<unit>.json`.
6. **Bench layout and fields.** Results go to
   `bench/<candidate>/<card>/m0/<engine>/<model>/<precision>/<workload>/<arm>/run.json`
   (layer4-m0's run.json plus `host`, `session_id`, `gpu_memory_used_mib` and
   per-level `unsupported` reasons). Quality writes `quality/<candidate>.json`
   with `passed`.
7. **hf.json** contains `repo`, `revision`, `config`, `files` and
   `safetensors_total_bytes`.
8. **New models need a layer2 checkpoint entry** before layer4-m0's own bench
   accepts them; our ladder builds the server config itself but still imports
   layer2 for the request corpus.
9. **Gaps on the app side, reported by `emit`, never worked around:**
   - the app's catalog loader rejects TRT-LLM options and accepts ATOM only for
     Qwen3-30B-A3B BF16 on MI325X/MI350X/MI355X;
   - `convex/lib/optimizerServing.ts` accepts only vLLM 0.29.0 and SGLang 0.5.20
     and emits tensor parallelism only, so options on our pins (vLLM 0.34.0,
     SGLang 0.5.23) need the app's tables extended before they can be served;
   - knobs the app does not map (EPLB, SGLang `moe_backend` and
     `fp8_gemm_backend`, chunked prefill) are listed per option.
10. **TRT-LLM** cannot be driven by layer4-m0's Server yet; its arms are
    recorded `unsupported` until our ladder launches `trtllm-serve` itself.
11. **AMD** pins have no verified container image yet (`needs: find image` in
    config/versions.yaml), so AMD candidates are rejected with that reason.
12. **Names.** The repo is `automated-model_optimizer`; the package and
    command are `amo` (`python3 -m amo ...`); env vars use the `AMO_` prefix;
    the HF token lives at `~/.config/amo/hf_token` (0600).
