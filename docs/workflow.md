# How a batch flows

A batch is 10 to 15 models and the cards to try them on. The `onboard-batch`
workflow (`.claude/workflows/onboard-batch.js`) moves every model through the
stages in DESIGN.md, using one specialist agent per stage. Each agent's
instructions and checklist are in `agents/<role>.md`; Claude Code loads the
same text from `.claude/agents/<role>.md`.

## The flow

```mermaid
flowchart TD
  B[batch file] --> P[coordinator: plan]
  P --> A1
  subgraph Analyse ["Analyse (CPU, chunks of 5 models in parallel)"]
    A1[intake-analyst: resolve, intake] --> A2[fit-planner: fit]
    A2 --> A3[engine-scout: support]
    A3 --> A4[kernel-selector: kernels]
    A4 --> A5[moe-balancer: balance plan]
    A5 --> A6[fit-planner: candidates]
  end
  A6 --> S[coordinator: schedule lanes]
  S -->|dry run| H1[human: approve GPU work]
  S -->|execute| L
  subgraph Measure ["Measure (per lane; lanes side by side, one GPU stage at a time inside a lane)"]
    L[env-builder: hosts check, env create] --> D[intake-analyst: download]
    D --> M1[launch-tester: launch]
    M1 --> M2[moe-balancer: measure gamma, MoE only]
    M2 --> M3[config-tuner: tune]
    M3 --> M4[benchmarker: bench]
    M4 --> M5[quality-gate: quality]
  end
  M5 --> E[catalog-publisher: emit]
  E --> V[verifier: review, per model]
  V --> R[coordinator: report]
  R --> H2[human: seed catalog, run Layer 1 sweeps, approve rentals]
```

## Who does what

| Role | Stages | Runs on |
|---|---|---|
| coordinator | plan, schedule, report | laptop |
| intake-analyst | resolve, intake; download | laptop; GPU host |
| fit-planner | fit, candidates | laptop |
| engine-scout | support, `versions verify` | laptop (registry from source); host for in-env checks |
| env-builder | host checks, engine environments | GPU host |
| kernel-selector | kernels (Layer 1 coverage, flags) | laptop |
| moe-balancer | balance (plan on laptop, gamma on host) | both |
| launch-tester | launch, start-up phases, smoke | GPU host |
| config-tuner | tune (successive halving) | GPU host |
| benchmarker | bench (layer4-m0 arms) | GPU host |
| quality-gate | quality | GPU host |
| catalog-publisher | emit | laptop |
| verifier | review | laptop |

A **lane** is one owned host, or the single rental lane for every
`rent:<card>` entry (the runara-bench runner allows one instance at a time).
Lanes run side by side; inside a lane one model and one GPU stage run at a
time, because they share the GPUs.

## Size and spend

- CPU stages take one agent per chunk of 5 models, not per model.
- GPU stages take one agent per model per stage.
- A 15-model batch on 2 lanes uses about 111 agents. The cap is `maxAgents`,
  which defaults to 130.
- When a batch would exceed the cap, the trailing models are deferred and
  listed in the report.
- Each GPU agent is told its ceiling: the smaller of what is left of the
  model's budget and what is left of the batch budget. The batch budget keeps
  a 10 percent reserve.
- A model that runs out of budget stops before its next GPU stage. The report
  marks it `blocked: budget`.

## Where a person must act

1. **Approve GPU work.** The workflow defaults to a dry run, which plans and
   costs every lane but starts nothing. Rerun it with `"execute": true` to do
   the GPU work.
2. **Missing Layer 1 sweeps.** The kernel-selector lists each sweep worth
   running, with its config path. Run them with the Layer 1 tools.
3. **Catalog seeding.** The catalog-publisher writes the seed command; a
   person runs it against the dev deployment.
4. **Anything a verifier sent back.** The report names the stage and the
   failed check.
5. **New engine versions** proposed by the engine-scout. A person adds the pin
   to `config/versions.yaml`, then runs `versions verify`.

## Resuming a failed or stopped batch

State lives in `runs/<batch>/<slug>/state.json` and changes only through
`python -m onboard state`. To resume, rerun the workflow with the same args.
Every agent runs `onboard status` first, skips stages that are already
`done`, and reports models whose earlier stages are not done as blocked.

To redo one stage, set it back to pending:
`python -m onboard state <slug> set <stage> pending --reason "redo: <why>"`.
This only works if the state machine allows it; see the open issue in the
runbook.

Within one Claude Code session, `Workflow({scriptPath, resumeFromRunId})`
also replays the unchanged prefix of agent calls from cache.
