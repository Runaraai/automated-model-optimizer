# DESIGN.md changes proposed by PART B

Not yet folded into [DESIGN.md](../DESIGN.md). The coordinator merges them. Each
proposal says what to change and why, with the evidence found while building
the analysis core in `/Users/subhash/automated-model_optimizer`.

## 1. Layer 1 sweep files are JSON, one per unit

**Change:** in the CLI table, `kernels` writes `kernels-sweep/<unit>.json`, not
`kernels-sweep.yaml`.

**Why:** every file in `../layer1/configs/sweeps/` is JSON and holds exactly one
unit (`"unit": "moe"`, `"geometries": [...]`, the unit's work-size axes,
`"precisions": [...]`). `kernels` copies the axes from Layer 1's own template
for that unit (`gemm.json`, `moe-single.json`, `decode-attn.json`, ...) and
replaces only the geometries, so the output runs with `layer1 run` unchanged.

## 2. Where `bench` and `quality` write, and what they record

**Change:** state the layout `emit` and `report` read:

```
runs/<batch>/<model>/bench/<candidate>/<card>/m0/<engine>/<model>/<precision>/<workload>/<arm>/run.json
                                                                                       .../failed.json
runs/<batch>/<model>/quality/<candidate>.json      {"passed": bool, "summary": "...", ...}
```

`<card>` is the app's card id. `run.json` is layer4-m0's format, so
`layer4.plan.load_options` reads it as it reads the existing catalog runs.
`<arm>` is `baseline`, `engine-default` or `optimised` for the before/after
report. For the catalog, it is also one of the app's arms (`default`,
`default-fp8kv`, `capped`, `capped-fp8kv`, `selected`).

Fields bench must add to layer4-m0's `run.json`, because layer4-m0 does not
record them today:

| field | where | why |
|---|---|---|
| `host` | top level | cross-host comparisons must carry a note |
| `session_id` | top level | the baseline and optimised arms must be shown to come from the same session |
| `gpu_memory_used_mib` | each `loads[]` entry | the ladder table has a GPU memory column |
| `unsupported: "<reason>"` | a `loads[]` entry with `load_kind: "conc"` and `load: <c>` | a concurrency the server cannot admit is recorded, not skipped |

When any of these is missing, the report says "not recorded" instead of
guessing.

## 3. What `hf.json` contains

**Change:** document the fields `intake` reads from PART A's `hf resolve`
output:

- `repo`
- `revision` (the commit sha)
- `config` (the parsed `config.json`) or `config_path`
- `safetensors_total_bytes`, or `files: [{path, size}]` for the checkpoint-size
  cross-check

**Why:** the cross-check found a real discrepancy. DeepSeek-V3.2's
`model.safetensors.index.json` declares 1.37 TB, about 2 bytes per parameter,
although `config.json` says FP8.

## 4. Which engines the app will accept

**Change:** under "Output to the app", state that:

- the app's catalog loader (`convex/optimizerM0Catalog.ts` `validGroup`) accepts
  only `vllm`, `sglang`, `atom`, `vllm_tpu`, `sgl_jax` and `vllm_neuron`;
- it accepts `atom` only for `qwen3-30b-a3b` at bf16 on `amd-mi325x`,
  `amd-mi350x` or `amd-mi355x`;
- layer4-m0's loader reads only `vllm` and `sglang`.

So TRT-LLM can be measured and shown in the report, but it cannot reach the app
until the app changes, and ATOM options need the AMD builder.

**Why:** without this, a batch that picks TRT-LLM as the winner looks finished
but publishes nothing. `emit` lists these refusals; the design should say so up
front.

## 5. Verbs never change `state.json`

**Change:** add to "Per-model state machine": analysis and execution verbs read
and write their JSON outputs only. The agent that ran a verb records the result
with `state <slug> set <stage> <status> --by <role> --outputs ...`.

**Why:** a verb cannot tell whether its output is good enough to call a stage
done. For example, `support --from-source` answers from an older checkout and is
not confirmation. Keeping transitions with the agent gives one writer per
decision, and the lock in `state.py` covers concurrent agents.

## Also worth stating (smaller)

- **Version mismatch.** `candidates` prefers the Layer 1 stack measured on the
  pinned engine version and flags a fallback (`kernel_source.version_mismatch`).
  On the RTX PRO 6000 today, the vLLM 0.29.0 stack covers 5 of 6 Qwen3-30B-A3B
  cells and the 0.34.0 stack covers 1.
- **Precision slots.** Every requested precision keeps one candidate per card
  before the per-card cap applies. Otherwise fp8 is crowded out by bf16
  variants.
- **SLO defaults** for `report`, overridable under `slo:` in the batch file:
  - chat: TTFT p99 <= 2 s and TPOT p90 <= 100 ms
  - rag: TTFT p99 <= 4 s and TPOT p90 <= 100 ms
  - batch: only the 1% failed-requests bar

  layer4-m0's workload presets carry no latency targets, so these are our
  defaults and every report says so.
