# automated-model_optimizer

Add 10 to 15 models at once. For each model and target card it picks the
inference engine, version, parallelism, kernel backends and serving settings,
proves the choice with measurements, and emits options for the Runara app's
measured optimizer catalog. See [DESIGN.md](DESIGN.md) for the contract.

Status: under construction (2026-12-09).

## 1. Install

```bash
git clone <this repo> && cd automated-model-optimizer
pip install -e .          # gives you the `amo` command; or always run `python3 -m amo`, never bare `python`
python3 -m pytest          # no network, no GPU needed
```

## 2. Configure

- Copy `hosts/hosts.example.yaml` to `hosts/hosts.yaml` (gitignored) and fill in each box's real
  ssh host/port/user/key_path. A box you rent yourself and hand to this repo (as opposed to one
  rented through `runara-bench`) gets `owner: user` — see the Owner rule below.
- Hugging Face token: `export HF_TOKEN=...`, else put it in `~/.config/amo/hf_token` (0600), else
  public repos only. Never on a command line, in a log or in a JSON file.
- Renting GPUs goes through `runara-bench`, which has its own spend cap and rental deadlines.
- `bench` reads `../layer4-m0`, `../layer2` and `../layer3` as siblings of this repo (see
  `amo.paths.sibling_dir()`). If your checkout of the M0 harness is locally named something
  else (e.g. `layer4`), either symlink it to `../layer4-m0` or set `AMO_LAYER4_M0_DIR`.

## 3. Run a whole batch with the agent workflow (the normal way)

Describe the batch (models, cards, engines, budget, hosts) in `batches/<id>.yaml` — see
`batches/example.yaml`. Then, in Claude Code:

```
Workflow({name: "onboard-batch", args: {batch: "batches/<id>.yaml"}})
```

This is a **dry run by default** — nothing is spent until you add `"execute": true`. The
`coordinator` plans hosts and budget; chunks of models are analysed in parallel (resolve,
intake, fit, support, kernels, candidates); each GPU stage (env, download, launch, tune, spec,
bench, quality) runs one model at a time per host, with its own specialised subagent
(`launch-tester`, `config-tuner`, `spec-decoder`, `benchmarker`, `quality-gate`, ...); a
`verifier` adversarially checks every number against its run file before it is trusted; and
`catalog-publisher` emits options for the app's measured optimizer catalog. Rerun with the same
args to resume — every stage checks `amo status --batch <id>` first and skips what is already
done, so a partial or interrupted run is safe to continue.

Pass `notes` in `args` for anything you've already decided and don't want asked again (a
specific host to use instead of renting, a workload/concurrency ladder, an engine to skip and
why) — it's handed to every subagent verbatim.

## 4. Or onboard one model by hand

```bash
python3 -m amo batch init batches/<id>.yaml        # creates runs/<id>/ and one state.json per model (idempotent)
python3 -m amo --batch <id> hf resolve <repo>       # pinned sha, files, gating -> hf.json
python3 -m amo --batch <id> intake <slug>           # model profile: family, dense/MoE, attention, layer geometry
python3 -m amo --batch <id> fit <slug>              # what fits on which card and parallelism -> fit.json
python3 -m amo --batch <id> support <slug> --from-source   # offline engine-support pass -> support.json
python3 -m amo --batch <id> kernels <slug>          # Layer 1 coverage, sweep requests, flags -> kernels.json
python3 -m amo --batch <id> candidates <slug>       # pruned candidate configs -> candidates.json

python3 -m amo --batch <id> hf download <repo> --host <host> --execute   # downloads ON the host
python3 -m amo env create vllm --vendor nvidia --host <host> --execute  # pull/build + smoke import

python3 -m amo --batch <id> launch  <slug> --candidate <N> --host <host> --execute   # start-up phases + smoke
python3 -m amo --batch <id> tune    <slug> --candidate <N> --host <host> --execute   # successive-halving knob search
python3 -m amo --batch <id> spec    <slug> --candidate <N> --host <host> --execute   # MTP / EAGLE-3 / n-gram, vs the tuned config
python3 -m amo --batch <id> bench   <slug> --candidate <N> --host <host> --execute \
    --workloads isl1024-osl8192,isl8192-osl1024 --ladder 32,64    # or a preset: chat, rag, batch, rag-32k
python3 -m amo --batch <id> quality <slug> --candidate <N> --host <host> --execute   # greedy agreement vs default arm
```

Every verb that spends money or GPU time requires `--execute`; without it, it only prints its
plan. State only ever moves through `amo state <slug> set <stage> <status> --reason "..."` — an
agent (or you) never hand-edits a result file; `amo status --batch <id>` prints the table.

## Rules to know

- **Owner rule:** hosts marked `owner: user` in `hosts.yaml` are someone's own billed box, not a
  `runara-bench` rental. Nothing runs on them without `--allow-users-box` -- every verb, including
  the read-only `hosts check`, takes the same flag name.
- Rent only with `amo hosts hold ... --execute`, release with `amo hosts release <name> --execute`.
- Don't commit `hosts/hosts.yaml` or `runs/`.
- **Candidate format** (what `launch`/`tune`/`bench`/`quality` read from `runs/<id>/<slug>/candidates.json`):
  documented at the top of `amo/engines.py`. Unknown `engine_kwargs` are errors, never dropped.
- **Engine flags:** vLLM and SGLang tables are ported from the app's `convex/lib/optimizerServing.ts`; extra
  flags (EPLB, chunked prefill, TRT-LLM, ATOM) were checked against each engine's source at the pinned version.
  `engines.app_gaps()` says why the app could not yet build a candidate's command.
- **Remote completion:** a script reports state with a `RUNARA_STATE=` line on stdout; stderr (where sshd puts
  banners) is never parsed for it.
- Tests: `python3 -m pytest` (no network, no GPU).
