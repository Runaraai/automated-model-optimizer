# automated-model_optimizer

Add 10 to 15 models at once. For each model and target card it picks the
inference engine, version, parallelism, kernel backends and serving settings,
proves the choice with measurements, and emits options for the Runara app's
measured optimizer catalog. See [DESIGN.md](DESIGN.md) for the contract.

Status: under construction (2026-12-09).

## Infrastructure

Repo: `/Users/subhash/automated-model_optimizer` (the package and command are still `onboard`). Every verb
prints a plan and does nothing real unless `--execute` is given. Global flags (`--batch`, `--model`,
`--execute`, `--json`) work before or after the verb.

```bash
python3 -m amo versions list                    # engine pins per vendor, verified or not
python3 -m amo versions verify                  # does each pinned image/wheel exist? (registry HTTP, no pull)
python3 -m amo hosts list                       # hosts/hosts.yaml (gitignored; key PATHS only)
python3 -m amo hosts check h100-a --execute     # ssh + GPU/disk/runtime probe (owner: user hosts need --i-own-this-check)
python3 -m amo hosts rent nvidia-h100-80gb-hbm3 --hours 1   # runara-bench dry run: offer + worst case
python3 -m amo hosts hold nvidia-h100-80gb-hbm3 --hours 3 --min-gpu-ram-gb 79 --execute   # rent and keep as a host
python3 -m amo hosts release <name> --execute   # destroy it (runara-bench's max_hours deadline is the backstop)

python3 -m amo --batch B hf resolve Qwen/Qwen3-30B-A3B      # pinned sha, files, sizes, gating -> runs/B/<slug>/hf.json
python3 -m amo --batch B hf download Qwen/Qwen3-30B-A3B --host h100-a --execute   # downloads ON the host
python3 -m amo env create vllm --vendor nvidia --host h100-a --execute            # pull/build + smoke import

python3 -m amo --batch B launch qwen3-30b-a3b --candidate c0 --host h100-a --execute   # start-up phases + smoke
python3 -m amo --batch B tune    qwen3-30b-a3b --candidate c0 --host h100-a --execute  # successive-halving knob search
python3 -m amo --batch B bench   qwen3-30b-a3b --candidate c0 --host h100-a --execute  # baseline / engine-default / optimised ladder
python3 -m amo --batch B quality qwen3-30b-a3b --candidate c0 --host h100-a --execute  # greedy agreement vs default arm
```

- **Hugging Face token:** env `HF_TOKEN`, else `~/.config/amo/hf_token`, else public repos only. It is
  sent to the Hub as a header, to a remote host over ssh stdin (into a 0600 file deleted on exit), never on a
  command line, in a log or in a JSON file. A gated repo the token cannot read is `blocked: token lacks gated access`.
- **Owner rule:** hosts marked `owner: user` are someone's own billed boxes. Nothing runs on them without
  `--allow-users-box` / `--i-own-this-check`.
- **Candidate format** (what `launch`/`tune`/`bench`/`quality` read from `runs/B/<slug>/candidates.json`):
  documented at the top of `amo/engines.py`. Unknown `engine_kwargs` are errors, never dropped.
- **Engine flags:** vLLM and SGLang tables are ported from the app's `convex/lib/optimizerServing.ts`; extra
  flags (EPLB, chunked prefill, TRT-LLM, ATOM) were checked against each engine's source at the pinned version.
  `engines.app_gaps()` says why the app could not yet build a candidate's command.
- **Remote completion:** a script reports state with a `RUNARA_STATE=` line on stdout; stderr (where sshd puts
  banners) is never parsed for it.
- Tests: `python3 -m pytest` (no network, no GPU).
