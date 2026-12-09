# Runbook

Run commands from the repo root, and start Claude Code there too. The
workflow and the agent definitions in `.claude/` load from the folder Claude
Code starts in.

## Run a batch

1. **Create a batch file** at `batches/<batch-id>.yaml`. Use the shape in
   DESIGN.md (models with precisions, cards, engines per vendor, workloads,
   budget, hosts). Each host is a name from `hosts/hosts.yaml`, or
   `rent:<card-id>` for a Vast rental through `../runara-bench`. If the CLI
   has `batch init`, `python -m onboard batch init <batch-id>` writes the file
   with defaults; otherwise copy the DESIGN.md example.
2. **Check the hosts and pins** before anything spends money:
   ```
   python -m onboard hosts list
   python -m onboard hosts check <host>
   python -m onboard versions verify
   ```
3. **Ask Claude Code for a dry run:**
   > Run the onboard-batch workflow with `{"batch": "batches/<batch-id>.yaml"}`.

   This does the CPU analysis for every model and returns the planned lanes,
   their estimated cost and the human actions. It starts no GPU work.
4. **Read the plan,** then approve the GPU work:
   > Run the onboard-batch workflow with `{"batch": "batches/<batch-id>.yaml", "execute": true}`.
5. **Check the result:**
   ```
   python -m onboard status --batch <batch-id>
   ```
   Then work through the human actions in the report: seed the catalog on
   dev, run the missing Layer 1 sweeps, and look at anything the verifier sent
   back.

Optional args:
- `maxAgents` (default 130): the most agents one run may start. Models over
  the cap are deferred and listed.
- `chunkSize` (default 5): models per agent in the CPU stages.

## Add a host

1. Copy an entry from `hosts/hosts.example.yaml` into `hosts/hosts.yaml`.
   `hosts.yaml` is gitignored and is never committed. Fill in name, vendor,
   card id (from `config/cards.yaml`), GPU count, ssh host, port, user,
   **path** to the key, workdir, HF cache path, docker yes or no, and owner.
   Use `owner: user` for machines you run yourself: agents only use those
   when a batch names them.
2. Run `python -m onboard hosts check <name>`. It must report the expected GPU
   model, memory per GPU and count before a batch uses the host.
3. Never put a private key, token or password in the file.

## Add an engine version

1. Add the pin to `config/versions.yaml` under the engine and vendor: image
   tag or wheel version, plus the evidence it works (a measured run, a release
   note).
2. Run `python -m onboard versions verify`. A pin is usable only once it shows
   `verified: true`. Untagged or `latest` images are not allowed.
3. On a host, run `python -m onboard env create <engine> --vendor <vendor>
   --host <host> --execute` and check the reported version matches the pin.
4. If the app should launch it, the app's `convex/lib/optimizerServing.ts`
   must map the engine and its flags. Emitted options use only mapped flags.

## Add an agent role

1. Write `agents/<role>.md` with the same sections as the other roles:
   Stages owned, Inputs, Outputs, Commands you may run, Checklist (numbered),
   Stop and escalate, Budget rules, Pitfalls from this programme. Finish with
   the empty shared markers `<!-- shared:start -->` and `<!-- shared:end -->`.
2. Add its frontmatter to `agents/roles.yaml`: description, tools (least
   privilege, never Edit or Write) and model.
3. Run `python3 scripts/sync_agents.py`. This fills in the shared rules and
   writes `.claude/agents/<role>.md`.
4. Call it from `.claude/workflows/onboard-batch.js` with
   `spawn('<role>', ...)`, and add the role to `EXPECTED_ROLES` in
   `tests/test_agents_workflow.py`.
5. Run `python3 -m pytest -q tests/test_agents_workflow.py`.

To change the rules every agent follows, edit `agents/_shared.md` and run the
sync script. To change one role, edit `agents/<role>.md` and run the sync
script. Never edit `.claude/agents/` by hand; the test fails if the two
copies differ.

## Open issues

- **Sending a stage back.** The verifier sends a stage back by setting it to
  `failed`, and a redo needs `state ... set <stage> pending`. Whether the
  state machine allows going backwards is up to Part B's `state` command.
- **`balance` runs in two places.** It is planned during analysis and measured
  on the GPU host after `launch`, but DESIGN.md orders it before
  `candidates`. The workflow reports MoE models as `planned` in analysis and
  finishes the stage after launch.
- **`batch init` and `support --from-source`** are used here but not listed in
  DESIGN.md's verb table.
