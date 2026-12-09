export const meta = {
  name: 'onboard-batch',
  description: 'Onboard a batch of models: plan, analyse in parallel, measure per host, emit catalog options, verify',
  whenToUse: 'Run or resume a runara-onboard batch file (batches/<id>.yaml). Args: {batch, execute?, maxAgents?, chunkSize?}',
  phases: [
    { title: 'Plan', detail: 'coordinator reads the batch, hosts, state and budget' },
    { title: 'Analyse', detail: 'resolve, intake, fit, support, kernels, balance plan, candidates: CPU, chunks of models in parallel' },
    { title: 'Schedule', detail: 'coordinator packs models and candidates onto host lanes' },
    { title: 'Measure', detail: 'per lane: env, download, then launch, balance, tune, bench, quality one model at a time' },
    { title: 'Publish', detail: 'emit options per lane, verifier per model' },
    { title: 'Report', detail: 'coordinator batch table and human actions' },
  ],
}

// ---------------------------------------------------------------------------
// SIZE GUIDELINE
// A batch of 15 models must not spawn hundreds of agents. Cheap CPU stages run
// one agent per CHUNK of models (default 5 models per chunk), not per model.
// GPU stages run one agent per model per stage because each is long and must
// stay serial on its host. Rough count for M models, C chunks, L lanes:
//   1 plan + 6*C analyse + 1 schedule + L*(env + download) + C emit
//   + M*(launch + tune + bench + quality + review) + MoE models*(balance) + 1 report
// For 15 models in 3 chunks on 2 lanes: 1 + 18 + 1 + 4 + 3 + 75 + up to 15 + 1 = at most 118.
// The cap (args.maxAgents, default 130) is checked before any work starts:
// models that would not fit are DEFERRED and listed, never silently dropped.
// At runtime every agent() goes through spawn(), which refuses past the cap.
//
// STATE AND SPEND
// The script has no filesystem access. Agents change state only through
// `python -m onboard state ...`; this script only routes work and adds up the
// spend_usd each agent reports. Dry run is the default (args.execute false):
// GPU lanes are not started and the report lists what needs approval.
// Resume: rerun with the same args. Every agent checks `onboard status` and
// skips stages already done, so a rerun continues where the last one stopped.
// ---------------------------------------------------------------------------

if (!args || typeof args.batch !== 'string' || !args.batch.length) {
  throw new Error('onboard-batch needs args.batch: the path of a batch file, e.g. {"batch": "batches/2026-12-b1.yaml"}')
}
const BATCH = args.batch
const EXECUTE = args.execute === true
const MAX_AGENTS = Number.isInteger(args.maxAgents) && args.maxAgents > 0 ? args.maxAgents : 130
const CHUNK = Number.isInteger(args.chunkSize) && args.chunkSize > 0 ? args.chunkSize : 5

const STATUSES = ['done', 'skipped', 'blocked', 'failed', 'planned']
const RESULT_ITEM = {
  type: 'object',
  properties: {
    slug: { type: 'string' },
    stage: { type: 'string' },
    status: { type: 'string', enum: STATUSES },
    outputs: { type: 'array', items: { type: 'string' } },
    spend_usd: { type: 'number' },
    blocked_reason: { type: 'string' },
    findings: { type: 'array', items: { type: 'string' } },
  },
  required: ['slug', 'stage', 'status', 'outputs', 'spend_usd', 'blocked_reason', 'findings'],
}
const STAGE_SCHEMA = {
  type: 'object',
  properties: {
    role: { type: 'string' },
    results: { type: 'array', items: RESULT_ITEM },
    spend_usd: { type: 'number' },
    human_actions: { type: 'array', items: { type: 'string' } },
    checklist_failed: { type: 'array', items: { type: 'string' }, description: 'checklist items not ticked, each with why' },
  },
  required: ['role', 'results', 'spend_usd', 'human_actions', 'checklist_failed'],
}
const PLAN_SCHEMA = {
  type: 'object',
  properties: {
    batch_id: { type: 'string' },
    models: {
      type: 'array',
      items: {
        type: 'object',
        properties: { slug: { type: 'string' }, repo: { type: 'string' }, next_stage: { type: 'string' } },
        required: ['slug', 'repo', 'next_stage'],
      },
    },
    hosts: { type: 'array', items: { type: 'string' }, description: 'host names and rent:<card> entries the batch uses' },
    budget: {
      type: 'object',
      properties: {
        usd_total: { type: 'number' },
        usd_per_model: { type: 'number' },
        reserve_usd: { type: 'number' },
        already_spent_usd: { type: 'number' },
      },
      required: ['usd_total', 'usd_per_model', 'reserve_usd', 'already_spent_usd'],
    },
    stop: { type: 'boolean' },
    stop_reason: { type: 'string' },
    human_actions: { type: 'array', items: { type: 'string' } },
  },
  required: ['batch_id', 'models', 'hosts', 'budget', 'stop', 'stop_reason', 'human_actions'],
}
const SCHEDULE_SCHEMA = {
  type: 'object',
  properties: {
    lanes: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          lane: { type: 'string', description: 'host name, or "rent" for the single rental lane' },
          rental: { type: 'boolean' },
          engines: { type: 'array', items: { type: 'string' }, description: 'engine@version entries to create on this lane' },
          models: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                slug: { type: 'string' },
                host: { type: 'string' },
                moe: { type: 'boolean' },
                candidates: { type: 'array', items: { type: 'integer' } },
                next_stage: { type: 'string' },
                est_usd: { type: 'number' },
              },
              required: ['slug', 'host', 'moe', 'candidates', 'next_stage', 'est_usd'],
            },
          },
        },
        required: ['lane', 'rental', 'engines', 'models'],
      },
    },
    ready_to_emit: { type: 'array', items: { type: 'string' }, description: 'models whose quality stage is already done from an earlier run' },
    not_scheduled: {
      type: 'array',
      items: { type: 'object', properties: { slug: { type: 'string' }, reason: { type: 'string' } }, required: ['slug', 'reason'] },
    },
    stop: { type: 'boolean' },
    stop_reason: { type: 'string' },
    human_actions: { type: 'array', items: { type: 'string' } },
  },
  required: ['lanes', 'ready_to_emit', 'not_scheduled', 'stop', 'stop_reason', 'human_actions'],
}
const REPORT_SCHEMA = {
  type: 'object',
  properties: {
    table: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          slug: { type: 'string' },
          stage_reached: { type: 'string' },
          status: { type: 'string' },
          reason: { type: 'string' },
          options_emitted: { type: 'integer' },
          spend_usd: { type: 'number' },
        },
        required: ['slug', 'stage_reached', 'status', 'reason', 'options_emitted', 'spend_usd'],
      },
    },
    spend: {
      type: 'object',
      properties: {
        agents_usd: { type: 'number' },
        ledger_usd: { type: ['number', 'null'] },
        credit_usd: { type: ['number', 'null'] },
        gap_note: { type: 'string' },
      },
      required: ['agents_usd', 'ledger_usd', 'credit_usd', 'gap_note'],
    },
    human_actions: { type: 'array', items: { type: 'string' } },
    summary: { type: 'string' },
  },
  required: ['table', 'spend', 'human_actions', 'summary'],
}

// --------------------------------------------------------------------------- helpers
let spawned = 0
const results = []          // every RESULT_ITEM any agent returned
const humanActions = []
const notRun = []           // work refused by the cap or the budget, with reasons
const spendBySlug = {}
let spentUsd = 0

function record(res) {
  if (!res) return res
  for (const r of res.results || []) {
    results.push(r)
    spendBySlug[r.slug] = (spendBySlug[r.slug] || 0) + (r.spend_usd || 0)
  }
  spentUsd += res.spend_usd || 0
  for (const a of res.human_actions || []) humanActions.push(a)
  return res
}

async function spawn(role, prompt, opts) {
  if (spawned >= MAX_AGENTS) {
    notRun.push(`${opts.label}: agent cap ${MAX_AGENTS} reached`)
    log(`agent cap reached; not run: ${opts.label}`)
    return null
  }
  spawned += 1
  return agent(prompt, { agentType: role, ...opts })
}

function stageText(role, stage, slugs, extra) {
  return [
    `You are the ${role} for the runara-onboard batch in ${BATCH} (batch id ${batchId}).`,
    `Stage(s): ${stage}. Models: ${slugs.join(', ')}.`,
    EXECUTE
      ? 'Execute mode: ON. State each step\'s time and cost ceiling before starting it and stay inside it.'
      : 'Execute mode: OFF. Dry run: prepare and cost only, never pass --execute; report GPU work as planned.',
    extra || '',
    `Before each model, run \`python -m onboard status --batch ${batchId}\`. A stage already done: report it done with its existing outputs and do not redo it. A model whose earlier stages are not done or skipped: report it blocked with that reason.`,
    'Return one results entry per model per stage you handled, plus human_actions and any checklist items you could not tick.',
  ].join('\n')
}

const ok = (s) => s === 'done' || s === 'skipped'
function statusOf(res, slug, stage) {
  const hit = (res && res.results || []).find((r) => r.slug === slug && r.stage === stage)
  return hit ? hit.status : 'missing'
}
function chunks(list, n) {
  const out = []
  for (let i = 0; i < list.length; i += n) out.push(list.slice(i, i + n))
  return out
}

// --------------------------------------------------------------------------- plan
phase('Plan')
let batchId = BATCH.replace(/^.*\//, '').replace(/\.ya?ml$/, '')
const plan = await spawn('coordinator', [
  `Mode: PLAN. Batch file: ${BATCH}. Execute mode: ${EXECUTE ? 'ON' : 'OFF'}.`,
  'Read the batch, `python -m onboard hosts list` and `python -m onboard status --batch <id>`.',
  'Return every model with its next pending stage, the hosts the batch uses, the budget split (with at least 10 percent reserve and any spend already recorded for this batch), and stop=true only for a reason in your stop conditions.',
].join('\n'), { label: 'coordinator:plan', phase: 'Plan', schema: PLAN_SCHEMA })

if (!plan) return { error: 'the plan step did not return; nothing was started' }
batchId = plan.batch_id || batchId
for (const a of plan.human_actions) humanActions.push(a)
if (plan.stop) {
  return { batch: batchId, stopped_at: 'plan', reason: plan.stop_reason, human_actions: humanActions }
}

// Fit the batch under the agent cap before starting; defer the tail, loudly.
function estimate(m, lanes) {
  const c = Math.ceil(m / CHUNK)
  return 1 + 6 * c + 1 + lanes * 2 + c + m * 6 + 1   // m * 6 counts balance for every model (upper bound)
}
let models = plan.models.filter((m) => m.next_stage !== 'complete')
const laneGuess = Math.max(1, plan.hosts.length)
const deferred = []
while (models.length && estimate(models.length, laneGuess) > MAX_AGENTS) deferred.push(models.pop().slug)
if (deferred.length) {
  log(`deferred to a later run to stay under ${MAX_AGENTS} agents: ${deferred.join(', ')}`)
  humanActions.push(`Run the deferred models in a follow-up batch or with a higher maxAgents: ${deferred.join(', ')}`)
}
log(`${models.length} models, about ${estimate(models.length, laneGuess)} agents at most, ${EXECUTE ? 'execute' : 'dry run'}`)

const budget = plan.budget
const batchCeiling = () => Math.max(0, budget.usd_total - budget.reserve_usd - budget.already_spent_usd - spentUsd)
const modelCeiling = (slug) => Math.max(0, budget.usd_per_model - (spendBySlug[slug] || 0))

// --------------------------------------------------------------------------- analyse (CPU)
phase('Analyse')
const CPU_STAGES = [
  { role: 'intake-analyst', stage: 'resolve, intake', extra: 'Resolve and intake only; downloads happen later on the GPU host.' },
  { role: 'fit-planner', stage: 'fit' },
  { role: 'engine-scout', stage: 'support', extra: 'Run `python -m onboard versions verify` once, then `support <slug> --from-source` per model. In-env checks happen later on hosts.' },
  { role: 'kernel-selector', stage: 'kernels', extra: 'Put every missing Layer 1 sweep worth running in human_actions with its sweep config path.' },
  { role: 'moe-balancer', stage: 'balance', extra: 'Analysis only: dense models skipped; for MoE models write the measurement plan and memory cost. The gamma measurement itself happens in the Measure phase; report MoE models as planned here.' },
  { role: 'fit-planner', stage: 'candidates' },
]
const modelChunks = chunks(models.map((m) => m.slug), CHUNK)
await pipeline(
  modelChunks,
  ...CPU_STAGES.map((s) => async (_prev, chunk, i) =>
    record(await spawn(s.role, stageText(s.role, s.stage, chunk, s.extra), {
      label: `${s.role}:${s.stage.split(',')[0]}:chunk${i + 1}`,
      phase: 'Analyse',
      schema: STAGE_SCHEMA,
    }))),
)

// --------------------------------------------------------------------------- schedule
// Barrier on purpose: packing models onto hosts needs every model's candidates.
phase('Schedule')
const schedule = await spawn('coordinator', [
  `Mode: SCHEDULE. Batch file: ${BATCH} (id ${batchId}). Execute mode: ${EXECUTE ? 'ON' : 'OFF'}.`,
  `Models in this run: ${models.map((m) => m.slug).join(', ')}.`,
  'Read each model\'s candidates.json and fit.json and `python -m onboard status`.',
  'Build lanes: one per owned host the batch names, plus one single "rent" lane for every rent:<card> entry (one rental at a time).',
  'Order models in a lane so each engine is created once. Leave out models with zero candidates (not_scheduled, with the reason).',
  `Batch budget left for GPU work: $${batchCeiling().toFixed(2)}; per model: $${budget.usd_per_model}. Give each model an est_usd.`,
  'List models whose quality stage is already done (from an earlier run) in ready_to_emit.',
].join('\n'), { label: 'coordinator:schedule', phase: 'Schedule', schema: SCHEDULE_SCHEMA })

if (!schedule) return { batch: batchId, stopped_at: 'schedule', results, human_actions: humanActions, not_run: notRun }
for (const a of schedule.human_actions) humanActions.push(a)
for (const n of schedule.not_scheduled) notRun.push(`${n.slug}: not scheduled: ${n.reason}`)

// --------------------------------------------------------------------------- measure (GPU), one lane per host
const GPU_SEQUENCE = [
  { role: 'launch-tester', stage: 'launch' },
  { role: 'moe-balancer', stage: 'balance', moeOnly: true, extra: 'Measure gamma on the launched candidate with expert-load logging, then finish the balance stage.' },
  { role: 'config-tuner', stage: 'tune' },
  { role: 'benchmarker', stage: 'bench' },
  { role: 'quality-gate', stage: 'quality' },
]
const measured = {}   // slug -> last stage status chain

async function runLane(lane) {
  const ph = 'Measure'
  const slugs = lane.models.map((m) => m.slug)
  const where = lane.rental ? 'the rental lane (through ../runara-bench, one instance at a time)' : `host ${lane.lane}`

  const env = record(await spawn('env-builder', stageText('env-builder', 'hosts check, env create', slugs,
    `Prepare ${where}. Engines: ${lane.engines.join(', ')}. Ceiling for this step: $${Math.min(batchCeiling(), 25).toFixed(2)}.`),
  { label: `env-builder:${lane.lane}`, phase: ph, schema: STAGE_SCHEMA }))
  if (!env || env.results.some((r) => r.status === 'failed' || r.status === 'blocked')) {
    notRun.push(`lane ${lane.lane}: host not ready; models ${slugs.join(', ')} not measured`)
    return
  }

  const dl = record(await spawn('intake-analyst', stageText('intake-analyst', 'download', slugs,
    `Download on ${where}, one model at a time. Ceiling: $${Math.min(batchCeiling(), 10 * slugs.length).toFixed(2)}.`),
  { label: `intake-analyst:download:${lane.lane}`, phase: ph, schema: STAGE_SCHEMA }))

  for (const m of lane.models) {
    if (!ok(statusOf(dl, m.slug, 'download'))) { measured[m.slug] = 'download not done'; continue }
    for (const step of GPU_SEQUENCE) {
      if (step.moeOnly && !m.moe) continue
      const ceiling = Math.min(modelCeiling(m.slug), batchCeiling())
      if (ceiling <= 0) {
        notRun.push(`${m.slug}: ${step.stage} not run: budget (model $${(spendBySlug[m.slug] || 0).toFixed(2)} spent)`)
        measured[m.slug] = `budget stop before ${step.stage}`
        break
      }
      const res = record(await spawn(step.role, stageText(step.role, step.stage, [m.slug],
        `${where}. Candidates: ${m.candidates.join(', ')}. Ceiling for this step: $${ceiling.toFixed(2)}. ${step.extra || ''}`),
      { label: `${step.role}:${m.slug}`, phase: ph, schema: STAGE_SCHEMA }))
      const s = statusOf(res, m.slug, step.stage)
      measured[m.slug] = `${step.stage} ${s}`
      if (!ok(s)) break
    }
  }
}

if (EXECUTE) {
  phase('Measure')
  // Lanes are different hosts (and one shared rental lane), so they may run side by side.
  await parallel(schedule.lanes.map((lane) => () => runLane(lane)))
} else {
  log('dry run: GPU lanes not started')
  humanActions.push(`Approve GPU work, then rerun onboard-batch with {"batch": "${BATCH}", "execute": true}. Planned lanes: ${schedule.lanes.map((l) => `${l.lane} (${l.models.length} models, est $${l.models.reduce((a, m) => a + m.est_usd, 0).toFixed(2)})`).join('; ')}`)
}

// --------------------------------------------------------------------------- publish
phase('Publish')
const qualityDone = new Set(schedule.ready_to_emit)
for (const r of results) if (r.stage === 'quality' && ok(r.status)) qualityDone.add(r.slug)
const toEmit = [...qualityDone]

if (toEmit.length) {
  const emitted = await pipeline(
    chunks(toEmit, CHUNK),
    async (_prev, chunk, i) => record(await spawn('catalog-publisher', stageText('catalog-publisher', 'emit', chunk,
      'Put the seeding command for each model in human_actions; never run it.'),
    { label: `catalog-publisher:chunk${i + 1}`, phase: 'Publish', schema: STAGE_SCHEMA })),
    async (emitRes, chunk) => parallel(chunk
      .filter((slug) => statusOf(emitRes, slug, 'emit') === 'done')
      .map((slug) => async () => record(await spawn('verifier', stageText('verifier', 'review', [slug],
        'Adversarial review. Set review done only if every checklist item passes; otherwise send the responsible stage back to failed with the reason.'),
      { label: `verifier:${slug}`, phase: 'Publish', schema: STAGE_SCHEMA })))),
  )
  log(`emit and review ran for ${toEmit.length} model(s) in ${emitted.length} chunk(s)`)
} else {
  log('nothing ready to emit')
}

// --------------------------------------------------------------------------- report
phase('Report')
const report = await spawn('coordinator', [
  `Mode: REPORT. Batch ${batchId} (${BATCH}). Execute mode: ${EXECUTE ? 'ON' : 'OFF'}.`,
  'Set models stopped by budget to blocked with "budget" through the state CLI. Reconcile spend with the runara-bench ledger and CLI credit if rentals ran.',
  'Results from this run (JSON):',
  JSON.stringify({ results, measured, not_run: notRun, deferred, human_actions: humanActions, agents_spent_usd: spentUsd }),
].join('\n'), { label: 'coordinator:report', phase: 'Report', schema: REPORT_SCHEMA })

return {
  batch: batchId,
  execute: EXECUTE,
  agents_spawned: spawned,
  agent_cap: MAX_AGENTS,
  deferred,
  not_run: notRun,
  report,
  human_actions: [...new Set([...(report ? report.human_actions : []), ...humanActions])],
}
