// Runs .claude/workflows/onboard-batch.js with stub agents, no network, no GPU.
// The workflow runtime executes the script body inside an async function with
// agent/parallel/pipeline/phase/log/args as globals; this harness does the same.
// Usage: node tests/workflow_harness.mjs <models> <execute 0|1> [maxAgents] [benchSpendUsd] [failEngine]
// Prints one JSON line: {spawned, roles, result}.
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'

const here = dirname(fileURLToPath(import.meta.url))
const src = readFileSync(join(here, '..', '.claude', 'workflows', 'onboard-batch.js'), 'utf8')
  .replace('export const meta =', 'const meta =')

const nModels = Number(process.argv[2] || 15)
const execute = process.argv[3] === '1'
const maxAgents = process.argv[4] ? Number(process.argv[4]) : undefined
const benchSpend = process.argv[5] ? Number(process.argv[5]) : 1.5
const failEngine = process.argv[6] || ''   // an engine whose env create fails (others succeed)
const rentHosts = ['rent:nvidia-h100-80gb-hbm3', 'rent:nvidia-rtx-pro-6000-blackwell-server-edition'].slice(0, Number(process.env.HARNESS_RENT_CARDS || 1))
const slugs = Array.from({ length: nModels }, (_, i) => `model-${i + 1}`)
const calls = []
const prompts = []

function stageResult(prompt, role) {
  const models = (prompt.match(/Models: (.*)/) || [, ''])[1].replace(/\.$/, '').split(', ').filter(Boolean)
  const stages = (prompt.match(/Stage\(s\): (.*?)\./) || [, ''])[1].split(', ').map((s) => s.trim())
  const results = []
  const engines = ((prompt.match(/Engines: (.*?)\. /) || [, ''])[1]).split(', ').filter(Boolean)
  for (const slug of models) for (const stage of stages) {
    const names = stage === 'env create' ? engines.map((e) => `env create:${e}`) : [stage]
    for (const stageName of names) {
      const failed = failEngine && stageName === `env create:${failEngine}`
      results.push({ slug, stage: stageName, status: failed ? 'failed' : 'done', outputs: [], spend_usd: role === 'benchmarker' ? benchSpend : 0,
        blocked_reason: failed ? 'stub: env failed' : '', findings: [] })
    }
  }
  return { role, results, spend_usd: results.reduce((a, r) => a + r.spend_usd, 0), human_actions: [], checklist_failed: [] }
}

async function agent(prompt, opts) {
  calls.push(opts.label)
  prompts.push(prompt)
  const role = opts.agentType
  if (role === 'coordinator' && prompt.startsWith('Mode: PLAN')) {
    return {
      batch_id: 'test-batch', hosts: ['h100-a', ...rentHosts],
      models: slugs.map((slug) => ({ slug, repo: `org/${slug}`, next_stage: 'resolve' })),
      budget: { usd_total: 150, usd_per_model: 15, reserve_usd: 15, already_spent_usd: 0 },
      stop: false, stop_reason: '', human_actions: [],
    }
  }
  if (role === 'coordinator' && prompt.startsWith('Mode: SCHEDULE')) {
    const inRun = (prompt.match(/Models in this run: (.*)\./) || [, ''])[1].split(', ')
    const half = Math.ceil(inRun.length / 2)
    const lane = (name, rental, list) => ({
      lane: name, rental, engines: ['vllm@0.34.0', 'trtllm@1.3.0rc16'],
      models: list.map((slug, i) => ({ slug, host: name, moe: i % 2 === 0, candidates: [0, 1], next_stage: 'download', est_usd: 5 })),
    })
    return { lanes: [lane('h100-a', false, inRun.slice(0, half)), lane('rent', true, inRun.slice(half))], ready_to_emit: [], not_scheduled: [], stop: false, stop_reason: '', human_actions: [] }
  }
  if (role === 'coordinator') {
    return { table: [], spend: { agents_usd: 0, ledger_usd: null, credit_usd: null, gap_note: '' }, human_actions: [], summary: 'ok' }
  }
  return stageResult(prompt, role)
}
async function parallel(thunks) { return Promise.all(thunks.map((t) => t().catch(() => null))) }
async function pipeline(items, ...stages) {
  return Promise.all(items.map(async (item, i) => {
    let prev = item
    for (const s of stages) { try { prev = await s(prev, item, i) } catch (e) { return null } }
    return prev
  }))
}
const phase = () => {}
const log = () => {}
const args = { batch: 'batches/test-batch.yaml', execute, ...(maxAgents ? { maxAgents } : {}) }

const run = new Function('agent', 'parallel', 'pipeline', 'phase', 'log', 'args',
  `return (async () => {\n${src}\n})()`)
const result = await run(agent, parallel, pipeline, phase, log, args)
const roles = {}
for (const c of calls) { const r = c.split(':')[0]; roles[r] = (roles[r] || 0) + 1 }
console.log(JSON.stringify({ spawned: calls.length, roles, labels: calls, prompts, result }))
