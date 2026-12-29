import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { fileURLToPath, URL } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)),
  configFile: false,
  server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  optimizeDeps: { noDiscovery: true },
})
after(() => server.close())
const { cachesForObjective, dpoBatchDefaults, dpoBatchPlan, jobDraft, trainingJobRequest, versionsForCache } =
  await server.ssrLoadModule('/src/training/jobs.ts')
const { default: CreateJobDialog } = await server.ssrLoadModule('/src/training/CreateJobDialog.tsx')
const { DpoReference } = await server.ssrLoadModule('/src/training/DpoFields.tsx')
const { default: DpoMetrics, DpoTable } = await server.ssrLoadModule('/src/training/DpoMetrics.tsx')
const { dpoSteps, trendPlot, nearestIndex } = await server.ssrLoadModule('/src/training/dpoTrendData.ts')
const { default: JobOutputs } = await server.ssrLoadModule('/src/training/JobOutputs.tsx')
const { default: JobParamsDialog } = await server.ssrLoadModule('/src/training/JobParamsDialog.tsx')
const { serviceError, subscribeLanguage } = await server.ssrLoadModule('/src/i18n.ts')
const render = (component, props) => renderToStaticMarkup(createElement(component, props))
const sft = {
  id: 'sft-cache', cache_type: 'train_feature', status: 'ready', item_count: 1024,
  backend_id: 'diffsynth_studio', model_id: 'h3', resolution_profile: '1080p_ar',
}
const rl = { ...sft, id: 'rl-cache', dataset_id: 'ds1', dataset_purpose: 'preference' }
const version = { id: 'v2', display_name: 'New reverse', pair_count: 512, created_at: '2026-12-20T00:00:00Z' }
const dataset = { id: 'ds1', purpose: 'preference', preference_versions: [version, { ...version, id: 'v1', display_name: 'Old' }] }
const props = { plugins: { backends: [] }, caches: [rl, sft], datasets: [dataset], valPromptSets: [] }
const dpo = { objective: 'flow_dpo' }
const renderForm = (draft, options = {}) => render(CreateJobDialog, { ...props, draft, ...options })
const masked = { ...rl, id: 'masked-cache', dataset_id: 'ds2' }
const maskedVersion = {
  ...version, id: 'pv_masked', mask_count: 400, display_name: 'Imported pairs',
  group_id: 'md_1', group_ids: ['md_1'], source_checkpoint_id: null, model_id: 'h3',
}
const maskSet = { ...dataset, id: 'ds2', mask_count: 400, preference_versions: [maskedVersion] }
const mixed = { caches: [masked, rl, sft], datasets: [maskSet, dataset] }

test('Mask DPO isolates caches and versions, validates ratios and requires a reference', () => {
  for (const [objective, expected] of [['sft', sft], ['flow_dpo', rl], ['mask_dpo', masked]]) {
    assert.deepEqual(cachesForObjective(mixed.caches, objective, mixed.datasets), [expected])
  }
  assert.doesNotMatch(renderForm(dpo, mixed), /masked-cache|Imported pairs|局部损失比例/)
  const form = { objective: 'mask_dpo' }
  const html = renderForm(form, mixed)
  assert.match(html, /masked-cache.*Imported pairs/s)
  assert.match(html, /局部 80% · 整图 20%/)
  assert.match(html, /400 对有掩码 · 112 对无掩码/)
  assert.match(html, /请选择用于 DPO 训练的原生 LoRA 检查点.*type="submit" disabled=""/s)
  assert.doesNotMatch(html, /rl-cache|sft-cache|New reverse|沿用出图权重/)
  const ready = { ...form, dpo_checkpoint_id: 'cp' }
  for (const ratio of [0, '0.45', 1]) {
    assert.match(renderForm({ ...ready, dpo_mask_ratio: ratio }, mixed), /type="submit">开始训练/)
  }
  for (const change of [{ train_cache_id: 'rl-cache' }, { preference_version_id: 'v2' },
    ...['', '1e500', -0.01, 1.01].map(dpo_mask_ratio => ({ dpo_mask_ratio }))]) {
    assert.match(renderForm({ ...ready, ...change }, mixed), /type="submit" disabled=""/)
  }
})

test('SFT and DPO isolate ready caches, including legacy SFT caches, and filter by version identity', () => {
  const caches = [sft, rl, { ...rl, id: 'building', status: 'building' }, { ...rl, id: 'other', backend_id: 'other' }]
  assert.deepEqual(cachesForObjective(caches, 'sft'), [sft])
  assert.deepEqual(cachesForObjective(caches, 'flow_dpo'), [rl])
  assert.deepEqual(versionsForCache(rl, [dataset]), dataset.preference_versions)
  assert.deepEqual(versionsForCache(sft, [dataset]), [])
  assert.deepEqual(versionsForCache(rl, [{ ...dataset, id: 'foreign' }]), [])
  assert.deepEqual(versionsForCache({ ...rl, item_count: 1022 }, [dataset]), [])
  const sourced = { ...dataset, preference_versions: [{ ...version, model_id: rl.model_id }] }
  assert.deepEqual(versionsForCache(rl, [sourced]), sourced.preference_versions)
  assert.deepEqual(versionsForCache({ ...rl, model_id: 'wrong-base' }, [sourced]), [])
  const html = renderForm({})
  assert.match(html, /value="sft" selected=""/)
  assert.match(html, /sft-cache/)
  assert.doesNotMatch(html, /rl-cache|New reverse|DPO β/)
})

test('DPO selects the pinned version and defaults to one pair per node in low-memory mode', () => {
  const html = renderForm({ ...dpo, preference_version_id: 'v1' })
  assert.match(html, /rl-cache/)
  assert.doesNotMatch(html, /sft-cache|LoRA Rank|训练镜像支持的批量|training-adapter-select/)
  assert.match(html, /value="v1" selected="">Old/)
  assert.match(html, /value="low_memory" selected=""/)
  assert.match(html, /value="standard"/)
  assert.match(html, /每机 1 对 × 2 台 × 累积 4 次 = 每次更新 8 对/)
  assert.match(html, /每轮使用 512 对，舍弃 0 对，更新 64 步/)
  assert.match(html, /value="1000"/)
  assert.match(html, /value="0.000001"/)
  assert.match(html, /type="submit">开始训练/)
  assert.match(renderForm(dpo, { cluster: { agent_online: true, nodes: [] } }), /1 台 × 累积 8 次/)
  assert.match(renderForm({ ...dpo, dpo_mode: 'standard' }), /value="standard" selected=""/)
})

test('stale versions, invalid beta and incomplete DPO updates cannot start', () => {
  for (const change of [
    { preference_version_id: 'unknown' }, { train_cache_id: 'sft-cache' },
    { dpo_anchor_ratio: -0.1 }, { dpo_anchor_ratio: 1.2 }, { dpo_anchor_ratio: '' },
    { dpo_beta: 0 }, { dpo_beta: -2 }, { dpo_beta: '1e500' }, { gradient_accumulation_steps: 0 },
  ]) assert.match(renderForm({ ...dpo, ...change }), /type="submit" disabled=""/)
  const small = {
    caches: [{ ...rl, item_count: 2 }],
    datasets: [{ ...dataset, preference_versions: [{ ...version, pair_count: 1 }] }],
  }
  assert.match(renderForm(dpo, small), /每机 1 对 × 1 台 × 累积 1 次 = 每次更新 1 对/)
  assert.match(renderForm({ ...dpo, dual_node: true }, small), /偏好对不足.*type="submit" disabled=""/s)
  assert.deepEqual(dpoBatchDefaults(4, true), { dual_node: true, gradient_accumulation_steps: 2 })
  assert.equal(dpoBatchPlan(1, true, 1), null)
  assert.equal(dpoBatchPlan(7, true, 4), null)
  assert.deepEqual(dpoBatchPlan(19, true, 4), { pairsPerStep: 8, stepsPerEpoch: 2, dropped: 3 })
})

const job = {
  id: 'job1', display_name: 'DPO job', status: 'failed', target_nodes: ['spark-0', 'spark-1'],
  backend_id: rl.backend_id, train_cache_id: rl.id, init_checkpoint_id: 'parent',
  spec: {
    model_weights: { training_adapter: 'redacted.safetensors' },
    preference: { version_id: 'v1', pair_count: 512, reference_checkpoint_id: 'reference-sft' },
    training: { ...dpo, dpo_mode: 'standard', dpo_beta: 250, gradient_accumulation_steps: 4, learning_rate: 1e-6 },
  },
}

test('Mask DPO uses flow_dpo on the wire, preserves zero on clone and never leaks into other tasks', () => {
  const task = { ...job, train_cache_id: masked.id, spec: {
    ...job.spec,
    preference: { ...job.spec.preference, mask_count: 400, version_id: maskedVersion.id },
    training: { ...job.spec.training, dpo_mask_ratio: 0 },
  } }
  const clone = jobDraft(task)
  assert.equal(clone.objective, 'mask_dpo')
  assert.equal(clone.dpo_mask_ratio, 0)
  assert.match(renderForm(clone, mixed), /局部 0% · 整图 100%/)
  assert.match(render(JobParamsDialog, { job: task, loraAssets: [] }), /Mask DPO.*有掩码的配对.*400.*局部损失比例.*>0</s)
  const request = overrides => trainingJobRequest({ ...clone, ...overrides }, '', job.target_nodes)
  assert.equal(request().training.objective, 'flow_dpo')
  assert.equal(request().training.dpo_mask_ratio, 0)
  assert.equal(request({ dpo_mask_ratio: '0.65' }).training.dpo_mask_ratio, 0.65)
  assert.equal(request({ dpo_mask_ratio: undefined }).training.dpo_mask_ratio, 0.8)
  for (const objective of ['flow_dpo', 'sft']) assert.ok(!('dpo_mask_ratio' in request({ objective }).training))
  assert.ok(!('dpo_mask_ratio' in jobDraft(task, { id: 'cp', step: 1 })))
})

test('cloning DPO preserves the version and cannot send manual LoRA overrides or leak DPO into SFT', () => {
  const clone = jobDraft(job)
  assert.equal(clone.objective, 'flow_dpo')
  assert.equal(clone.preference_version_id, 'v1')
  const request = trainingJobRequest({
    ...clone, micro_batch_size: 2, caption_dropout: 0.08, timestep_weighting: 'bell', training_adapter: 'redacted.safetensors',
  }, '', job.target_nodes)
  assert.equal(request.preference_version_id, 'v1')
  assert.equal(request.model_precision, 'bf16')
  assert.equal(request.training_adapter, null)
  assert.equal(request.init_checkpoint_id, 'reference-sft')
  for (const key of ['parent_job_id', 'lora']) assert.ok(!(key in request))
  for (const [key, value] of Object.entries({
    ...dpo, dpo_mode: 'standard', dpo_beta: 250, micro_batch_size: 1, timestep_weighting: 'uniform', caption_dropout: 0,
  })) assert.equal(request.training[key], value)
  const child = jobDraft(job, { id: 'cp1', step: 16 })
  assert.equal(child.train_cache_id, '')
  const body = trainingJobRequest({ ...child, train_cache_id: sft.id }, '', job.target_nodes)
  assert.equal(body.init_checkpoint_id, 'cp1')
  assert.equal(body.parent_job_id, job.id)
  assert.ok(body.lora)
  assert.ok(!('preference_version_id' in body))
  for (const key of ['objective', 'dpo_mode', 'dpo_beta']) assert.ok(!(key in body.training))
})

test('merged versions require an explicit reference and new policies warn about the new round', () => {
  const merged = { ...version, group_ids: ['g1', 'g2'], source_checkpoint_id: null }
  const data = { datasets: [{ ...dataset, preference_versions: [merged] }] }
  assert.match(renderForm(dpo, data), /请选择用于 DPO 训练的原生 LoRA 检查点.*type="submit" disabled=""/s)
  const target = { id: 'target', job_name: 'Style B', step: 42, objective: 'flow_dpo', sha256: 'c'.repeat(64) }
  const form = { ...jobDraft(job), dpo_checkpoint_id: 'target', preference_version_id: version.id }
  const html = render(DpoReference, { form, version: merged, checkpoints: { items: [target] } })
  assert.match(html, /selected="">Style B · DPO · s42/)
  assert.match(html, /避免目标风格偏移/)
  assert.match(html, /新一轮的冻结参考/)
  const request = trainingJobRequest(form, '', job.target_nodes)
  assert.equal(request.init_checkpoint_id, 'target')
  assert.equal(request.train_cache_id, rl.id)
  assert.equal(request.preference_version_id, 'v2')
  const auto = trainingJobRequest({ ...form, dpo_checkpoint_id: '' }, '', job.target_nodes)
  assert.ok(!('init_checkpoint_id' in auto))
  assert.match(renderForm(dpo, { datasets: [{ ...dataset, preference_versions: [
    { ...version, source_checkpoint_id: 'from-source', source_lora_name: 'Style A' },
  ] }] }), /沿用出图权重 · Style A/)
})

test('rotation and anchor are opt-in, clone correctly and never leak into SFT', () => {
  const opts = { dpo_timestep_sampling: 'stratified', dpo_anchor_ratio: 0.1 }
  const clone = jobDraft({ ...job, spec: { ...job.spec, training: { ...job.spec.training, ...opts } } })
  assert.match(renderForm(clone), /value="stratified" selected=""/)
  const request = trainingJobRequest(clone, '', job.target_nodes)
  const sft = trainingJobRequest({ ...clone, objective: 'sft' }, '', job.target_nodes)
  for (const [name, value] of Object.entries(opts)) {
    assert.equal(request.training[name], value)
    assert.ok(!(name in sft.training))
  }
  assert.match(renderForm(dpo), /value="uniform" selected=""/)
})

function metric(step, pairs = 8, positive = 0.5, extra = {}) {
  const values = { pairs, loss: 0.7, delta_chosen: 0, delta_rejected: 0.01, margin: 0.01,
    positive_fraction: positive, saturated_fraction: 0, anchor_loss: 0 }
  return { step, loss: 0.7, dpo: { ...values, grad_norm: 2, clip_factor: 0.5, clipped: true,
    by_bin: [values, ...Array(5).fill({ pairs: 0 })],
    by_type: { repair: values, original: { pairs: 0 }, unknown: { pairs: 0 } }, ...extra } }
}

test('DPO defaults to four linked charts without a second loss chart, including single-step data', () => {
  assert.equal(render(DpoMetrics, { metrics: [{ step: 1 }] }), '')
  const html = render(DpoMetrics, { metrics: [metric(42)] })
  assert.match(html, /role="switch" aria-label="表格视图"/)
  assert.equal(html.match(/role="slider"/g).length, 4)
  assert.equal(html.match(/aria-valuenow="42"/g).length, 4)
  assert.match(html, /左轴 正向占比, 右轴 饱和占比/)
  assert.match(html, /左轴 Δ Chosen, 右轴 Δ Rejected/)
  assert.match(html, /左轴 梯度范数, 右轴 裁剪倍率/)
  assert.match(html, /left:50%/)
  assert.doesNotMatch(html, /<table|Loss|NaN|Infinity/)
})

test('DPO metrics weight groups by pair count and leave empty bins blank', () => {
  const rows = dpoSteps([metric(1, 1, 0), metric(2, 3, 1)])
  const html = render(DpoTable, { rows, windowSize: 10, end: 2 })
  assert.match(html, /精修正例.*75\.0%/)
  assert.match(html, /k = 5.*—/)
  assert.doesNotMatch(html, /NaN|Infinity/)
})

test('table windows end at the chosen step and average gradients per optimizer update', () => {
  const rows = dpoSteps(Array.from({ length: 13 }, (_, i) => metric(i + 1, i + 1, 0.5, { grad_norm: i + 1 })))
  const view = windowSize => render(DpoTable, { rows, windowSize, end: 12 })
  assert.match(view(10), /Step 3 – 12.*梯度范数 <b>7.50.*总体<\/th><td>75<\/td>/)
  assert.match(view(1), /Step 12.*总体<\/th><td>12<\/td>/)
  assert.match(view(0), /Step 1 – 12.*总体<\/th><td>78<\/td>/)
  assert.doesNotMatch(view(0), /来源未知/)
})

test('trend axes share the delta zero line and project global gradients independently of the group', () => {
  const rows = dpoSteps([metric(1, 8, 0.5, { delta_chosen: -0.03, delta_rejected: 0.01, grad_norm: 40, clip_factor: 0.02 })])
  const [margin, fractions, deltas, gradients] = trendPlot(rows, 'overall').panels
  assert.equal(margin.length, 1)
  assert.deepEqual(fractions.map(s => s.ys[0]), [50, 100])
  assert.deepEqual(deltas[0].labels, deltas[1].labels)
  assert.equal(deltas[0].labels[2], '0')
  assert.ok(deltas[0].ys[0] > 50 && deltas[1].ys[0] < 50)
  assert.deepEqual(gradients.map(s => s.labels.at(-1)), ['40', '0.02×'])
  assert.deepEqual(gradients.map(s => s.ys[0]), [0, 0])
  assert.deepEqual(trendPlot(rows, 5).panels[3], gradients)
  assert.deepEqual(trendPlot(rows, 'original').panels[0][0].ys, [null])
})

test('empty bins and missing steps break the line, but genuine zeros stay visible', () => {
  const missing = metric(2)
  missing.dpo.by_bin.reverse()
  const rows = dpoSteps([metric(1), missing, metric(3), { step: 4 }, metric(5), metric(6)])
  const { xs, panels } = trendPlot(rows, 0)
  assert.deepEqual(xs, [0, 20, 40, 80, 100])
  assert.equal(nearestIndex(xs, 59), 2)
  assert.equal(nearestIndex(xs, 61), 3)
  assert.equal(panels[0][0].path.match(/M/g).length, 3)
  assert.deepEqual(panels[1][1].ys, [100, null, 100, 100, 100])
  assert.equal(trendPlot(rows, 'unknown').panels[0][0].path, '')
})

test('only unpublished, interrupted DPO jobs with an available policy checkpoint offer a warm start', () => {
  const output = (overrides = {}, checkpoint = {}) => render(JobOutputs, { detail: {
    job: { ...job, ...overrides }, samples: [], checkpoints: [{ id: 'cp1', step: 8, epoch: 1, ...checkpoint }],
  } })
  assert.match(output(), /仅权重热启动/)
  assert.match(output(), /新建 SFT 子任务/)
  assert.doesNotMatch(output({ status: 'running' }), /仅权重热启动/)
  assert.doesNotMatch(output({ last_published_step: 0 }), /仅权重热启动/)
  assert.doesNotMatch(output({}, { is_pruned: 1 }), /仅权重热启动/)
  assert.doesNotMatch(output({ spec: {} }), /仅权重热启动/)
})

test('English DPO fields, parameters and service errors use pair units', () => {
  const browser = new globalThis.EventTarget()
  browser.navigator = { languages: ['en-US'] }
  globalThis.window = browser
  const unsubscribe = subscribeLanguage(() => {})
  try {
    assert.match(renderForm(dpo), /8 pairs per update/)
    assert.match(renderForm({ objective: 'mask_dpo' }, mixed), /Regional 80% · Full image 20%/)
    assert.match(serviceError('p000002 的 mask 必须为非全黑的 8 位单通道灰度 PNG'), /p000002 · mask.*8-bit grayscale PNG/)
    assert.match(serviceError('pairs.jsonl 第 3 行 的 mask 文件不存在、重复引用或格式不支持'), /mask file on pairs.jsonl line 3/)
    const html = render(JobParamsDialog, { job, loraAssets: [] })
    assert.match(html, /Frozen reference checkpoint.*reference-sft/s)
    assert.match(html, /Pairs per update/)
    assert.match(serviceError('DPO 所需的原生 Checkpoint 不可用或来源不匹配'), /native checkpoint/)
  } finally {
    browser.navigator.languages = ['zh-CN']
    browser.dispatchEvent(new globalThis.Event('languagechange'))
    unsubscribe()
    delete globalThis.window
  }
})
