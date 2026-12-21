import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { fileURLToPath, URL, URLSearchParams } from 'node:url'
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

const { batchParams, epochPlan, extractJobParams, jobDraft, trainingJobRequest } = await server.ssrLoadModule('/src/training/jobs.ts')
const { default: BatchFields, batchSizesPath, trainingBatch } = await server.ssrLoadModule('/src/training/BatchFields.tsx')
const { default: CreateJobDialog } = await server.ssrLoadModule('/src/training/CreateJobDialog.tsx')
const { default: JobParamsDialog } = await server.ssrLoadModule('/src/training/JobParamsDialog.tsx')
const { subscribeLanguage, serviceError } = await server.ssrLoadModule('/src/i18n.ts')
const single = ['spark-0']
const dual = ['spark-0', 'spark-1']
const supported = { micro_batch_sizes: [1, 2], image_digest: 'sha256:' + 'a'.repeat(64) }
const cache = { id: 'cache', backend_id: 'diffsynth_studio', cache_type: 'train_feature', status: 'ready', item_count: 9210 }

test('the batch plan uses full optimizer windows across single and dual node configurations', () => {
  for (const [nodes, size, accumulation] of [[single, 1, 8], [single, 2, 4], [dual, 1, 4], [dual, 2, 2]]) {
    const batch = batchParams(size, accumulation, nodes)
    assert.equal(batch.globalBatch, 8)
    assert.deepEqual(epochPlan(batch, 9210), {
      steps: 1151, effective: 8, accumulation, used: 9208, dropped: 2, repeated: 0,
    })
    assert.deepEqual(new URLSearchParams(batchSizesPath('c/1', 'h3', nodes).split('?')[1]).getAll('target_nodes'), nodes)
  }
  assert.equal(epochPlan(batchParams(2, 3, dual), 0), null)
  assert.equal(epochPlan(batchParams(2, 3, dual), 3), null)
  assert.deepEqual(epochPlan(batchParams(2, 3, dual), 11), {
    steps: 1, effective: 8, accumulation: 2, used: 8, dropped: 3, repeated: 0,
  })
  assert.equal(epochPlan(batchParams(1, 4, dual), 1).repeated, 1)
})

test('only verified sizes can submit and invalid accumulation or stale nodes block creation', () => {
  const two = batchParams(2, 2, dual)
  assert.equal(trainingBatch(two, 9210, supported).blocked, false)
  assert.equal(trainingBatch(two, 3, supported).blocked, true)
  assert.equal(trainingBatch(two, 9210, supported, 'offline').error, 'offline')
  for (const sizes of [undefined, { ...supported, image_digest: '' }, { ...supported, micro_batch_sizes: [1] }]) {
    const state = trainingBatch(two, 9210, sizes)
    assert.equal(state.blocked, true)
    assert.deepEqual(state.options, [1])
    assert.equal(state.microBatch, 2)
    assert.equal(trainingBatch(batchParams(1, 4, dual), 9210, sizes).blocked, false)
  }
  for (const invalid of [0, -1, 1.5, NaN, 257]) {
    assert.equal(trainingBatch(batchParams(1, invalid, dual), 9210, supported).blocked, true)
    assert.equal(trainingBatch(batchParams(invalid, 4, dual), 9210, supported).blocked, true)
  }
})

test('copy and checkpoint drafts retain the submitted batch, nodes and learning rate', () => {
  const job = {
    id: 'job', display_name: 'test', target_nodes: single, train_cache_id: cache.id,
    spec: { training: { micro_batch_size: 2, gradient_accumulation_steps: 5, learning_rate: 0.00001 } },
  }
  for (const checkpoint of [undefined, { id: 'checkpoint', step: 12 }]) {
    const draft = jobDraft(job, checkpoint)
    assert.equal(draft.init_checkpoint_id, checkpoint?.id ?? null)
    assert.equal(draft.dual_node, false)
    const payload = trainingJobRequest(draft, '', draft.dual_node ? dual : single)
    assert.equal(payload.train_cache_id, cache.id)
    assert.equal(payload.training.micro_batch_size, 2)
    assert.equal(payload.training.gradient_accumulation_steps, 5)
    assert.equal(payload.training.learning_rate, 0.00001)
    assert.equal(extractJobParams(job).globalBatch, 10)
  }
  const legacy = { ...job, target_nodes: [], spec: { target_nodes: dual, training: { gradient_accumulation_steps: 3 } } }
  assert.equal(jobDraft(legacy).micro_batch_size, 1)
  assert.equal(jobDraft(legacy).dual_node, true)
  assert.equal(extractJobParams(legacy).globalBatch, 6)
})

test('the form defaults to one image per node and keeps stale choices visible until changed', () => {
  const render = (draft, cluster) => renderToStaticMarkup(createElement(CreateJobDialog, {
    draft, cluster, caches: [cache], datasets: [], valPromptSets: [], plugins: { backends: [] },
  }))
  assert.match(render({}), /每机 1 张 × 2 台 × 累积 4 次 = 每次更新 8 张/)
  assert.match(render({}), /每轮使用 9,208 张，舍弃 2 张，更新 1,151 步。3 轮共 3,453 步/)
  assert.match(render({ dual_node: false }), /每机 1 张 × 1 台 × 累积 4 次 = 每次更新 4 张/)
  assert.match(render({ micro_batch_size: 2 }), /正在检查训练镜像.*type="submit" disabled=""/s)
  assert.match(render({ gradient_accumulation_steps: '' }), /梯度累积步数必须.*type="submit" disabled=""/s)
  assert.match(render({}, { agent_online: true, nodes: [] }), /Spark-1 未在线.*type="submit" disabled=""/s)
})

test('the reported plan shows the actual short window without altering the copied configuration', () => {
  const job = {
    id: 'short', current_step: 1, total_steps: 3, target_nodes: dual,
    spec: { training: { micro_batch_size: 2, gradient_accumulation_steps: 4 } },
  }
  const render = batchPlan => renderToStaticMarkup(createElement(JobParamsDialog, { job, batchPlan, loraAssets: [] }))
  assert.doesNotMatch(render(null), /每轮使用 \/ 舍弃/)
  const html = render({
    samples: 11, world_size: 2, micro_batch_size: 2, gradient_accumulation_steps: 4,
    actual_accumulation_steps: 2, steps_per_epoch: 1, effective_batch_size: 8,
  })
  assert.match(html, /设定批量<\/span><strong>16/)
  assert.match(html, /有效批量<\/span><strong>2 × 2 × 2 = 8/)
  assert.match(html, /每轮使用 \/ 舍弃<\/span><strong>8 \/ 3/)
  assert.equal(jobDraft(job).gradient_accumulation_steps, 4)
})

test('batch controls, small dataset warnings and image compatibility messages are localized', () => {
  const browser = new globalThis.EventTarget()
  browser.navigator = { languages: ['en-US'] }
  globalThis.window = browser
  const unsubscribe = subscribeLanguage(() => {})
  try {
    const form = { micro_batch_size: 2, dual_node: true, gradient_accumulation_steps: 4, epochs: 3 }
    const batch = trainingBatch(batchParams(2, 4, dual), 10, supported)
    const html = renderToStaticMarkup(createElement(BatchFields, { form, batch }))
    assert.match(html, /Batch size per node/)
    assert.match(html, /Expected accumulation is 2, giving 8 images per update/)
    assert.match(html, /8 images used, 2 dropped/)
    assert.match(serviceError('训练节点的镜像摘要与登记值不一致，仅支持每机 1 张。'), /image digest/)
    assert.match(serviceError('每机 2 张需要登记完整的 SHA-256 镜像摘要。'), /full SHA-256 image digest/)
  } finally {
    browser.navigator.languages = ['zh-CN']
    browser.dispatchEvent(new globalThis.Event('languagechange'))
    unsubscribe()
    delete globalThis.window
  }
})
