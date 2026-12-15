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
const { trainingPages } = await server.ssrLoadModule('/src/training/navigation.ts')
const { default: Training } = await server.ssrLoadModule('/src/Training.tsx')
const { default: CachesPromptsTab } = await server.ssrLoadModule('/src/training/CachesPromptsTab.tsx')
const { DeleteDatasetDialog, removeTrainingDataset } = await server.ssrLoadModule('/src/training/ModelsDatasetsTab.tsx')
const { describeError } = await server.ssrLoadModule('/src/api.ts')

test('each training menu only offers its own tabs and the old training URL still opens jobs', () => {
  const render = (id, routeId = null) => renderToStaticMarkup(createElement(Training, {
    page: trainingPages.find(page => page.id === id), routeId,
  }))
  assert.equal(trainingPages[0].id, 'training')
  assert.match(render('training'), /href="#\/training" aria-current="page"/)
  assert.match(render('training'), /新建训练/)
  assert.doesNotMatch(render('training', 'loras'), /新建训练|训练数据集/)
  assert.match(render('training', 'loras'), /href="#\/training\/loras" aria-current="page"/)
  assert.match(render('training-data', 'validation'), /href="#\/training-data\/validation" aria-current="page"/)
  assert.doesNotMatch(render('training-data'), /LoRA|本地模型|集群镜像/)
  assert.match(render('training-models'), /<h1>本地模型管理<\/h1>/)
  assert.match(render('training-cluster'), /<h1>集群镜像管理<\/h1>/)
  for (const id of ['training-cluster', 'training-models']) assert.doesNotMatch(render(id), /training-tab-bar/)
})

const date = '2026-12-15T08:00:00Z'
const train = { cache_type: 'train_feature', dataset_id: 'data-1', val_prompt_set_id: null }
const validation = { cache_type: 'val_prompt', dataset_id: null, val_prompt_set_id: 'set-1' }
const cache = { status: 'ready', total_bytes: 700, synced_nodes: ['node-1'], item_count: 4 }
const job = { status: 'succeeded', target_nodes: ['node-1'], total_count: 4, processed_count: 4 }

function renderData(cacheType) {
  return renderToStaticMarkup(createElement(CachesPromptsTab, {
    cacheType, plugins: {}, localModels: [],
    collections: [{ id: 'source-A', name: '来源甲' }, { id: 'source-B', name: '来源乙' }],
    datasets: [{
      id: 'data-1', display_name: '样本图集', created_at: date, sample_count: 4, total_bytes: 700,
      collection_ids: ['source-A', 'source-B'],
    }],
    valPromptSets: [{ id: 'set-1', name: '验证用例', items: [], updated_at: date }],
    caches: [{ ...train, ...cache, id: 'cache-A' }, { ...validation, ...cache, id: 'cache-B' }],
    precacheJobs: [
      ...Array.from({ length: 13 }, (_, i) => ({ ...job, ...train, id: 'job-A-' + i, feature_cache_id: 'cache-A' })),
      { ...job, ...validation, id: 'job-B', feature_cache_id: 'cache-B' },
      { ...job, ...validation, id: 'job-history', feature_cache_id: 'evicted-cache' },
    ],
  }))
}

test('training datasets show training cache controls and jobs only', () => {
  const html = renderData('train_feature')
  for (const text of ['导出数据集', '新建训练缓存', '样本图集', 'cache-A', 'job-A-0']) assert.ok(html.includes(text))
  assert.match(html, /aria-label="删除训练数据集 样本图集"/)
  assert.match(html, /#\/captions\/source-A.*来源甲/)
  assert.match(html, /#\/captions\/source-B.*来源乙/)
  assert.doesNotMatch(html, /确认删除/)
  assert.doesNotMatch(html, /生成验证词缓存|验证用例|job-A-12|cache-B|job-B|job-history/)
})

test('dataset deletion identifies the export, preserved originals and references before confirmation', () => {
  const html = renderToStaticMarkup(createElement(DeleteDatasetDialog, {
    dataset: { id: 'data-42', display_name: '样本图集' },
  }))
  for (const text of ['样本图集', 'data-42', '全部分片', '保留原图与标注', '缓存或训练任务', '取消', '确认删除']) {
    assert.ok(html.includes(text))
  }
  assert.match(html, /class="button danger-button"/)
})

test('dataset deletion only accepts explicit success and preserves the server conflict message', async (t) => {
  const conflict = '训练任务 job-42 正在使用该数据集。'
  const replies = [
    { ok: false, status: 409, json: async () => ({ detail: conflict }) },
    { ok: true, status: 200, json: async () => ({ deleted: false }) },
    { ok: true, status: 200, json: async () => ({ deleted: true }) },
  ]
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(path, '/api/training/datasets/data%2F42')
    assert.equal(options.method, 'DELETE')
    return replies.shift()
  })
  await assert.rejects(removeTrainingDataset('data/42'), (error) =>
    error.status === 409 && describeError(error, '删除失败') === conflict)
  await assert.rejects(removeTrainingDataset('data/42'), /删除训练数据集失败/)
  await removeTrainingDataset('data/42')
  assert.equal(replies.length, 0)
})

test('validation filters before the history limit and retains records after cache eviction', () => {
  const html = renderData('val_prompt')
  for (const text of ['新建集合', '生成验证词缓存', '验证用例', 'cache-B', 'job-B', 'job-history']) assert.ok(html.includes(text))
  assert.doesNotMatch(html, /导出数据集|删除训练数据集|新建训练缓存|样本图集|cache-A|job-A|分辨率/)
})
