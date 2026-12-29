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
const { default: LoraAssetsTab } = await server.ssrLoadModule('/src/training/LoraAssetsTab.tsx')
const { default: EvaluationMatrix } = await server.ssrLoadModule('/src/training/EvaluationMatrix.tsx')
const { default: SampleMatrix } = await server.ssrLoadModule('/src/training/SampleMatrix.tsx')
const { default: JobOutputs } = await server.ssrLoadModule('/src/training/JobOutputs.tsx')
const { default: JobTable } = await server.ssrLoadModule('/src/training/JobTable.tsx')
const { GenerationCard, GenerationDialog } = await server.ssrLoadModule('/src/training/GeneratedImagesTab.tsx')
const { availableTrainCaches, resumeWouldOverwrite } = await server.ssrLoadModule('/src/training/jobs.ts')
const { cacheEncoder, cacheModels, cacheOnly, profileName, resolutionLabel } = await server.ssrLoadModule('/src/training/cacheModels.ts')
const { alignSamples, canRetryRun, parseWeights, reviewPatch, scoreSelection } =
  await server.ssrLoadModule('/src/training/evaluations.ts')
const { default: CachesPromptsTab } = await server.ssrLoadModule('/src/training/CachesPromptsTab.tsx')
const { listPreferenceSources, previewPreferenceDataset, exportPreferenceDataset, matchesPreferencePreview } =
  await server.ssrLoadModule('/src/training/preferenceDatasets.ts')
const { default: CreateJobDialog } = await server.ssrLoadModule('/src/training/CreateJobDialog.tsx')
const { promptDraft, refreshPromptManifests, savePromptForm } = await server.ssrLoadModule('/src/training/validationManifests.ts')
const { DeleteDatasetDialog, removeTrainingDataset } = await server.ssrLoadModule('/src/training/ModelsDatasetsTab.tsx')
const { describeError } = await server.ssrLoadModule('/src/api.ts')

const { readRoute, Workspace } = await server.ssrLoadModule('/src/App.tsx')
const { PreferenceGroupPicker, PreferencePreviewSummary } = await server.ssrLoadModule('/src/training/PreferenceExportDialog.tsx')
const { TemplateEditor } = await server.ssrLoadModule('/src/Prompts.tsx')

test('prompt editors explain the selected annotation contract and lock saved types', () => {
  const editor = (initialType, template) => renderToStaticMarkup(createElement(TemplateEditor, { initialType, template }))
  const caption = editor('caption')
  assert.match(caption, /value="caption" selected=""[^>]*>单图标注/)
  assert.match(caption, /单图标注示例和 JSON Schema/)
  assert.doesNotMatch(caption, /填入画风与角色示例|选优劣/)
  const dpo = editor('dpo')
  assert.match(dpo, /value="dpo" selected=""[^>]*>DPO 标注/)
  assert.match(dpo, /只写逐图评分要求和判断依据/)
  assert.match(dpo, /统一提供 JSON 输出格式/)
  assert.doesNotMatch(dpo, /填入画风与角色示例|选优劣|60\/40|手部与接触/)
  assert.doesNotMatch(dpo, /JSON Schema|参考图/)
  const existing = editor('caption', { template_type: 'dpo', role: 'user', name: '角色', content: '只比较人物' })
  assert.match(existing, /<select disabled="".*value="dpo" selected=""/s)
  assert.match(existing, /只比较人物/)
  assert.doesNotMatch(existing, /填入画风与角色示例|JSON Schema|参考图/)
  assert.deepEqual(readRoute('#/prompts/dpo'), { section: 'prompts', id: 'dpo' })
})

test('the DPO editor keeps custom scoring criteria as written without enabling a fixed rubric', () => {
  const template = { template_type: 'dpo', role: 'system', name: '角色细节评分', content: '优先考察可见细节' }
  const html = renderToStaticMarkup(createElement(TemplateEditor, { initialType: 'dpo', template }))
  assert.match(html, /角色细节评分/)
  assert.match(html, /优先考察可见细节/)
  assert.doesNotMatch(html, /已启用细节优先|手部与接触/)
})

test('training pages retain grouped tabs, historical links and a dedicated validation entry', () => {
  const render = (hash) => {
    const { section, id } = readRoute(hash)
    return renderToStaticMarkup(createElement(Training, {
      page: trainingPages.find(page => page.id === section), routeId: id,
    }))
  }
  assert.equal(trainingPages[0].id, 'training')
  assert.match(render('#/training'), /<h1>训练任务与 LoRA<\/h1>/)
  assert.match(render('#/training'), /新建训练/)
  assert.match(render('#/training'), /href="#\/training" aria-current="page"/)
  assert.match(render('#/training/loras'), /href="#\/training\/loras" aria-current="page"/)
  assert.doesNotMatch(render('#/training'), /href="#\/training\/evaluations"/)
  assert.doesNotMatch(render('#/training/loras'), /新建训练|训练数据集/)
  for (const path of ['#/training/evaluations', '#/training-validation']) {
    assert.match(render(path), /<h1>生图验证<\/h1>/)
    assert.match(render(path), /新建验证任务/)
    assert.doesNotMatch(render(path), /新建训练|training-tab-bar/)
  }
  assert.deepEqual(readRoute('#/training-validation/asset%20x'), { section: 'training-validation', id: 'asset x' })
  assert.deepEqual(readRoute('#/gallery/id%2F123'), { section: 'gallery', id: 'id/123' })
  const history = render('#/training/generated-images')
  assert.match(history, /全部来源/)
  assert.match(history, /全部状态/)
  assert.doesNotMatch(history, /新建验证任务|新建训练/)
  assert.match(history, /href="#\/training\/generated-images" aria-current="page"/)
  assert.match(render('#/training-rl'), /<h1>RL 训练集<\/h1>.*新建训练集.*导入 ZIP/s)
  assert.match(render('#/training-data/validation'), /<h1>缓存与数据集<\/h1>/)
  assert.match(render('#/training-data/validation'), /href="#\/training-data\/validation" aria-current="page"/)
  assert.match(render('#/training-data/rl'), /href="#\/training-data\/rl" aria-current="page"/)
  assert.match(render('#/training-data/mask-dpo'), /href="#\/training-data\/mask-dpo" aria-current="page"/)
  assert.doesNotMatch(render('#/training-data'), /LoRA|本地模型|集群镜像/)
  assert.match(render('#/training-models'), /<h1>本地模型管理<\/h1>/)
  assert.match(render('#/training-cluster'), /<h1>集群镜像管理<\/h1>/)
})

test('prompt templates are next to model settings and outside the three workbench sections', t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'location')
  t.after(() => previous ? Object.defineProperty(globalThis, 'location', previous) : delete globalThis.location)
  function layout(hash) {
    Object.defineProperty(globalThis, 'location', { configurable: true, value: { hash } })
    return renderToStaticMarkup(createElement(Workspace))
  }
  for (const path of ['#/tasks', '#/caption-tasks', '#/training-validation', '#/training/loras']) {
    const html = layout(path)
    const sidebar = html.match(/<aside.*?<\/aside>/s)[0]
    const top = html.slice(html.indexOf('<header class="workspace-tools">'), html.indexOf('<main class="main-area">'))
    assert.equal(sidebar.match(/class="chapter"/g).length, 3)
    assert.match(sidebar, /01<\/span>切片.*02<\/span>标注.*03<\/span>训练/s)
    for (const name of ['训练任务与 LoRA', '生图验证', '缓存与数据集', '本地模型管理', '集群镜像管理']) assert.ok(sidebar.includes(name))
    assert.doesNotMatch(sidebar, /#\/models|#\/prompts|#\/mcp-keys|管理员|主题色|界面语言|系统配置/)
    assert.match(top, /href="#\/models" aria-label="管理员"/)
    assert.match(top, /主题色/)
    assert.match(top, /界面语言/)
    assert.doesNotMatch(top, /#\/training|#\/caption-tasks|#\/tasks|退出登录|<nav/)
    if (path === '#/training-validation') assert.match(sidebar, /href="#\/training-validation" aria-current="page"/)
    if (path === '#/training/loras') assert.match(sidebar, /href="#\/training" aria-current="page"/)
  }
  for (const section of ['models', 'prompts', 'mcp-keys']) {
    const html = layout('#/' + section)
    assert.doesNotMatch(html, /<aside|workbench-nav|class="chapter"/)
    const tabs = html.match(/<nav class="settings-tabs".*?<\/nav>/s)[0]
    assert.equal(tabs.match(/<a /g).length, 3)
    assert.match(tabs, /大模型配置.*提示词模板.*MCP 密钥管理/s)
    assert.ok(tabs.includes('href="#/' + section + '" aria-current="page"'))
    assert.match(html, /返回工作台/)
    assert.match(html, /退出登录/)
  }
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

test('RL pools and versions stay separate from ordinary datasets, caches and build history', () => {
  const rl = { ...train, dataset_id: 'rl-id', dataset_purpose: 'preference' }
  const version = { group_id: 'group-id', pair_count: 2, pairs_sha256: 'digest', created_at: date }
  const dataset = {
    id: 'rl-id', purpose: 'preference', display_name: '偏好实验', sample_count: 4, shard_count: 1, created_at: date,
    preference_versions: [{ ...version, id: 'v2', display_name: '复评' }, { ...version, id: 'v1', display_name: '初评' }],
  }
  const render = preference => renderToStaticMarkup(createElement(CachesPromptsTab, {
    cacheType: 'train_feature', preference, plugins: {}, localModels: [], collections: [], valPromptSets: [],
    datasets: [dataset, { id: 'data-1', display_name: '普通数据', sample_count: 3, created_at: date }],
    caches: [{ ...train, ...cache, id: 'sft-cache' }, { ...rl, ...cache, id: 'rl-cache-id' }],
    precacheJobs: [
      { ...job, ...train, id: 'sft-build', feature_cache_id: 'sft-cache' },
      { ...job, ...rl, id: 'rl-build', feature_cache_id: 'rl-cache-id' },
    ],
  }))
  const html = render(true)
  for (const text of ['导出 DPO 数据集', '新建 RL 缓存', '偏好实验', 'group-id', '2 对 · 4 张图', '复评', '初评',
    '/api/training/preference/versions/v2/pairs.jsonl', 'rl-cache-id', 'rl-build']) assert.ok(html.includes(text), text)
  assert.doesNotMatch(html, /普通数据|sft-cache|sft-build|触发词|新建训练缓存/)
  const regular = render(false)
  assert.match(regular, /普通数据/)
  assert.doesNotMatch(regular, /偏好实验|rl-cache-id|rl-build|配对清单|DPO/)
  assert.match(renderToStaticMarkup(createElement(DeleteDatasetDialog, { dataset })), /2 个配对版本，保留原素材组与标注/)
  dataset.preference_versions[0].group_ids = ['group-id', 'group-other']
  assert.match(render(true), /已合并 2 个素材组.*group-id.*group-other/)
})

test('Mask DPO has its own dataset, preview, cache and build history', async () => {
  const { RlPairPreview, RlPairsDialog } = await server.ssrLoadModule('/src/training/RlPairsDialog.tsx')
  const dataset = { id: 'ds-mask', purpose: 'preference', display_name: '手部修复', sample_count: 4, mask_count: 1,
    created_at: date, preference_versions: [{ id: 'pv_mask', model_id: 'h3', pair_count: 2, mask_count: 1 }] }
  const render = preference => renderToStaticMarkup(createElement(CachesPromptsTab, {
    cacheType: 'train_feature', preference, plugins: {}, localModels: [], collections: [], valPromptSets: [],
    datasets: [dataset, { id: 'ds-rl', purpose: 'preference', display_name: '普通偏好', sample_count: 4, created_at: date }],
    caches: ['mask', 'rl'].map(kind => ({ ...train, ...cache, id: kind + '-cache', dataset_id: 'ds-' + kind })),
    precacheJobs: ['mask', 'rl'].map(kind => ({ ...job, ...train, id: kind + '-build', dataset_id: 'ds-' + kind })),
  }))
  const html = render('mask')
  for (const text of ['管理 RL 训练集', '查看配对 · 手部修复', '1 对有掩码 · 1 对无掩码', '新建 Mask DPO 缓存', 'mask-cache', 'mask-build']) {
    assert.ok(html.includes(text), text)
  }
  assert.doesNotMatch(html, /导出 DPO 数据集|普通偏好|>rl-cache<|rl-build/)
  for (const view of [true, false]) assert.doesNotMatch(render(view), /手部修复|mask-cache|mask-build/)
  assert.match(renderToStaticMarkup(createElement(DeleteDatasetDialog, { dataset })), /图片、掩码、提示词和配对清单/)
  assert.doesNotMatch(html, /导入 ZIP|追加 ZIP/)
  const view = renderToStaticMarkup(createElement(RlPairsDialog, { dataset }))
  assert.match(view, /只读快照 · 2 对.*每页 10 对/s)
  assert.doesNotMatch(view, /追加 ZIP|新增配对|回收站/)
  const preview = has_mask => renderToStaticMarkup(createElement(RlPairPreview, {
    id: 'a/b', pair: { pair_id: 'p 1', prompt: '动作', width: 512, height: 512, has_mask },
  }))
  for (const role of ['chosen', 'rejected', 'mask']) {
    assert.ok(preview(true).includes('/api/training/mask-dpo/a%2Fb/pairs/p%201/' + role))
  }
  assert.doesNotMatch(preview(false), /p%201\/mask/)
  assert.match(preview(false), /无掩码 · 整图训练/)
})

test('only editable RL sources accept uploads and existing caches keep their labels', async () => {
  const { RlImportDialog } = await server.ssrLoadModule('/src/training/RlImportDialog.tsx')
  const { RlPairPreview, RlPairsDialog } = await server.ssrLoadModule('/src/training/RlPairsDialog.tsx')
  const ds = { id: 'v1', mask_collection_id: 'v1', mask_revision: 1, mask_is_latest: false, purpose: 'preference',
    display_name: '手部修复', created_at: date, sample_count: 4, mask_count: 1, preference_versions: [{ model_id: 'h3' }] }
  const next = { ...ds, id: 'v2', mask_revision: 2, mask_is_latest: true, sample_count: 8 }
  const html = renderToStaticMarkup(createElement(CachesPromptsTab, {
    cacheType: 'train_feature', preference: 'mask', plugins: {}, localModels: [], collections: [], valPromptSets: [],
    datasets: [ds, next], caches: [{ ...train, ...cache, id: 'old-cache', dataset_id: ds.id }], precacheJobs: [],
  }))
  assert.match(html, /历史版本（1）/)
  assert.doesNotMatch(html, /追加 ZIP|导入 ZIP/)
  assert.doesNotMatch(html, /追加 ZIP · 手部修复 · v1/)
  assert.match(html, /手部修复 · v1（历史版本）/)
  assert.match(html, /old-cache/)
  const collection = { id: 'rl1', display_name: '手部修复', pair_count: 466, trash_count: 12 }
  const render = collection => renderToStaticMarkup(createElement(RlImportDialog, { collection }))
  assert.match(render(), /选择或拖入多个 ZIP.*type="file" multiple="".*pairs.jsonl.*8 位灰度 PNG.*合并导入/s)
  assert.doesNotMatch(render(), /基础模型|模型不可用/)
  assert.match(render(collection), /当前 466 对.*已导出的数据集和缓存不受影响.*24 小时.*确认追加/s)
  assert.doesNotMatch(render(collection), /训练集名称|<select/)
  const view = renderToStaticMarkup(createElement(RlPairsDialog, { collection }))
  assert.match(view, /管理配对 · 手部修复.*当前.*466.*回收站.*12.*新增配对.*每页 10 对.*max="47"/s)
  const pair = { pair_id: 'p000012', prompt: '中文', width: 1920, height: 1088, has_mask: true }
  const row = deleted => renderToStaticMarkup(createElement(RlPairPreview, { pair, id: 'rl1', deleted, onMove: () => {} }))
  assert.match(row(false), /rl-collections\/rl1\/pairs\/p000012\/chosen.*thumbnail=true.*编辑配对.*删除 p000012/s)
  assert.doesNotMatch(row(true), /编辑配对|删除 p000012/)
  assert.match(row(true), /恢复 p000012/)
})

test('ZIP order survives manual batches and retries while warning about gaps', async () => {
  const { missingParts, orderedParts, sortZips } = await server.ssrLoadModule('/src/training/rlImports.ts')
  const parts = [3, 1, 4].map(i => ({ filename: 'set-part-00' + i + '-of-004.zip', id: i }))
  assert.deepEqual(missingParts(parts), ['2/4'])
  parts.push({ filename: 'set-part-002-of-004.zip', id: 2 })
  assert.deepEqual(missingParts(parts), [])
  assert.deepEqual(orderedParts(parts).map(p => p.id), [1, 2, 3, 4])
  const unnumbered = [{ filename: 'b.zip' }, { filename: 'a.zip' }]
  assert.deepEqual(orderedParts(unnumbered), unnumbered)
  const mixed = [{ filename: 'extra.zip', id: 0 }, ...parts, { filename: 'other-part-2-of-2.zip', id: 6 }]
  assert.deepEqual(missingParts(mixed), ['other 1/2'])
  mixed.push({ filename: 'other-part-1-of-2.zip', id: 5 })
  assert.deepEqual(orderedParts(mixed).map(p => p.id), [0, 1, 2, 3, 4, 5, 6])
  assert.deepEqual(sortZips([{ name: 'batch10.zip' }, { name: 'batch2.zip' }]).map(f => f.name), ['batch2.zip', 'batch10.zip'])
})

test('DPO export uses scored and legacy pairs, skips unusable groups and binds the verified selection', async (t) => {
  const calls = []
  const source = { id: 'pg', group_type: 'DPO', pair_count: 3 }
  const plan = {
    group_id: 'pg', selection_sha256: 'snapshot', sample_count: 6, pair_count: 3, prompt_count: 8,
    scored_count: 4, tied_count: 2, incomplete_count: 3, legacy_count: 1,
  }
  const html = renderToStaticMarkup(createElement(PreferencePreviewSummary, { preview: plan }))
  for (const text of ['3 对 · 6 张图', '完整评分 4 条', '评分不完整 3 条', '全同分跳过 2 条', '沿用历史人工配对 1 条']) {
    assert.ok(html.includes(text), text)
  }
  const replies = [
    { total: 3, items: [{ ...source, id: 'votes', pair_count: 0, annotation_count: 50 }] },
    { total: 3, items: [source, { ...source, id: 'other', group_type: 'other' }] },
    plan, { reused: true, version_id: 'pv' },
  ]
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    calls.push([path, options.body && JSON.parse(options.body)])
    return { status: 200, json: async () => replies.shift() }
  })
  const signal = new globalThis.AbortController().signal
  assert.deepEqual(await listPreferenceSources(signal), [source])
  const preview = await previewPreferenceDataset('pg', signal)
  assert.equal((await exportPreferenceDataset(preview, ' DPO ', 128)).version_id, 'pv')
  assert.deepEqual(calls, [
    ['/api/training/preference/groups?limit=200&offset=0', undefined],
    ['/api/training/preference/groups?limit=200&offset=1', undefined],
    ['/api/training/preference/datasets/preview', { group_id: 'pg' }],
    ['/api/training/preference/datasets/export',
      { group_id: 'pg', display_name: 'DPO', selection_sha256: 'snapshot', target_shard_mb: 128 }],
  ])
})

test('DPO export offers compatible groups and distinguishes mixed LoRAs from different base revisions', () => {
  const source = { id: 'a', model_id: 'm', model_revision_sha256: 'rev', lora_name: '乐队', lora_weight: 0.9,
    lora_sha256: 'sha-a', pair_count: 1, set_name: '琴房', created_at: date }
  const groups = [source, { ...source, id: 'b', lora_sha256: 'sha-b', pair_count: 3 },
    { ...source, id: 'c', model_revision_sha256: 'newer' }, { ...source, id: 'd', model_id: 'other' }]
  const render = selected => renderToStaticMarkup(createElement(PreferenceGroupPicker, { groups, selected }))
  assert.doesNotMatch(render([]), /type="checkbox"[^>]*disabled/)
  const single = render(['a'])
  assert.match(single, /已选 1 个.*琴房.*乐队 · LoRA 0.9.*1 对.*3 对/)
  assert.equal(single.match(/基模版本不同/g).length, 2)
  assert.equal(single.match(/type="checkbox"[^>]*disabled/g).length, 2)
  assert.doesNotMatch(single, /混合画风/)
  assert.match(render(['a', 'b']), /已选 2 个.*不跨组比较图片.*原生 LoRA 检查点.*混合画风/)
  groups[1].lora_sha256 = 'sha-a'
  assert.doesNotMatch(render(['a', 'b']), /混合画风/)
  const many = Array.from({ length: 33 }, (_, n) => ({ ...source, id: String(n) }))
  const full = renderToStaticMarkup(createElement(PreferenceGroupPicker, {
    groups: many, selected: many.slice(0, 32).map(g => g.id),
  }))
  assert.equal(full.match(/type="checkbox"[^>]*disabled/g).length, 1)
})

test('merged DPO export binds every selected group to the verified snapshot regardless of response order', async (t) => {
  const calls = []
  const plan = { group_id: 'a', group_ids: ['a', 'b'], selection_sha256: 'combined', pair_count: 4, sample_count: 8, prompt_count: 6,
    scored_count: 4, tied_count: 0, incomplete_count: 2, legacy_count: 0 }
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    calls.push([path, JSON.parse(options.body)])
    return { status: 200, json: async () => path.endsWith('/preview') ? plan : { version_id: 'merged' } }
  })
  const preview = await previewPreferenceDataset(['b', 'a'], new globalThis.AbortController().signal)
  assert.equal(matchesPreferencePreview(preview, ['b', 'a']), true)
  for (const selected of [[], ['a'], ['a', 'c'], ['a', 'b', 'c']]) assert.equal(matchesPreferencePreview(preview, selected), false)
  assert.match(renderToStaticMarkup(createElement(PreferencePreviewSummary, { preview })), /4 对 · 8 张图.*图片不足或评分不完整 2 条/)
  assert.equal((await exportPreferenceDataset(preview, ' 合并 ', 256)).version_id, 'merged')
  assert.deepEqual(calls, [
    ['/api/training/preference/datasets/preview', { group_ids: ['b', 'a'] }],
    ['/api/training/preference/datasets/export',
      { group_ids: ['a', 'b'], display_name: '合并', selection_sha256: 'combined', target_shard_mb: 256 }],
  ])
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

const encoder = { model_id: 'm', backend_id: 'diffsynth_studio', text_encoder_precision: 'bf16' }
const manifest = { ...validation, ...cache, ...encoder, id: 'vc2_a', cache_key: 'vpm2_a', created_at: date }
const promptSet = { id: 'set-1', name: '评测集', items: [
  { label: 'A', prompt_text: '甲', seed: 42 }, { label: 'B', prompt_text: '乙', seed_text: '9223372036854775807' },
] }

const qwen = {
  id: 'qwen_image_21', display_name: 'Qwen-Image-2.1 (7B)', compatible_backends: [encoder.backend_id],
  capabilities: { tasks: ['precache_train', 'precache_val'], objectives: [], text_encoder_precisions: ['bf16'] },
  resolution_presets: [
    { name: '1024_ar', label: '1024² · Dynamic', mode: 'max_pixels', max_pixels: 1048576, align_multiple: 32 },
    { name: '1080p_ar', label: '1080p · Dynamic', mode: 'max_pixels', max_pixels: 2073600, align_multiple: 32 },
    { name: '1024_square', label: '1024 × 1024', mode: 'fixed', width: 1024, height: 1024 },
  ],
}
const h3 = {
  id: 'minimax_h3_image', display_name: 'MiniMax H3-Image (33.1B)', compatible_backends: [encoder.backend_id],
  capabilities: { tasks: ['precache_train', 'precache_val', 'train_dit'], objectives: ['sft', 'flow_dpo'] },
  resolution_presets: [{ name: 'h3_ar', mode: 'max_pixels' }],
}
const plugins = { backends: [{ id: encoder.backend_id }], models: [h3, qwen] }

test('model profile switches update automatic names and retain custom names', () => {
  assert.equal(profileName(h3.display_name, h3, qwen), qwen.display_name)
  assert.equal(profileName('  ', undefined, qwen), qwen.display_name)
  assert.equal(profileName('Qwen 本地副本', qwen, h3), 'Qwen 本地副本')
  assert.equal(cacheOnly(qwen), true)
  assert.equal(cacheOnly(h3), false)
})

test('Qwen offers BF16 caches for ordinary datasets and validation, with its own resolution presets', () => {
  const models = [{ id: 'h', model_profile_id: h3.id }, { id: 'q', model_profile_id: qwen.id }]
  const choices = cacheModels(models, plugins, true, false)
  assert.deepEqual(choices.map(m => m.id), ['h', 'q'])
  assert.equal(choices[1].precision, 'bf16')
  assert.deepEqual(choices[1].profile.resolution_presets.map(resolutionLabel), [
    '1024² · 动态长宽比', '1080p · 动态长宽比 (1920×1080 → 1920×1056)', '1024 × 1024',
  ])
  assert.deepEqual(cacheModels(models, plugins, false, false).map(m => m.id), ['h', 'q'])
  assert.deepEqual(cacheModels(models, plugins, true, true).map(m => m.id), ['h'])
  const legacy = { ...plugins, models: plugins.models.map(m => ({ ...m, capabilities: undefined })) }
  assert.deepEqual(cacheModels(models, legacy, true, false).map(m => m.id), ['h'])
})

test('both cache forms pin the explicit active image and block stale selections after a refresh', () => {
  const active = { id: 'default', status: 'active', backend_id: encoder.backend_id, is_default: 1 }
  const custom = { ...active, id: 'other', is_default: 0 }
  const images = [active, custom, { ...active, id: 'old', status: 'deprecated' }, { ...active, id: 'alt', backend_id: 'other' }]
  const choice = { model: 'q', image: custom.id }
  for (const training of [true, false]) {
    const [h, q] = cacheModels([{ id: 'h', model_profile_id: h3.id }, { id: 'q', model_profile_id: qwen.id }], plugins, training, false)
    const selected = cacheEncoder(q, images, choice)
    assert.deepEqual(selected.activeImages, [active, custom])
    assert.deepEqual(selected.encoder, { ...encoder, model_id: 'q', trainer_image_id: custom.id })
    assert.equal(cacheEncoder(q, [active], choice).encoder, undefined)
    assert.equal(cacheEncoder(h, images, choice).encoder.trainer_image_id, undefined)
  }
})

test('training excludes Qwen feature caches even when a draft selects one, preserving H3 and legacy caches', () => {
  const legacy = { ...train, ...cache, ...encoder, id: 'legacy' }
  const h = { ...legacy, id: 'h-cache', model_profile_id: h3.id }
  const q = { ...legacy, id: 'q-cache', model_id: 'q', model_profile_id: qwen.id }
  assert.deepEqual(availableTrainCaches([q, h, legacy], plugins.models), [h, legacy])
  assert.deepEqual(availableTrainCaches([q, h, legacy]), [legacy])
  const html = renderToStaticMarkup(createElement(CreateJobDialog, {
    draft: { train_cache_id: q.id }, plugins, valPromptSets: [], caches: [q, h],
  }))
  assert.match(html, /h-cache/)
  assert.doesNotMatch(html, /q-cache/)
})

const editableSet = {
  id: 'set/1', name: '评测集', description: '', revision: 'original',
  items: [
    { id: 'a', label: 'A', prompt_text: '甲', seed: 42 },
    { id: 'b', label: 'B', prompt_text: '乙', seed: 2 ** 63, seed_text: '9223372036854775807' },
  ],
}

test('validation editor patches only changed fields and appends without IDs in a large set', async (t) => {
  const calls = []
  const set = { ...editableSet, items: [...editableSet.items, ...Array.from({ length: 198 },
    (_, i) => ({ ...editableSet.items[0], id: 'row-' + i }))] }
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    calls.push([path, options.method, JSON.parse(options.body)])
    return { ok: true, json: async () => set }
  })
  const form = { ...set, items: set.items.map(promptDraft) }
  form.items[0].seed = '42'
  await savePromptForm(set, form, [])
  assert.equal(calls.length, 0)
  form.items[1].prompt_text = '乙改'
  await savePromptForm(set, form, [])
  assert.deepEqual(calls.pop(), ['/api/training/val-prompt-sets/set%2F1/items', 'PATCH', {
    revision: 'original', items: [{ id: 'b', prompt_text: '乙改' }],
  }])
  form.items[1].label = ''
  form.items[199].seed = '9223372036854775806'
  form.items.push({ label: '追加', prompt_text: '新增行', seed: '' })
  await savePromptForm(set, form, [])
  assert.deepEqual(calls, [['/api/training/val-prompt-sets/set%2F1/items', 'PATCH', {
    revision: 'original', items: [
      { id: 'b', label: '', prompt_text: '乙改' },
      { id: 'row-197', seed: '9223372036854775806' },
      { label: '追加', prompt_text: '新增行', seed: 42 },
    ],
  }]])
})

test('a conflicting prompt patch never overwrites the set or refreshes manifests', async (t) => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (_path, options) => {
    calls.push(options.method)
    return { ok: false, status: 409, json: async () => ({ detail: '验证集合已修改，请刷新后重试' }) }
  })
  const form = { ...editableSet, items: editableSet.items.map(promptDraft) }
  form.items.push({ label: '', prompt_text: '丙', seed: 0 })
  await assert.rejects(savePromptForm(editableSet, form, [{ ...manifest, val_prompt_set_id: editableSet.id }]),
    error => error.status === 409)
  assert.deepEqual(calls, ['PATCH'])
})

test('creation, metadata edits, moves, insertions and deletions preserve the full payload format and exact seeds', async (t) => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    calls.push([path, options.method, JSON.parse(options.body)])
    return { ok: true, json: async () => editableSet }
  })
  const [first, second] = editableSet.items.map(promptDraft)
  const form = { name: editableSet.name, description: '', items: [first, second] }
  const extra = { label: '', prompt_text: '插入行', seed: 42 }
  await savePromptForm(undefined, { ...form, items: [extra] }, [])
  assert.deepEqual(calls.pop(), ['/api/training/val-prompt-sets', 'POST', { ...form, items: [extra] }])
  for (const edit of [{ name: '新名称' }, { description: '说明' }, { items: [second, first] },
    { items: [first, extra, second] }, { items: [second] }]) {
    const next = { ...form, ...edit }
    await savePromptForm(editableSet, next, [])
    const items = next.items.map(({ label, prompt_text, seed }) => ({ label, prompt_text, seed }))
    assert.equal(items.find(item => item.label === 'B').seed, '9223372036854775807')
    assert.deepEqual(calls.pop(), ['/api/training/val-prompt-sets/set%2F1', 'PUT', { ...next, items }])
  }
})

test('editing a cached set requests reuse only once per ready v2 configuration, with no fallback on a miss', async (t) => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    calls.push([path, options.method, JSON.parse(options.body)])
    return calls.length === 1
      ? { ok: true, json: async () => ({ feature_cache: { id: 'vc2_c', status: 'ready' } }) }
      : { ok: false, status: 409, json: async () => ({ detail: 'missing' }) }
  })
  const unchanged = promptSet.items.map(({ label, prompt_text, seed_text, seed }) => ({ label, prompt_text, seed: seed_text ?? seed }))
  const reordered = [...unchanged].reverse()
  const excluded = [
    { ...manifest, id: 'vc_old' }, { ...manifest, status: 'building' }, { ...manifest, val_prompt_set_id: 'set-2' },
  ]
  await refreshPromptManifests(promptSet, unchanged, [manifest])
  await refreshPromptManifests(promptSet, reordered, excluded)
  assert.equal(calls.length, 0)
  assert.match(await refreshPromptManifests(promptSet, reordered, [manifest, { ...manifest, id: 'vc2_b' }]), /vc2_c/)
  assert.match(await refreshPromptManifests(promptSet, [{ ...unchanged[0], seed: '99' }], [manifest]), /补算/)
  const post = ['/api/training/caches/val', 'POST', { ...encoder, val_prompt_set_id: promptSet.id, reuse_only: true }]
  assert.deepEqual(calls, [post, post])
})

test('validation edits reuse matching model and image versions without switching encoders', async (t) => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (_path, options) => {
    calls.push(JSON.parse(options.body))
    return { ok: true, json: async () => ({ feature_cache: { id: 'vc2_result', status: 'ready' } }) }
  })
  const q = { ...manifest, model_id: 'q', model_profile_id: qwen.id, encoder_image_digest: 'current' }
  const images = ['current', 'old', 'retired'].map(id => ({
    id: 'image-' + id, image_digest: id, backend_id: encoder.backend_id, status: id === 'retired' ? 'deprecated' : 'active',
  }))
  const result = await refreshPromptManifests(promptSet, [], [
    q, { ...q, id: 'vc2_duplicate' }, { ...q, id: 'vc2_old', encoder_image_digest: 'old' },
    { ...manifest, id: 'vc2_h', encoder_image_digest: 'current' },
    { ...q, id: 'vc2_retired', encoder_image_digest: 'retired' },
    { ...q, id: 'vc2_schema', cache_schema_version: 'incompatible' },
  ], images)
  assert.match(result, /原编码镜像/)
  const base = { ...encoder, val_prompt_set_id: promptSet.id, reuse_only: true }
  assert.deepEqual(calls, [
    { ...base, model_id: 'q', trainer_image_id: 'image-current' },
    { ...base, model_id: 'q', trainer_image_id: 'image-old' },
    { ...base, trainer_image_id: 'image-current' },
  ])
})

test('new jobs select the matching manifest after a revert while clones retain their immutable snapshot', () => {
  const snapshot = (seed_text) => [{ label: 'A', text: '甲', seed: 42 }, { label: 'B', text: '乙', seed_text }]
  const render = (draft) => renderToStaticMarkup(createElement(CreateJobDialog, {
    draft, plugins: { backends: [] }, valPromptSets: [promptSet], caches: [
      { ...train, ...cache, ...encoder, id: 'train' },
      { ...manifest, id: 'vc2_newer', prompts_snapshot: snapshot('9223372036854775806') },
      { ...manifest, prompts_snapshot: snapshot('9223372036854775807') },
      { ...manifest, id: 'vc_old', cache_key: 'old' },
    ],
  }))
  assert.match(render({}), /value="vc2_a" selected="">[^<]*当前清单/)
  assert.match(render({ val_cache_id: 'vc2_newer' }), /value="vc2_newer" selected="">[^<]*历史清单/)
  assert.match(render({ val_cache_id: 'vc_old' }), /value="vc_old" selected="">[^<]*旧版整组/)
})

test('active assets offer an independent evaluation; archived ones remain read-only for evaluations', () => {
  const render = (status) => renderToStaticMarkup(createElement(LoraAssetsTab, {
    loraAssets: [{ id: 'a1', name: '示例', version: 'v1', created_at: date, sha256: 'sha', status }],
  }))
  assert.match(render('active'), /生图验证/)
  assert.doesNotMatch(render('archived'), /生图验证/)
})

test('protected checkpoints can start a child job but cannot be republished or pruned', () => {
  const cp = { id: 'c1', step: 0, epoch: 0, file_size_bytes: 25, is_pruned: 0, published_once: 1 }
  const render = (checkpoints, overrides = {}) => renderToStaticMarkup(createElement(JobOutputs, {
    detail: { job: { id: 'j', status: 'succeeded', ...overrides }, samples: [], checkpoints },
  }))
  const protectedRow = render([cp])
  assert.match(protectedRow, /已发布/)
  assert.match(protectedRow, /disabled="" title="每个 Checkpoint 只能发布一次。"/)
  assert.match(protectedRow, /新建子任务/)
  assert.doesNotMatch(protectedRow, /清理临时权重/)
  const next = { ...cp, id: 'c2', step: 200, published_once: 0 }
  const both = render([cp, next])
  assert.match(both, /清理临时权重/)
  assert.equal((both.match(/disabled=""/g) ?? []).length, 1)
  assert.match(render([next], { status: 'running', retry_count: 1 }), /disabled="" title="原地续训结束后可发布。"/)
  assert.doesNotMatch(render([next], { status: 'running', retry_count: 0 }), /disabled=""/)
})

test('deletion is blocked even for a published Step 0 and exact resume respects the published boundary', () => {
  const base = { ...job, id: 'j', display_name: 'demo', created_at: date, current_step: 0, total_steps: 2 }
  const render = (last_published_step) => renderToStaticMarkup(createElement(JobTable, {
    jobs: [{ ...base, last_published_step }],
  }))
  assert.match(render(0), /disabled="" title="任务包含已发布的 Checkpoint，无法删除。"/)
  assert.doesNotMatch(render(null), /disabled=""/)
  assert.equal(resumeWouldOverwrite({ last_published_step: 200, latest_resume_step: 150 }), true)
  assert.equal(resumeWouldOverwrite({ last_published_step: 200, latest_resume_step: 200 }), false)
  assert.equal(resumeWouldOverwrite({ last_published_step: null, latest_resume_step: 0 }), false)
})

test('retry requires unfinished evaluations and live asset and cache references', () => {
  const run = { status: 'partial', generated: 1, total: 2, lora_asset_id: 'a', val_cache_id: 'cache' }
  for (const status of ['partial', 'failed', 'cancelled']) assert.equal(canRetryRun({ ...run, status }), true)
  for (const change of [{ status: 'running' }, { status: 'queued' }, { status: 'succeeded' },
    { generated: 2 }, { lora_asset_id: null }, { val_cache_id: null, runtime: { val_cache_id: 'cache' } }]) {
    assert.equal(canRetryRun({ ...run, ...change }), false)
  }
})

test('generation history only reads live previews and retains exact metadata for unavailable images', () => {
  const base = {
    id: 'gi-1', sample_id: 'current', origin: 'train_sample', status: 'succeeded',
    model_id: 'base-1', file_state: 'unverified', prompt_cache_id: 'cache-1', file_sha256: 'e'.repeat(64),
    retry_count: 2, created_at: date, params: {
      positive_prompt: '教室', seed: '9223372036854775807', source: { sample_id: 'old', step: 0 },
      runtime: { checkpoint_id: 'ckpt-1' }, cfg_scale: 1, steps: 6,
    },
  }
  const card = (item) => renderToStaticMarkup(createElement(GenerationCard, { item }))
  const detail = (item) => renderToStaticMarkup(createElement(GenerationDialog, { item }))
  assert.match(card(base), /src="\/api\/images\/current\?type=train_sample&amp;variant=thumbnail&amp;generation_id=gi-1"/)
  assert.match(card(base), /验证采样 · Step 0/)
  assert.match(detail({ ...base, origin: 'eval_sample' }), /type=eval_sample&amp;variant=original&amp;generation_id=gi-1/)
  const qwenDetails = detail({ ...base, origin: 'eval_sample', params: {
    ...base.params, negative_prompt: '模糊', runtime: { model_profile_id: 'qwen_image_21', image_digest: 'p4-digest' },
  } })
  for (const value of ['模糊', 'qwen_image_21', 'p4-digest', '下载 PNG 原图', 'rgba-preview']) assert.ok(qwenDetails.includes(value))
  for (const change of [{ file_state: 'purged' }, { sample_id: null }, { status: 'failed', file_state: 'none' }]) {
    const item = { ...base, ...change }
    assert.doesNotMatch(card(item) + detail(item), /\/api\/images\//)
    for (const text of [base.model_id, base.file_sha256, base.params.seed, 'ckpt-1', 'cache-1', '重试次数']) {
      assert.ok(detail(item).includes(text), text)
    }
  }
  assert.match(detail({ ...base, status: 'failed', error_detail: '执行失败' }), /执行失败/)
})

test('evaluation weights allow a baseline and distinct strengths in the range 0 to 1', () => {
  assert.deepEqual(parseWeights(' 0，.25、0.75, 1 '), [0, 0.25, 0.75, 1])
  for (const text of ['', '1.01', '-0.1', 'NaN', '0,foo', '0.5, .50', '0 .1 .2 .3 .4 .5 .6 .7 .8']) {
    assert.equal(parseWeights(text), null)
  }
})

test('training sample grids only request lazy thumbnails by training sample ID', () => {
  const samples = [0, 300].map(step => ({ id: 'sample_' + step, step, prompt_text: '提示词', prompt_index: 0 }))
  const html = renderToStaticMarkup(createElement(SampleMatrix, { samples }))
  for (const { id } of samples) assert.ok(html.includes(`src="/api/images/${id}?type=train_sample&amp;variant=thumbnail"`))
  assert.match(html, /loading="lazy"/)
  assert.doesNotMatch(html, /variant=original/)
})

test('ordinary review updates only the changed fields and preserves zero separately from clearing a score', () => {
  const sample = { verdict: 'fail', review_note: '构图', quality_score: 0, revision: 'v1' }
  assert.equal(reviewPatch(sample, 'fail', '构图', '0'), null)
  assert.deepEqual(reviewPatch(sample, 'fail', '构图', ''), { quality_score: null, revision: 'v1' })
  assert.deepEqual(reviewPatch(sample, null, '构图', '0'), { verdict: null, revision: 'v1' })
  assert.deepEqual(reviewPatch(sample, 'fail', '', '0'), { review_note: '', revision: 'v1' })
  assert.deepEqual(reviewPatch(sample, 'pass', '清晰', '100'), {
    quality_score: 100, verdict: 'pass', review_note: '清晰', revision: 'v1',
  })
  assert.deepEqual(reviewPatch({ verdict: null, review_note: '' }, null, '', '0'), { quality_score: 0 })
  for (const score of ['-1', '0.5', '101', '1e2', 'NaN']) {
    assert.equal(reviewPatch(sample, 'pass', '清晰', score), null)
  }
})

test('score ranges include both limits, ignore missing scores only when active and reject invalid limits', () => {
  const samples = [0, 23, 99, 100, null, undefined].map((quality_score, id) => ({ id: String(id), quality_score }))
  const select = (min, max) => scoreSelection([{ samples }], { min, max })
  assert.equal(select('', '').visible.size, 6)
  assert.deepEqual([...select('0', '').visible], ['0', '1', '2', '3'])
  assert.deepEqual([...select('', '0').visible], ['0'])
  assert.deepEqual([...select('23', '99').visible], ['1', '2'])
  assert.deepEqual([...select('100', '100').visible], ['3'])
  assert.equal(select('25', '90').error, '')
  assert.equal(select('25', '90').visible.size, 0)
  for (const [min, max] of [['25', '0'], ['-1', ''], ['1.5', '2'], ['', '101'], ['', 'NaN']]) {
    assert.ok(select(min, max).error)
    assert.equal(select(min, max).visible.size, 0)
  }
})

test('comparison pairs reordered prompts with exact seeds and preserves duplicate occurrences', () => {
  const sample = (id, index, key, seed) => ({
    id, prompt_index: index, prompt_text: '提示词 ' + key, seed_text: seed, status: 'succeeded', encoding_key: key,
  })
  const run = (id) => ({
    id, asset_snapshot: { name: '已删除权重', version: 'v1' }, lora_asset_id: null,
    width: 1920, height: 1088, lora_weight: 0.7, created_at: date,
  })
  const details = [
    { run: run('r1'), samples: [
      sample('a', 0, 'abc', '9223372036854775807'), sample('b', 1, 'xyz', '42'),
      { ...sample('c', 2, 'xyz', '42'), quality_score: 93 },
    ] },
    { run: run('r2'), samples: [
      sample('d', 0, 'xyz', '42'), sample('e', 1, 'abc', '9223372036854775806'), sample('f', 2, 'xyz', '42'),
    ] },
  ]
  const rows = Array.from(alignSamples(details).values())
  assert.deepEqual(rows.map((r) => Array.from(r.cells.values(), (s) => s.id)), [['a'], ['b', 'd'], ['c', 'f'], ['e']])
  const { visible } = scoreSelection(details, { min: '90', max: '' })
  const filtered = Array.from(alignSamples(details, visible).values())
  assert.deepEqual([...visible], ['c'])
  assert.deepEqual(filtered.map(r => Array.from(r.cells.values(), s => s.id)), [['c', 'f']])
  const html = renderToStaticMarkup(createElement(EvaluationMatrix, { details }))
  assert.match(html, /按质量评分筛选/)
  assert.match(html, /93 分/)
  assert.match(html, /未评分/)
  assert.match(html, /已删除权重/)
  assert.match(html, /提示词 abc/)
  assert.match(html, /9223372036854775807/)
  assert.ok(html.includes('src="/api/images/a?type=eval_sample&amp;variant=thumbnail"'))
  assert.doesNotMatch(html, /variant=original/)
  assert.match(html, /无此输入/)
})

test('a single validation job displays lazy thumbnails and the actual per-image seed', () => {
  const run = {
    id: 'r1', asset_snapshot: { name: 'LoRA', version: 'v3' }, runtime: { seed_mode: 'random' },
    total: 1, decided: 0, passed: 0, width: 1920, height: 1088, inference_steps: 9, cfg_scale: 1, lora_weight: 0.7,
  }
  const samples = [{
    id: 'eval_1', prompt_index: 0, seed_text: '9223372036854775807', prompt_text: '春日', status: 'succeeded',
    quality_score: 0, verdict: 'fail',
  }]
  const html = renderToStaticMarkup(createElement(EvaluationMatrix, { details: [{ run, samples }] }))
  assert.match(html, /最低分.*最高分.*清空评分筛选/)
  assert.match(html, /不通过.*0 分/)
  assert.match(html, /随机种子/)
  assert.match(html, /Seed 9223372036854775807/)
  assert.match(html, /9 步/)
  assert.match(html, /type=eval_sample&amp;variant=thumbnail/)
  assert.doesNotMatch(html, /variant=original|批次对比/)
})
