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
const {
  canRetryRun, evaluationCaches, evaluationSeed, evaluationSources, isDeletedAsset, sourceName,
} = await server.ssrLoadModule('/src/training/evaluations.ts')
const { WeightSourceField } = await server.ssrLoadModule('/src/training/EvaluationDialog.tsx')
const { default: EvaluationMatrix } = await server.ssrLoadModule('/src/training/EvaluationMatrix.tsx')

test('fixed seeds keep their full precision and reject values outside the backend range', () => {
  for (const seed of ['0', '9007199254740993', '9223372036854775807']) {
    assert.deepEqual(evaluationSeed('fixed', seed), { seed_mode: 'fixed', seed })
  }
  assert.equal(evaluationSeed('fixed', ' 00042 ').seed, '42')
  for (const input of ['', '  ', 'abc', '-1', '1.5', '1e4', '1 2', '9223372036854775808', '99999999999999999999']) {
    assert.equal(evaluationSeed('fixed', input), null)
  }
})

test('cached and random seeds never send an old fixed value', () => {
  for (const mode of ['cached', 'random']) {
    assert.deepEqual(evaluationSeed(mode, '12345'), { seed_mode: mode })
    assert.deepEqual(evaluationSeed(mode, ''), { seed_mode: mode })
  }
})

const sets = [{ id: 'set-A' }, { id: 'set-B' }]
const image = { backend_id: 'diffsynth_studio', status: 'active', image_digest: 'encoder' }
const legacy = {
  id: 'vc_old', cache_type: 'val_prompt', status: 'ready', val_prompt_set_id: 'set-A',
  model_id: 'base', backend_id: image.backend_id, prompts_snapshot: [{ label: 'prompt' }],
}
const manifest = { ...legacy, id: 'vc2_new', val_prompt_set_id: 'set-B', encoder_image_digest: 'encoder' }

const checkpoint = {
  id: 'ck1', job_name: '草地', job_id: 'train_x', step: 0, base_model_id: 'base', trigger_word: 'meadow',
}
const published = {
  id: 'lora', name: '春季', version: 'v3', sha256: 'a'.repeat(64), base_model_id: 'other',
  recommended_weight: 0.75, status: 'active', source_checkpoint_id: 'ck1',
}
const renderSources = (options, source = options.initial) =>
  renderToStaticMarkup(createElement(WeightSourceField, { options, source, onChange() {} }))

test('unpublished checkpoints work without assets in both modes and disambiguate identical job names', () => {
  const options = evaluationSources([], [checkpoint, { ...checkpoint, id: 'ck2', job_id: 'train_y' }], '')
  assert.deepEqual(options.initial.input, { checkpoint_id: 'ck1' })
  assert.equal(options.initial.weight, '1')
  const html = renderSources(options)
  assert.match(html, /训练 Checkpoint/)
  assert.match(html, /草地 · Step 0 · train_x/)
  assert.match(html, /草地 · Step 0 · train_y/)
  assert.match(html, /meadow/)
  assert.match(html, /<input(?=[^>]*value="asset")[^>]*disabled/)
  assert.match(html, /<input(?=[^>]*value="checkpoint")[^>]*checked/)
  assert.doesNotMatch(html, /<select[^>]*disabled|暂无可用权重/)
  for (const batch of [false, true]) {
    const choices = evaluationCaches([manifest], options.initial.baseModelId, sets, [image], batch)
    assert.equal(choices[0].cache.id, manifest.id)
  }
})

test('a published asset deep link retains its own weight and never sends a checkpoint ID', () => {
  const assets = [{ ...published, id: 'first' }, published, { ...published, id: 'old', status: 'archived' }]
  const options = evaluationSources(assets, [checkpoint], 'lora')
  assert.deepEqual(options.initial.input, { lora_asset_id: 'lora' })
  assert.equal(options.initial.weight, '0.75')
  assert.deepEqual(options.training[0].input, { checkpoint_id: 'ck1' })
  assert.deepEqual(evaluationCaches([manifest], options.initial.baseModelId, sets, [image]), [])
  const html = renderSources(options)
  assert.match(html, /已发布的 LoRA/)
  assert.match(html, /训练 Checkpoint/)
  assert.doesNotMatch(html, /asset:old|checkpoint:ck1/)
  assert.equal(evaluationSources(assets, [checkpoint], 'old').initial, undefined)
  assert.match(renderSources(evaluationSources([], [], '')), /暂无可用权重/)
})

test('weight type precedes a single filtered selector and only checkpoints explain the original file requirement', () => {
  const options = evaluationSources([published], [checkpoint], '')
  const assetHtml = renderSources(options)
  const checkpointHtml = renderSources(options, options.training[0])
  for (const html of [assetHtml, checkpointHtml]) {
    assert.match(html, /权重类型.*role="radiogroup".*name="weight_type".*<select name="weight_source"/)
    assert.equal(html.match(/<select /g).length, 1)
  }
  assert.match(assetHtml, /<input(?=[^>]*value="asset")[^>]*checked/)
  assert.match(assetHtml, /春季 · v3/)
  assert.doesNotMatch(assetHtml, /草地|原始训练权重|meadow/)
  assert.match(checkpointHtml, /<input(?=[^>]*value="checkpoint")[^>]*checked/)
  assert.match(checkpointHtml, /草地 · Step 0/)
  assert.match(checkpointHtml, /原始训练权重.*重试时需保留原文件/)
  assert.doesNotMatch(checkpointHtml, /春季/)
  assert.match(renderSources(evaluationSources([published], [], '')), /<input(?=[^>]*value="checkpoint")[^>]*disabled/)
})

test('checkpoint history is distinct from deleted LoRAs and can request a retry without publication', () => {
  const snapshot = { source_type: 'checkpoint', source_job_id: 'train_x', source_checkpoint_id: 'ck1', name: '草地', version: 'Step 0' }
  const run = { status: 'partial', generated: 1, total: 2, lora_asset_id: null, val_cache_id: 'vc2_new', asset_snapshot: snapshot }
  assert.match(sourceName(snapshot), /草地 Step 0 · train_x/)
  assert.equal(isDeletedAsset(run), false)
  for (const type of ['evaluation', 'batch']) assert.equal(canRetryRun({ ...run, type }), true)
  assert.equal(canRetryRun({ ...run, val_cache_id: null }), false)
  assert.equal(canRetryRun({ ...run, asset_snapshot: { ...snapshot, source_type: 'asset' } }), false)
  assert.equal(canRetryRun({ ...run, asset_snapshot: { source_checkpoint_id: 'ck1' } }), false)
  const details = ['train_x', 'train_y'].map((id) => ({
    run: { ...run, id, asset_snapshot: { ...snapshot, source_job_id: id }, lora_weight: 1, set_name: '春季' },
    samples: [],
  }))
  const html = renderToStaticMarkup(createElement(EvaluationMatrix, { details }))
  assert.match(html, /草地 Step 0 · train_x/)
  assert.match(html, /草地 Step 0 · train_y/)
  assert.doesNotMatch(html, /已删除/)
})

test('prompt cache selection preserves the correct set for each ready snapshot of the selected base model', () => {
  const choices = evaluationCaches([
    legacy, manifest, { ...legacy, status: 'building' }, { ...legacy, model_id: 'else' },
    { ...legacy, val_prompt_set_id: 'missing' }, { ...legacy, backend_id: 'else' },
    { ...legacy, cache_type: 'train_feature' }, { ...legacy, prompts_snapshot: [] },
    { ...manifest, encoder_image_digest: null }, { ...manifest, id: 'unknown' },
  ], 'base', sets, [image])
  assert.deepEqual(choices.map(({ cache, set }) => [cache.id, set.id]), [['vc_old', 'set-A'], ['vc2_new', 'set-B']])
  assert.deepEqual(evaluationCaches([legacy, manifest], undefined, sets, [image]), [])
})

test('all caches require a compatible schema, and per-prompt manifests also pin the encoder image', () => {
  const other = { ...image, image_digest: 'other' }
  const [first, second] = evaluationCaches([legacy, manifest], 'base', sets, [
    image, other, { ...image, cache_schema_version: 'v2' }, { ...image, status: 'deprecated' }, { ...image, backend_id: 'other' },
  ])
  assert.deepEqual(first.images, [image, other])
  assert.deepEqual(second.images, [image])
  assert.deepEqual(evaluationCaches([manifest], 'base', sets, [other])[0].images, [])
})
