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
  canRetryRun, evaluationCaches, evaluationSeed, evaluationSources, isActiveRun, isDeletedAsset, isUnfinishedRun, sourceName,
} = await server.ssrLoadModule('/src/training/evaluations.ts')
const { WeightSourceField } = await server.ssrLoadModule('/src/training/EvaluationDialog.tsx')
const { evaluationTiming } = await server.ssrLoadModule('/src/training/evaluationTiming.ts')
const { default: EvaluationRunTable } = await server.ssrLoadModule('/src/training/EvaluationRunTable.tsx')
const { default: EvaluationPreview } = await server.ssrLoadModule('/src/training/EvaluationPreview.tsx')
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

test('Qwen evaluations and batch generation accept the verified P2 encoder alias only for the selected generation image', () => {
  const model = { id: 'qwen_image_21', capabilities: { tasks: ['evaluation', 'batch'] } }
  const q = { ...manifest, model_profile_id: model.id, text_encoder_precision: 'bf16' }
  const p2 = { ...image, id: 'encoder-only' }
  const p4 = { ...image, id: 'generation', image_digest: 'new' }
  const verified = { profileId: model.id, imageId: p4.id, encoderDigest: p2.image_digest }
  const options = evaluationSources([{ ...published, model_profile_id: model.id, base_model_id: 'base' }],
    [{ ...checkpoint, model_profile_id: model.id }], published.id, [model])
  assert.deepEqual(options.initial.input, { lora_asset_id: published.id })
  assert.deepEqual(options.training[0].input, { checkpoint_id: checkpoint.id })
  for (const batch of [false, true]) {
    const choices = evaluationCaches([q, legacy, { ...q, text_encoder_precision: 'fp8' }, { ...q, model_profile_id: 'minimax_h3_image' }],
      'base', sets, [p2, p4], batch, verified)
    assert.equal(choices.length, 1)
    assert.deepEqual(choices[0].images, [p4])
    for (const bad of [{ imageId: 'gone' }, { encoderDigest: 'other' }, { encoderDigest: undefined }]) {
      assert.deepEqual(evaluationCaches([q], 'base', sets, [p2, p4], batch, { ...verified, ...bad })[0].images, [])
    }
  }
})

test('Qwen history preserves negative prompts and flags comparisons with different generation settings', () => {
  const run = {
    id: 'q-run', width: 1024, height: 1024, inference_steps: 40, cfg_scale: 3.2, lora_weight: 0.5,
    type: 'evaluation', set_name: 'set', status: 'partial', generated: 1, total: 2, val_cache_id: manifest.id,
    asset_snapshot: { source_type: 'checkpoint', base_model_id: 'q-base', name: 'Qwen', version: 's4' },
    runtime: { model_profile_id: 'qwen_image_21', trainer_image: { image_ref: 'test:p4' },
      negative_prompt: '文字、模糊', val_cache_id: manifest.id },
  }
  const details = [{ run, samples: [] }]
  const render = () => renderToStaticMarkup(createElement(EvaluationMatrix, { details }))
  for (const value of ['文字、模糊', 'q-base', 'test:p4', 'CFG 3.2', manifest.id]) assert.ok(render().includes(value), value)
  details.push({ run: { ...run, id: 'another', runtime: { ...run.runtime, negative_prompt: '过曝' } }, samples: [] })
  assert.match(render(), /部分批次的基模或推理参数不同/)
  for (const type of ['evaluation', 'batch']) {
    const next = { ...run, type }
    assert.equal(canRetryRun(next), true)
    assert.equal(canRetryRun({ ...next, val_cache_id: null }), false)
  }
})

const started = '2026-12-18T02:00:00.000Z'
const finished = '2026-12-18T02:02:00.000Z'
const stats = {
  status: 'running', generated: 4, total: 8, started_at: started, finished_at: null, retry_count: 0,
}

test('live runtime uses the current attempt start and freezes on every terminal status', () => {
  assert.deepEqual(evaluationTiming(stats, Date.parse(finished)), {
    duration: '00:02:00', speed: '2.00 张/分', perImage: '30.0 秒/张',
  })
  const later = Date.parse(finished) + 60_000
  assert.equal(evaluationTiming(stats, later).duration, '00:03:00')
  for (const status of ['succeeded', 'partial', 'cancelled', 'failed']) {
    const run = { ...stats, status, finished_at: finished }
    assert.deepEqual(evaluationTiming(run, later), evaluationTiming(stats, Date.parse(finished)))
    assert.equal(evaluationTiming({ ...stats, status }, later).duration, '—')
  }
  assert.equal(evaluationTiming(stats, Date.parse(started) + 90061000).duration, '25:01:01')
})

test('exclude queue time, retained images and invalid clocks from generation speed', () => {
  const at = Date.parse(finished)
  for (const invalid of [
    { status: 'queued' }, { started_at: null }, { started_at: 'unknown' }, { finished_at: 'invalid' },
    { started_at: '2026-12-18T02:10:00.000Z' },
  ]) {
    assert.deepEqual(evaluationTiming({ ...stats, ...invalid }, at), { duration: '—', speed: '—', perImage: null })
  }
  const retry = { ...stats, retry_count: 1, generated: 8 }
  assert.equal(evaluationTiming(stats, Date.parse(started)).speed, '—')
  assert.equal(evaluationTiming({ ...stats, generated: 0 }, at).speed, '—')
  assert.equal(evaluationTiming(retry, at).speed, '—')
  assert.equal(evaluationTiming({ ...retry, attempt_generated: 0 }, at).speed, '—')
  assert.deepEqual(evaluationTiming({ ...retry, attempt_generated: 2 }, at), {
    duration: '00:02:00', speed: '1.00 张/分', perImage: '60.0 秒/张',
  })
})

test('pauses and queue waits freeze the last runtime and resume adds only the new active segment', () => {
  const later = Date.parse(finished) + 3600_000
  const paused = { ...stats, started_at: null, status: 'paused', prior_runtime_ms: 120_000 }
  for (const status of ['paused', 'queued']) {
    assert.deepEqual(evaluationTiming({ ...paused, status }, later), evaluationTiming(stats, Date.parse(finished)))
  }
  assert.equal(evaluationTiming({ ...paused, prior_runtime_ms: null }, later).duration, '—')
  const resumed = { ...paused, generated: 8, status: 'running', started_at: new Date(later).toISOString() }
  assert.deepEqual(evaluationTiming(resumed, later + 120_000), {
    duration: '00:04:00', speed: '2.00 张/分', perImage: '30.0 秒/张',
  })
  const retry = { ...resumed, status: 'succeeded', retry_count: 1, attempt_generated: 2,
    finished_at: new Date(later + 120_000).toISOString() }
  assert.equal(evaluationTiming(retry, later + 600_000).speed, '0.50 张/分')
})

test('ordinary jobs and DPO batches offer pause, resume and stop according to their state', () => {
  for (const type of ['evaluation', 'batch']) {
    const run = {
      ...stats, type, id: 'job', group_id: type === 'batch' ? 'g' : null, lora_asset_id: 'lora',
      asset_snapshot: published, created_at: started, runtime: { images_per_prompt: 4 }, val_cache_id: 'vc2_new',
    }
    const render = (status, busy = null) => renderToStaticMarkup(createElement(EvaluationRunTable, {
      runs: [{ ...run, status }], selectedIds: [], onFilter() {}, busy,
    }))
    for (const status of ['queued', 'running']) {
      const html = render(status)
      assert.match(html, /暂停批次 job.*停止批次 job/)
      assert.doesNotMatch(html, /继续批次|删除批次|删除整组/)
    }
    for (const html of [render('pausing'), render('running', { id: 'job', action: 'pause' })]) {
      assert.match(html, /暂停中/)
      assert.match(html, /<button[^>]*disabled=""[^>]*aria-label="暂停批次 job"/)
      assert.match(html, /<button[^>]*disabled=""[^>]*aria-label="停止批次 job"/)
      assert.doesNotMatch(html, /继续批次/)
    }
    const paused = render('paused')
    assert.match(paused, /已暂停.*继续批次 job.*停止批次 job/)
    assert.doesNotMatch(paused, /重试未完成项|删除批次|删除整组/)
    assert.equal(isActiveRun({ status: 'paused' }), false)
    assert.equal(isActiveRun({ status: 'pausing' }), true)
    assert.equal(isUnfinishedRun({ status: 'paused' }), true)
    for (const status of ['succeeded', 'cancelled', 'failed', 'partial']) {
      const html = render(status)
      assert.doesNotMatch(html, /暂停批次|继续批次|停止批次/)
      assert.match(html, type === 'batch' ? /aria-haspopup="dialog" aria-label="删除整组素材 job"/ : /删除批次 job/)
    }
  }
})

test('history presents progress, runtime and speed for both modes without rendering any images', () => {
  const run = {
    ...stats, id: 'a', type: 'evaluation', lora_asset_id: 'lora', lora_weight: 0.5,
    asset_snapshot: published, created_at: started, finished_at: finished, status: 'partial',
    runtime: {}, set_name: '验证集合', val_cache_id: 'vc2_new',
  }
  const group = { ...run, id: 'b', type: 'batch', runtime: { images_per_prompt: 4 }, status: 'succeeded',
    generated: 8, retry_count: 1, attempt_generated: 2 }
  const html = renderToStaticMarkup(createElement(EvaluationRunTable, {
    runs: [run, group], selectedIds: ['a'], onFilter() {}, busy: null,
  }))
  assert.match(html, /生成进度.*运行时长.*平均生成速度/)
  assert.match(html, /4 \/ 8.*00:02:00.*2.00 张\/分.*30.0 秒\/张/)
  assert.match(html, /DPO ×4.*第 1 次重试.*8 \/ 8.*1.00 张\/分/)
  assert.equal(html.match(/aria-label="查看任务 /g)?.length, 2)
  assert.equal(html.match(/type="checkbox"/g)?.length, 1)
  assert.match(html, /重试未完成项/)
  assert.match(html, /删除整组素材 b/)
  assert.doesNotMatch(html, /<img|<dialog|删除批次 b/)
})

test('the preview opens as a separate dialog and waits for the requested details', () => {
  const html = renderToStaticMarkup(createElement(EvaluationPreview, { ids: ['a'] }))
  assert.match(html, /<dialog.*eval-viewer.*图片预览.*关闭.*加载评测结果/)
  assert.doesNotMatch(html, /<img|<table/)
})
