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

const { batchParams, epochPlan, extractJobParams, jobDraft, trainingJobRequest, matchingValidationCaches, modelFormDefaults } =
  await server.ssrLoadModule('/src/training/jobs.ts')
const { default: BatchFields, batchSizesPath, trainingBatch, trainingImageError } = await server.ssrLoadModule('/src/training/BatchFields.tsx')
const { default: JobOutputs } = await server.ssrLoadModule('/src/training/JobOutputs.tsx')
const { default: PublishDialog } = await server.ssrLoadModule('/src/training/PublishDialog.tsx')
const { generationImagePath, verifiedGenerationImage, GuidanceFields, guidanceParams } =
  await server.ssrLoadModule('/src/training/GenerationFields.tsx')
const { evaluationSources } = await server.ssrLoadModule('/src/training/evaluations.ts')
const { outputSize, previewSizes, closestTier } = await server.ssrLoadModule('/src/training/generationSizes.ts')
const { default: GenerationResolution } = await server.ssrLoadModule('/src/training/GenerationResolution.tsx')
const { default: CreateJobDialog } = await server.ssrLoadModule('/src/training/CreateJobDialog.tsx')
const { default: JobParamsDialog } = await server.ssrLoadModule('/src/training/JobParamsDialog.tsx')
const { subscribeLanguage, serviceError } = await server.ssrLoadModule('/src/i18n.ts')
const single = ['spark-0']
const dual = ['spark-0', 'spark-1']
const supported = { micro_batch_sizes: [1, 2], image_digest: 'sha256:' + 'a'.repeat(64) }
const cache = { id: 'cache', backend_id: 'diffsynth_studio', cache_type: 'train_feature', status: 'ready', item_count: 9210 }
const qwen = {
  id: 'qwen_image_21', display_name: 'Qwen-Image-2.1 (7B)', compatible_backends: [cache.backend_id],
  defaults: {
    lora_rank: 32, lora_alpha: 32, learning_rate: 0.0001, timestep_weighting: 'model_default',
    validation_width: 1024, validation_height: 1024, validation_steps: 40, validation_cfg: 1,
    target_modules: ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0', 'img_mlp.proj', 'img_mlp.out', 'img_mlp.gate_layer'],
  },
  capabilities: {
    tasks: ['precache_train', 'precache_val', 'train_dit'], objectives: ['sft'], resolution_multiple: 32,
    timestep_weightings: ['model_default'], model_precisions: ['bf16'], text_encoder_precisions: ['bf16'],
    micro_batch_sizes: [1], custom_target_modules: false, training_adapter: false, parallel_generation: false,
  },
}
const qCache = { ...cache, model_profile_id: qwen.id, model_id: 'local-q', text_encoder_precision: 'bf16', cache_schema_version: 'v1' }
const trainer = {
  id: 'im/3', image_ref: 'train:v3', image_digest: supported.image_digest, status: 'active',
  backend_id: cache.backend_id, is_default: 1, cache_schema_version: 'v1',
}
const probe = { image_digest: trainer.image_digest, micro_batch_sizes: [1], encoder_image_digest: 'p2', cache_schema_version: 'v1' }
const generationProfile = { ...qwen, capabilities: {
  ...qwen.capabilities, tasks: [...qwen.capabilities.tasks, 'evaluation', 'batch'],
  parallel_generation: true, parallel_steps: [], cfg_scale: [1], cfg_scale_range: [1, 10], negative_prompt: true,
} }
function renderQwen(draft = {}) {
  return renderToStaticMarkup(createElement(CreateJobDialog, {
    draft, caches: [qCache], datasets: [], valPromptSets: [], plugins: { models: [qwen], backends: [{ id: cache.backend_id }] },
    images: [trainer, { ...trainer, id: 'expired', status: 'deprecated' }, { ...trainer, id: 'wrong', cache_schema_version: 'v0' }],
  }))
}

test('Qwen uses discovered LoRA targets and primary-node validation, with no H3 or unverified training options', () => {
  const html = renderQwen()
  for (const value of ['Qwen-Image-2.1 (7B) LoRA', 'model_default', 'CFG 1', 'value="40"', '1440 × 1088', 'value="0.0001"',
    'BF16', 'value="im/3" selected=""', ...qwen.defaults.target_modules]) assert.ok(html.includes(value), value)
  assert.doesNotMatch(html, /pdd_balanced|training-adapter|flow_dpo|value="expired"|value="wrong"|验证图按训练节点分配/)
  assert.match(html, /正在检查镜像和训练节点.*type="submit" disabled=""/s)
  assert.match(renderQwen({ target_modules: [] }), /请选择此模型支持的 LoRA 目标模块/)
  assert.match(renderQwen({ trainer_image_id: 'retired' }), /镜像已不可用/)
  assert.match(renderQwen({ micro_batch_size: 2 }), /请选择支持的每机 Batch Size/)
  const defaults = modelFormDefaults(qwen)
  const request = trainingJobRequest({
    ...defaults, display_name: 'q', training_adapter: '', micro_batch_size: 1, trainer_image_id: trainer.id,
    train_cache_id: qCache.id, target_modules: ['img_mlp.out'],
  }, 'vc2_q', dual)
  assert.deepEqual(request.lora.target_modules, ['img_mlp.out'])
  assert.equal(request.trainer_image_id, trainer.id)
  assert.equal(request.training.timestep_weighting, 'model_default')
  assert.deepEqual(request.validation, {
    enabled: true, parallel_generation: false, width: 1024, height: 1024, steps: 40, cfg_scale: 1, eval_at_step_zero: true,
  })
})

test('the compact job dialog keeps validation controls together and actions outside the scroll area', () => {
  const html = renderToStaticMarkup(createElement(CreateJobDialog, {
    draft: { val_cfg: 2, negative_prompt: 'blurry' }, caches: [qCache], valPromptSets: [],
    plugins: { models: [generationProfile], backends: [{ id: cache.backend_id }] }, images: [trainer],
  }))
  assert.ok(html.includes(`title="${trainer.image_ref} · ${trainer.image_digest}"`))
  const [fields, actions] = html.split('</fieldset>')
  assert.match(fields, /任务与数据.*节点与批量.*训练参数.*中途验证出图/s)
  assert.match(fields, /宽高须为 32 的倍数.*出图分辨率.*720p.*1080p.*4K.*采样步数.*name="cfg_scale".*blurry/s)
  assert.doesNotMatch(fields, /宽度（px）|高度（px）/)
  assert.match(actions, /^<\/div><div class="dialog-actions">.*type="submit"/s)
})

test('three short-edge tiers align each prompt independently and keep image-conditioned sizes locked', () => {
  assert.deepEqual(outputSize('16:9', '720p'), [1280, 704])
  assert.deepEqual(outputSize('9:16', '1080p'), [1088, 1920])
  assert.deepEqual(outputSize('1:1', '1080p'), [1088, 1088])
  assert.deepEqual(outputSize('16:9', '4k'), [3840, 2144])
  assert.deepEqual(outputSize('3:4', '4k', 16), [2160, 2880])
  assert.equal(closestTier(2144, 3840), '4k')
  const prompts = [{}, { aspect_ratio: '3:4' }, { aspect_ratio: '16:9' }, { aspect_ratio: '1:1' }, { aspect_ratio: 'auto' }]
  assert.deepEqual(previewSizes('1080p', undefined, prompts).map(row => row.size),
    [[1440, 1088], [1088, 1440], [1920, 1088], [1088, 1088]])
  const render = condition => renderToStaticMarkup(createElement(GenerationResolution, {
    prompts, tier: '4k', condition, onChange() {},
  }))
  const html = render()
  assert.equal((html.match(/type="radio"/g) ?? []).length, 3)
  assert.match(html, /720p.*1080p.*4K.*2880 × 2144.*2144 × 2880.*3840 × 2144.*2144 × 2144/)
  const locked = render({ width: 1024, height: 768 })
  assert.match(locked, /1024 × 768/)
  assert.doesNotMatch(locked, /radio/)
  const { validation } = trainingJobRequest({ display_name: 'Test', training_adapter: '', val_resolution_tier: '4k' }, 'vc2_q', dual)
  assert.equal(validation.resolution_tier, '4k')
  assert.ok(!('width' in validation) && !('height' in validation))
})

test('generation probes pin the selected image, task and node mode and verify its encoder identity', () => {
  for (const [task, mode] of [['evaluation', 'auto'], ['batch', 'dual'], ['train_dit', 'dual'], ['train_dit', 'single']]) {
    const [endpoint, params] = generationImagePath(generationProfile, trainer, task, mode).split('?')
    assert.equal(endpoint, '/training/generation-image')
    assert.deepEqual(Object.fromEntries(new URLSearchParams(params)), {
      model_profile_id: qwen.id, trainer_image_id: trainer.id, node_mode: mode, task,
    })
  }
  assert.equal(verifiedGenerationImage(trainer, probe), true)
  for (const rejected of [undefined, supported, { ...probe, image_digest: 'old' },
    { ...probe, cache_schema_version: 'other' }, { ...probe, encoder_image_digest: '' }]) {
    assert.equal(verifiedGenerationImage(trainer, rejected), false)
  }
  assert.equal(verifiedGenerationImage({ ...trainer, status: 'deprecated' }, probe), false)
})

test('CFG input follows model ranges and suppresses negative text at CFG 1 or without the capability', () => {
  const negative = '文字、模糊'
  const render = (scale, profile = generationProfile) =>
    renderToStaticMarkup(createElement(GuidanceFields, { profile, scale, negative }))
  assert.equal(render(1, qwen), '')
  assert.match(render(1), /name="negative_prompt"[^>]*disabled/)
  assert.doesNotMatch(render(1), /文字、模糊/)
  assert.match(render('2.5'), /min="1" max="10" step="any"/)
  assert.match(render('2.5'), /文字、模糊/)
  assert.deepEqual(guidanceParams(1, negative, generationProfile), { cfg_scale: 1 })
  assert.deepEqual(guidanceParams('2.5', negative, generationProfile), { cfg_scale: 2.5, negative_prompt: negative })
  assert.deepEqual(guidanceParams('10', ' ', generationProfile), { cfg_scale: 10 })
  for (const value of ['', '0.999', '10.1', 'NaN']) assert.equal(guidanceParams(value, negative, generationProfile), null)
  assert.equal(guidanceParams(3, 'a'.repeat(4001), generationProfile), null)
  assert.equal(guidanceParams(2.5, negative, { capabilities: { cfg_scale: [1] } }), null)
})

test('Qwen parallel training validation retains sampling fields during cloning and clears inactive negative inputs', () => {
  const validation = { enabled: true, parallel_generation: true, width: 1024, height: 1024, steps: 40,
    cfg_scale: 3.5, negative_prompt: '过曝', eval_at_step_zero: true }
  const draft = jobDraft({
    id: 'train_q', display_name: 'test', target_nodes: dual, train_cache_id: qCache.id, trainer_image_id: trainer.id,
    model_profile_id: qwen.id, val_cache_id: 'vc2_q', spec: { validation },
  })
  assert.equal(draft.negative_prompt, '过曝')
  assert.deepEqual(trainingJobRequest(draft, 'vc2_q', dual).validation, validation)
  assert.equal(trainingJobRequest({ ...draft, val_cfg: '1' }, 'vc2_q', dual).validation.negative_prompt, undefined)
  const off = trainingJobRequest(draft, '', dual).validation
  assert.equal(off.parallel_generation, false)
  assert.equal(off.negative_prompt, undefined)
})

test('publishing a validated Qwen checkpoint exposes the ComfyUI option and license while protecting published weights', () => {
  const spec = { checkpoint_format: 'diffsynth_qwen_image_21_v1', comfyui_lora_format: { key_prefix: 'transformer.' } }
  const job = { ...qCache, display_name: 'demo', id: 'train_q', status: 'succeeded', spec }
  const cp = { id: 'cp', step: 4, epoch: 1, file_size_bytes: 12 }
  const render = (profile, checkpoint = cp, source = job) =>
    renderToStaticMarkup(createElement(PublishDialog, { profile, checkpoint, job: source }))
  const html = render(generationProfile)
  assert.match(html, /同步到 ComfyUI/)
  assert.match(html, /Qwen-Image-2.1\/blob\/main\/LICENSE/)
  assert.match(html, /type="submit">确认发布/)
  assert.match(render(generationProfile, { ...cp, published_once: 1 }), /type="submit" disabled/)
  assert.match(render(qwen), /type="submit" disabled/)
  assert.match(render(generationProfile, cp, { ...job, spec: { ...spec, checkpoint_format: 'wrong' } }), /type="submit" disabled/)
  const outputs = renderToStaticMarkup(createElement(JobOutputs, {
    profile: generationProfile, detail: { job, checkpoints: [cp], samples: [] },
  }))
  assert.match(outputs, /发布 LoRA/)
})

test('Qwen image probes bind cache, node selection and pinned image and reject legacy or inconsistent replies', () => {
  const params = new URLSearchParams(batchSizesPath(qCache.id, cache.backend_id, dual, trainer.id).split('?')[1])
  assert.equal(params.get('trainer_image_id'), trainer.id)
  assert.deepEqual(params.getAll('target_nodes'), dual)
  assert.equal(trainingImageError(qCache, trainer, probe), '')
  for (const rejected of [undefined, supported, { ...probe, reason: 'old' }, { ...probe, image_digest: 'other' },
    { ...probe, cache_schema_version: 'old' }, { ...probe, encoder_image_digest: null }]) {
    assert.ok(trainingImageError(qCache, trainer, rejected))
  }
  assert.ok(trainingImageError(qCache, { ...trainer, status: 'deprecated' }, probe))
  assert.deepEqual(trainingBatch(batchParams(1, 2, dual), 32, supported, '', [1]).options, [1])
})

const qwenSizes = [1, 2, 4, 8]
const multiProbe = { ...probe, micro_batch_sizes: qwenSizes }
test('Qwen batch controls intersect model and image capabilities with the cache count on all selected nodes', () => {
  assert.equal(trainingImageError(qCache, trainer, multiProbe, 2), '')
  for (const bad of [{ ...multiProbe, micro_batch_sizes: '1,2,4,8' }, { ...multiProbe, micro_batch_sizes: [8] }]) {
    assert.ok(trainingImageError(qCache, trainer, bad, 2))
  }
  assert.ok(trainingImageError({ ...qCache, item_count: 1 }, trainer, multiProbe, 2))
  for (const nodes of [single, dual]) {
    for (const size of qwenSizes) {
      const batch = batchParams(size, 4, nodes)
      const samples = size * nodes.length
      const state = trainingBatch(batch, samples, multiProbe, '', qwenSizes)
      assert.deepEqual(state.options, qwenSizes.filter(s => s <= size))
      assert.equal(state.blocked, false)
      assert.deepEqual(state.plan, { accumulation: 1, effective: samples, steps: 1, used: samples, dropped: 0, repeated: 0 })
      if (size === 1) continue
      const small = trainingBatch(batch, samples - 1, multiProbe, '', qwenSizes)
      assert.equal(small.blocked, true)
      assert.deepEqual(small.options, qwenSizes.filter(s => s < size))
      assert.ok(small.error.includes(String(samples)))
      assert.equal(small.plan, null)
    }
  }
  const eight = batchParams(8, 4, dual)
  for (const result of [undefined, probe, { ...multiProbe, image_digest: '' }, { ...multiProbe, reason: 'offline' }]) {
    const state = trainingBatch(eight, 7163, result, '', qwenSizes)
    assert.equal(state.blocked, true)
    assert.deepEqual(state.options, [1])
    assert.equal(state.microBatch, 8)
    assert.equal(Boolean(state.error), !!result)
  }
  assert.deepEqual(trainingBatch(eight, 7163, multiProbe, 'offline', qwenSizes).options, [1])
  assert.deepEqual(trainingBatch(eight, 7163, multiProbe, '', [1, 2]).options, [1, 2])
  assert.deepEqual(trainingBatch(eight, 7163, supported, '', qwenSizes).options, [1, 2])
  assert.deepEqual(trainingBatch(eight, 7163, multiProbe, '', [1, 2, 4]).options, [1, 2, 4])
  assert.deepEqual(trainingBatch(eight, 7163, multiProbe, '', [1]).options, [1])
  const invalid = { ...multiProbe, micro_batch_sizes: [8, 1, 3, 8, 16] }
  assert.deepEqual(trainingBatch(eight, 7163, invalid, '', invalid.micro_batch_sizes).options, [1, 8])
})

test('1080p dynamic Qwen jobs retain the cache and batch through the form, snapshots and child jobs', () => {
  for (const size of [4, 8]) {
    const job = {
      id: 'qwen-batch', display_name: 'Qwen', model_profile_id: qwen.id, train_cache_id: 'fc_1080p_ar_xyz',
      trainer_image_id: trainer.id, target_nodes: dual, backend_id: qCache.backend_id,
      spec: { training: { micro_batch_size: size, gradient_accumulation_steps: 4, epochs: 3 } },
    }
    const batch = trainingBatch(batchParams(size, 4, dual), 7163, multiProbe, '', qwenSizes)
    const steps = size === 8 ? 111 : 223
    const effective = size * 8
    assert.deepEqual(batch.plan, {
      accumulation: 4, effective, steps, used: steps * effective, dropped: 7163 - steps * effective, repeated: 0,
    })
    assert.equal(extractJobParams(job).globalBatch, effective)
    for (const checkpoint of [undefined, { id: 'cp-q', step: 10 }]) {
      const form = jobDraft(job, checkpoint)
      const html = renderToStaticMarkup(createElement(BatchFields, { form, batch }))
      for (const s of qwenSizes) assert.ok(html.includes(`value="${s}"`))
      assert.ok(html.includes(`value="${size}" selected=""`))
      assert.ok(html.includes(`每次更新 ${effective} 张`))
      assert.ok(html.includes(`3 轮共 ${steps * 3} 步`))
      const payload = trainingJobRequest(form, 'vc2_q', dual)
      assert.equal(payload.train_cache_id, job.train_cache_id)
      assert.equal(payload.trainer_image_id, trainer.id)
      assert.equal(payload.training.micro_batch_size, size)
      assert.equal(payload.training.gradient_accumulation_steps, 4)
    }
  }
})

test('Qwen accepts the verified P2 encoder alias and excludes stale, legacy and unrelated validation manifests', () => {
  const valid = { ...qCache, id: 'vc2_q', cache_type: 'val_prompt', encoder_image_digest: 'p2' }
  const stale = [{ id: 'vc_old' }, { status: 'building' }, { model_id: 'other' }, { text_encoder_precision: 'fp8' },
    { encoder_image_digest: trainer.image_digest }, { cache_schema_version: 'legacy' }, { model_profile_id: 'minimax_h3_image' }]
  const all = [valid, ...stale.map(change => ({ ...valid, ...change }))]
  assert.deepEqual(matchingValidationCaches(all, qCache), [])
  assert.deepEqual(matchingValidationCaches(all, qCache, probe.encoder_image_digest), [valid])
})

test('Qwen child jobs keep their parent structure, allow warm restarts and exclude publication and external evaluation', () => {
  const job = {
    ...qCache, id: 'job-q', display_name: 'Qwen', train_cache_id: qCache.id, trainer_image_id: trainer.id,
    status: 'failed', target_nodes: single, latest_resume_step: 20,
    spec: { resume_mode: 'exact_state', expected_resume_step: 10, upstream_commit: 'upstream-id', model_revision_sha256: 'model-rev',
      feature_version: 'q-features', train_cache_key: 'q-key', checkpoint_format: 'q-format',
      lora: { rank: 16, alpha: 8, target_modules: ['attn.to_q'] }, training: { timestep_weighting: 'model_default' },
      validation: { width: 1024, height: 1024, steps: 40, cfg_scale: 1 }, runtime: { callback_token: 'never-show' } },
  }
  const cp = { id: 'cp', model_profile_id: qwen.id, step: 20, epoch: 1, file_size_bytes: 30 }
  const child = jobDraft(job, cp)
  assert.equal(child.parent_job_id, job.id)
  assert.equal(child.trainer_image_id, trainer.id)
  assert.deepEqual(child.target_modules, ['attn.to_q'])
  assert.match(renderQwen(child), /readOnly="" value="16"/i)
  const output = renderToStaticMarkup(createElement(JobOutputs, { detail: { job, checkpoints: [cp], samples: [] } }))
  assert.match(output, /仅权重热启动/)
  assert.match(output, /新建子任务/)
  assert.doesNotMatch(output, /发布 LoRA/)
  assert.deepEqual(evaluationSources([], [cp], '', [qwen]).training, [])
  const params = renderToStaticMarkup(createElement(JobParamsDialog, { job, loraAssets: [] }))
  for (const value of ['Step 10', 'Step 20', 'upstream-id', 'model-rev', 'q-key', 'q-features', 'q-format']) assert.ok(params.includes(value))
  assert.doesNotMatch(params, /never-show/)
})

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

test('H3 offers only batch sizes verified on the current image and nodes, including legacy caches', () => {
  const h3Sizes = [1, 2, 4, 8]
  const h3Probe = { ...supported, micro_batch_sizes: h3Sizes }
  const eight = batchParams(8, 2, dual)
  const model = { id: 'minimax_h3_image', display_name: 'H3' }
  const renderDraft = (micro_batch_sizes, model_precisions = ['bf16']) => renderToStaticMarkup(createElement(CreateJobDialog, {
    draft: { micro_batch_size: 8 }, images: [trainer], valPromptSets: [],
    caches: [{ ...cache, model_profile_id: model.id, resolution_profile: '4k_ar' }],
    plugins: { backends: [], models: [{ ...model, capabilities: {
      tasks: ['train_dit'], objectives: ['sft'], micro_batch_sizes, model_precisions,
    } }] },
  }))
  const pending = renderDraft(h3Sizes)
  assert.match(pending, /4k_ar.*正在检查训练镜像.*type="submit" disabled=""/s)
  assert.doesNotMatch(pending, /请选择支持的每机 Batch Size/)
  assert.match(renderDraft([1, 2]), /请选择支持的每机 Batch Size/)
  assert.doesNotMatch(renderDraft(h3Sizes, ['fp8']), /4k_ar/)
  for (const nodes of [single, dual]) {
    for (const size of h3Sizes) {
      const params = batchParams(size, 2, nodes)
      const options = h3Sizes.filter(s => s <= size)
      const verified = trainingBatch(params, size * nodes.length, h3Probe)
      assert.deepEqual(verified.options, options)
      assert.equal(verified.blocked, false)
      assert.equal(verified.plan.effective, size * nodes.length)
      const subset = trainingBatch(eight, 32, { ...h3Probe, micro_batch_sizes: options })
      assert.deepEqual(subset.options, options)
      assert.equal(subset.blocked, size !== 8)
    }
  }
  assert.deepEqual(trainingBatch(eight, 0, h3Probe).options, h3Sizes)
  assert.deepEqual(trainingBatch(eight, 15, h3Probe).options, [1, 2, 4])
  assert.deepEqual(trainingBatch(eight, 32, h3Probe, '', h3Sizes, trainer.image_digest).options, h3Sizes)
  for (const stale of [trainingBatch(eight, 32, h3Probe, '', h3Sizes, 'different-digest'),
    trainingBatch(eight, 32, h3Probe, 'offline'), trainingBatch(eight, 32, undefined)]) {
    assert.deepEqual(stale.options, [1])
    assert.equal(stale.blocked, true)
    const html = renderToStaticMarkup(createElement(BatchFields, {
      form: { micro_batch_size: 8, dual_node: true, gradient_accumulation_steps: 2, epochs: 1 }, batch: stale,
    }))
    assert.match(html, /<option disabled="" value="8" selected="">8<\/option>/)
  }
})

test('copy and checkpoint drafts retain the 4K H3 cache, batch, nodes and learning rate', () => {
  const job = {
    id: 'job', display_name: 'test', target_nodes: single, train_cache_id: 'fc_4k_ar_xyz', model_profile_id: 'minimax_h3_image',
    trainer_image_id: trainer.id,
    spec: { training: { micro_batch_size: 2, gradient_accumulation_steps: 5, learning_rate: 0.00001 } },
  }
  for (const size of [2, 4, 8]) {
    job.spec.training.micro_batch_size = size
    for (const checkpoint of [undefined, { id: 'checkpoint', step: 12 }]) {
      const draft = jobDraft(job, checkpoint)
      assert.equal(draft.init_checkpoint_id, checkpoint?.id ?? null)
      assert.equal(draft.dual_node, false)
      const payload = trainingJobRequest(draft, '', draft.dual_node ? dual : single)
      assert.equal(payload.train_cache_id, job.train_cache_id)
      assert.equal(payload.trainer_image_id, trainer.id)
      assert.equal(payload.training.micro_batch_size, size)
      assert.equal(payload.training.gradient_accumulation_steps, 5)
      assert.equal(payload.training.learning_rate, 0.00001)
      assert.equal(extractJobParams(job).globalBatch, size * 5)
    }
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

test('selected cache drives defaults, and a fresh request never injects H3 layer names or sampling steps', () => {
  const model = {
    id: 'test', display_name: 'Test model',
    defaults: {
      lora_rank: 8, lora_alpha: 4, learning_rate: 0.0001, timestep_weighting: 'native',
      validation_width: 1024, validation_height: 768, validation_steps: 40, validation_cfg: 2,
    },
    capabilities: {
      objectives: ['sft'], tasks: ['train_dit'], resolution_multiple: 16,
      timestep_weightings: ['native'], training_adapter: false, parallel_generation: false,
    },
  }
  const html = renderToStaticMarkup(createElement(CreateJobDialog, {
    draft: {}, caches: [{ ...cache, model_profile_id: model.id }], datasets: [], valPromptSets: [],
    plugins: { models: [{ id: 'minimax_h3_image' }, model], backends: [] },
  }))
  assert.match(html, /Test model LoRA/)
  assert.match(html, /value="native" selected=""/)
  assert.match(html, /宽高须为 16 的倍数.*短边约 720 px.*960 × 720/s)
  assert.doesNotMatch(html, /training-adapter-select|pdd_balanced/)
  const fresh = JSON.parse(JSON.stringify(trainingJobRequest({ display_name: 'new', training_adapter: '' }, '', single)))
  assert.equal('target_modules' in fresh.lora, false)
  assert.equal('steps' in fresh.validation, false)
  const draft = jobDraft({
    id: 'parent', display_name: 'source', target_nodes: single, train_cache_id: cache.id,
    spec: { lora: { target_modules: ['image.test'] }, validation: { steps: 40, cfg_scale: 2 } },
  }, { id: 'child', step: 10 })
  const copied = trainingJobRequest(draft, 'vc2_demo', single)
  assert.deepEqual(copied.lora.target_modules, ['image.test'])
  assert.equal(copied.validation.steps, 40)
  assert.equal(copied.validation.cfg_scale, 2)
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
    assert.match(serviceError('每机 2 张需要登记完整的 SHA-256 镜像摘要。'), /full SHA-256 image digest/)
    const mismatch = { ...supported, micro_batch_sizes: [1], reason: '训练节点的镜像摘要与登记值不一致，仅支持每机 1 张。' }
    const copied = trainingBatch(batchParams(2, 4, dual), 8, mismatch)
    assert.deepEqual(copied.options, [1])
    assert.equal(copied.blocked, true)
    assert.match(copied.message, /image digest.*one image per node/)
    assert.equal(trainingBatch(batchParams(1, 4, dual), 8, mismatch).blocked, false)
    assert.match(serviceError('Value error, 每机 Batch Size 必须为 1、2、4 或 8。'), /1, 2, 4 or 8/)
    assert.match(serviceError('每机多图仅支持 BF16 基模的普通 LoRA 训练。'), /BF16 base model/)
    assert.match(serviceError('所选 H3 镜像、节点或缓存不支持该批量，请重新核对每机 Batch Size。'), /H3 image, nodes or cache/)
    assert.match(serviceError('所选 Qwen 镜像或节点不支持该批量，请重新核对每机 Batch Size。'), /Qwen image or nodes/)
    assert.match(trainingBatch(batchParams(8, 1, dual), 15, multiProbe, '', qwenSizes).error, /at least 16 images/)
    assert.match(renderQwen(), /LoRA target modules/)
    assert.match(renderQwen(), /Checking the image on the training nodes/)
    const guidance = renderToStaticMarkup(createElement(GuidanceFields, { profile: generationProfile, scale: 1, negative: '' }))
    assert.match(guidance, /Negative prompts are used only when CFG is above 1/)
    assert.match(serviceError('Qwen 训练每个节点至少需要 1 张图，请减少节点。'), /at least one image per node/)
  } finally {
    browser.navigator.languages = ['zh-CN']
    browser.dispatchEvent(new globalThis.Event('languagechange'))
    unsubscribe()
    delete globalThis.window
  }
})
