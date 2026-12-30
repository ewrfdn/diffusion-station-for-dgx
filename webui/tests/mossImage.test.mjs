import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { fileURLToPath, URL } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)), configFile: false,
  server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  optimizeDeps: { noDiscovery: true },
})
after(() => server.close())
const load = path => server.ssrLoadModule('/src/training/' + path)
const { default: CreateJobDialog } = await load('CreateJobDialog.tsx')
const { default: JobOutputs } = await load('JobOutputs.tsx')
const { cacheModels, resolutionLabel } = await load('cacheModels.ts')
const { requiresImageProbe, supportsPromptSet } = await load('modelProfiles.ts')
const { availableTrainCaches, jobDraft, matchingValidationCaches, modelFormDefaults, trainingJobRequest } = await load('jobs.ts')
const { evaluationCaches, evaluationInput, evaluationSources } = await load('evaluations.ts')
const { generationImagePath, guidanceParams } = await load('GenerationFields.tsx')
const render = (component, props) => renderToStaticMarkup(createElement(component, props))

const backend = 'diffsynth_studio'
const moss = {
  id: 'moss_image_base', display_name: 'MOSS-Image-Base (5B)', compatible_backends: [backend],
  defaults: {
    lora_rank: 32, lora_alpha: 32, learning_rate: 1e-4, timestep_weighting: 'model_default',
    validation_width: 1024, validation_height: 1024, validation_steps: 50, validation_cfg: 3,
    target_modules: ['proj.q', 'proj.k', 'proj.v', 'proj.o', 'proj.ffn_up_gate', 'proj.ffn_down'],
  },
  resolution_presets: [{ name: '1080p_ar', label: '1080p · Dynamic', mode: 'max_pixels', align_multiple: 16 }],
  capabilities: {
    tasks: ['precache_train', 'precache_val', 'train_dit', 'evaluation', 'batch'], objectives: ['sft', 'flow_dpo'],
    resolution_multiple: 16, timestep_weightings: ['model_default'], model_precisions: ['bf16'],
    text_encoder_precisions: ['bf16'], micro_batch_sizes: [1], custom_target_modules: false, training_adapter: false,
    parallel_generation: true, cfg_scale_range: [1, 10], negative_prompt: true, checkpoint_format: 'diffsynth_moss_image_v1',
  },
}
const model = { id: 'local-moss', model_profile_id: moss.id }
const plugins = { models: [moss], backends: [{ id: backend }] }
const image = { id: 'im1', image_ref: 'diffsynth:arm64', status: 'active', backend_id: backend, cache_schema_version: 'v1',
  is_default: 1, image_digest: 'sha256:image' }
const train = { id: 'fc_sft', cache_type: 'train_feature', item_count: 16, model_profile_id: moss.id, model_id: model.id,
  status: 'ready', backend_id: backend, cache_schema_version: 'v1', text_encoder_precision: 'bf16' }
const opts = { plugins, valPromptSets: [], images: [image], caches: [train] }
const form = draft => render(CreateJobDialog, { ...opts, draft })

test('MOSS follows advertised BF16 and preference capabilities for cache creation, export and training', () => {
  const limited = { ...plugins, models: [{ ...moss, capabilities: { ...moss.capabilities, objectives: ['sft'] } }] }
  for (const masked of [false, true]) {
    const [choice] = cacheModels([model], plugins, true, true, masked)
    assert.equal(choice.id, model.id)
    assert.equal(choice.precision, 'bf16')
    assert.match(resolutionLabel(choice.profile.resolution_presets[0]), /1920×1072/)
    assert.deepEqual(cacheModels([model], limited, true, true, masked), [])
  }
  assert.deepEqual(availableTrainCaches([train, { ...train, text_encoder_precision: 'fp8' },
    { ...train, backend_id: 'other' }], plugins.models), [train])
  assert.deepEqual(availableTrainCaches([train], []), [])
})

test('SFT uses the profile defaults and refuses missing images and larger microbatches', () => {
  const html = form({})
  for (const value of ['MOSS-Image-Base (5B) LoRA', 'model_default', '宽高须为 16 的倍数', 'value="50"', 'value="3"',
    'value="im1" selected=""', '正在检查镜像和训练节点', ...moss.defaults.target_modules]) assert.ok(html.includes(value), value)
  assert.doesNotMatch(html, /H3_|pdd_balanced|training-adapter-select|准备图像缓存/)
  assert.match(form({ trainer_image_id: 'removed' }), /镜像已不可用.*type="submit" disabled/s)
  assert.match(form({ micro_batch_size: 2 }), /请选择支持的每机 Batch Size.*type="submit" disabled/s)
  const request = trainingJobRequest({ ...modelFormDefaults(moss), display_name: 'style', objective: 'sft',
    training_adapter: '', micro_batch_size: 1, trainer_image_id: image.id }, 'vc2_text', ['spark-0'], moss.id)
  assert.equal(request.training.optimizer, 'adamw')
  assert.equal(request.lora.rank, 32)
  assert.equal(request.lora.alpha, 32)
  assert.deepEqual(request.lora.target_modules, moss.defaults.target_modules)
  assert.equal(request.training.timestep_weighting, 'model_default')
  assert.equal(request.validation.steps, 50)
  assert.equal(request.validation.cfg_scale, 3)
})

test('new jobs use the selected model optimizer even after switching caches', () => {
  const draft = { display_name: 'test', training_adapter: '', source_profile_id: moss.id }
  const optimizer = (form, profileId) => trainingJobRequest(form, '', ['spark-0'], profileId).training.optimizer
  for (const objective of ['sft', 'flow_dpo', 'mask_dpo']) {
    for (const profileId of ['minimax_h3_image', 'qwen_image_21', undefined]) {
      assert.equal(optimizer({ ...draft, objective }, profileId), 'adamw8bit')
      assert.equal(optimizer({ ...draft, objective, source_profile_id: profileId }, moss.id), 'adamw')
    }
  }
})

test('Flow and Mask DPO preserve the selected image, require a native reference and do not leak DPO settings into SFT', () => {
  for (const masked of [false, true]) {
    const objective = masked ? 'mask_dpo' : 'flow_dpo'
    const version = { id: 'pairs', pair_count: 8, model_id: model.id, source_checkpoint_id: null,
      mask_count: masked ? 3 : 0, created_at: '2026-12-21T00:00:00Z' }
    const dataset = { id: 'ds', purpose: 'preference', preference_versions: [version], mask_count: version.mask_count }
    const cache = { ...train, id: 'fc_dpo', dataset_id: dataset.id, dataset_purpose: dataset.purpose }
    const draft = { objective, dpo_anchor_ratio: 0.1, dpo_timestep_sampling: 'stratified' }
    const html = render(CreateJobDialog, { ...opts, draft, caches: [cache], datasets: [dataset] })
    assert.match(html, /MOSS-Image-Base \(5B\)_(Mask|Flow)-DPO/)
    assert.match(html, /训练镜像.*value="im1" selected="".*请选择用于 DPO 训练的原生 LoRA 检查点.*type="submit" disabled/s)
    assert.match(html, /正例锚定比例/)
    assert.match(html, /六档分层轮换/)
    assert.equal(html.includes('局部损失比例'), masked)
    assert.doesNotMatch(html, /H3_|LoRA Rank|每机 Batch Size|training-adapter-select/)
    const parent = { id: 'job', display_name: 'moss', model_id: model.id, model_profile_id: moss.id,
      train_cache_id: cache.id, trainer_image_id: image.id, backend_id: backend, spec: {
        training: { ...draft, objective: 'flow_dpo', timestep_weighting: 'uniform', dpo_mask_ratio: masked ? 0.8 : undefined },
        preference: { version_id: version.id, mask_count: version.mask_count, reference_checkpoint_id: 'cp' },
      } }
    const body = trainingJobRequest(jobDraft(parent), '', ['spark-0'], moss.id)
    assert.equal(body.training.optimizer, 'adamw')
    assert.equal(body.trainer_image_id, image.id)
    assert.equal(body.init_checkpoint_id, 'cp')
    assert.equal(body.model_precision, 'bf16')
    assert.equal(body.training.objective, 'flow_dpo')
    assert.equal(body.training.timestep_weighting, 'uniform')
    assert.equal(body.training.dpo_anchor_ratio, 0.1)
    assert.equal(body.training.dpo_timestep_sampling, 'stratified')
    assert.equal(body.training.dpo_mask_ratio, masked ? 0.8 : undefined)
    const sft = jobDraft(parent, { id: 'new-cp', step: 1 })
    assert.equal(sft.timestep_weighting, 'model_default')
    assert.equal(sft.train_cache_id, '')
    assert.equal(sft.init_checkpoint_id, 'new-cp')
  }
})

test('validation, native checkpoints and batch generation stay text-only and use the verified encoder', () => {
  const set = { id: 'set', kind: 'text', items: [{ mode: 't2i' }] }
  const text = { ...train, cache_type: 'val_prompt', id: 'vc2_text', val_prompt_set_id: set.id,
    encoder_image_digest: 'encoder', prompts_snapshot: [{ text: 'hello' }] }
  const visual = { ...text, id: 'vc2_edit', image_conditioning: { version: 1 }, prompts_snapshot: [{ mode: 'edit', image_sha256s: ['x'] }] }
  assert.equal(supportsPromptSet(moss.id, set), true)
  assert.equal(supportsPromptSet(moss.id, { ...set, kind: 'image' }), false)
  assert.equal(supportsPromptSet(moss.id, { ...set, items: [{ mode: 'reference' }] }), false)
  assert.deepEqual(matchingValidationCaches([text, visual], train, 'encoder'), [text])
  assert.equal(requiresImageProbe(moss.id), true)
  assert.match(generationImagePath(moss, image, 'evaluation', 'auto'), /model_profile_id=moss_image_base/)
  assert.deepEqual(guidanceParams(3, 'blur', moss), { cfg_scale: 3, negative_prompt: 'blur' })
  const verified = { profileId: moss.id, imageId: image.id, encoderDigest: 'encoder' }
  const cp = { id: 'native', model_profile_id: moss.id, base_model_id: model.id, job_id: 'job', job_name: 'test', step: 4 }
  const sources = evaluationSources([{ ...cp, status: 'active' }], [cp], '', plugins.models)
  assert.deepEqual(sources.published, [])
  for (const batch of [false, true]) {
    const choices = evaluationCaches([text, visual], model.id, [set], [image], batch, verified)
    assert.deepEqual(choices, [{ cache: text, set, images: [image] }])
    assert.deepEqual(evaluationCaches([text], model.id, [set], [image], batch, { ...verified, encoderDigest: 'old' })[0].images, [])
    assert.deepEqual(evaluationInput(model, sources.training[0], '1', batch),
      { base_model_id: model.id, checkpoint_id: cp.id, weights: [1] })
  }
  const job = { id: 'job', model_profile_id: moss.id, status: 'failed', spec: { checkpoint_format: moss.capabilities.checkpoint_format } }
  const html = render(JobOutputs, { profile: moss, detail: { job, checkpoints: [cp], samples: [] } })
  assert.match(html, /原生 Checkpoint.*仅权重热启动/s)
  assert.doesNotMatch(html, /发布 LoRA/)
})
