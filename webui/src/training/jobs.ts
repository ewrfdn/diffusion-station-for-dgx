import type { ResolutionTier } from './generationSizes'
import { mossProfile, requiresImageProbe, supportsPromptSet } from './modelProfiles'
import { isMaskDataset } from './preferenceDatasets'
import type { ExportedDataset, ImageMode, LoraAsset, ModelProfile, TrainingCache } from './types'

export function modelFormDefaults(profile?: ModelProfile) {
  const defaults = profile?.defaults
  // Preserve the existing H3 style-training preset, which differs from raw API defaults.
  const legacy = !profile || profile.id === 'minimax_h3_image'
  return {
    rank: legacy ? 32 : defaults?.lora_rank ?? '',
    alpha: legacy ? 16 : defaults?.lora_alpha ?? '',
    learning_rate: legacy ? 3e-5 : defaults?.learning_rate ?? '',
    timestep_weighting: defaults?.timestep_weighting ?? 'pdd_balanced',
    val_width: defaults?.validation_width ?? 1920,
    val_height: defaults?.validation_height ?? 1088,
    val_steps: legacy ? undefined : defaults?.validation_steps,
    val_cfg: legacy ? undefined : defaults?.validation_cfg,
    target_modules: legacy ? undefined : defaults?.target_modules,
  }
}

export type TrainingObjective = 'sft' | 'flow_dpo'
// Mask DPO is a separate choice in the workbench. Both DPO paths use Flow-DPO on the trainer.
export type FormObjective = TrainingObjective | 'mask_dpo'
export const objectiveLabels = { sft: 'SFT', flow_dpo: 'Flow-DPO', mask_dpo: 'Mask DPO' }
export const defaultMaskRatio = 0.8

export function jobObjective(spec?: JobSpec): FormObjective {
  if (spec?.training?.objective !== 'flow_dpo') return 'sft'
  return spec.preference?.mask_count || spec.training.dpo_mask_ratio != null ? 'mask_dpo' : 'flow_dpo'
}
type DpoMode = 'low_memory' | 'standard'

export function isReadyTrainCache(cache: TrainingCache) {
  return cache.cache_type === 'train_feature' && cache.status === 'ready'
}

export function availableTrainCaches(caches: TrainingCache[], profiles: ModelProfile[] = []) {
  return caches.filter(cache => {
    if (!isReadyTrainCache(cache)) return false
    if (!cache.model_profile_id) return true // Pre-profile H3 cache list.
    const model = profiles.find(p => p.id === cache.model_profile_id)
    if (!model || model.compatible_backends?.includes(cache.backend_id) === false) return false
    const objective = cache.dataset_purpose === 'preference' ? 'flow_dpo' : 'sft'
    const caps = model.capabilities
    if (caps?.text_encoder_precisions && !caps.text_encoder_precisions.includes(cache.text_encoder_precision)) return false
    if (caps?.model_precisions && !caps.model_precisions.includes('bf16')) return false
    return caps ? caps.tasks.includes('train_dit') && caps.objectives.includes(objective) : model.id === 'minimax_h3_image'
  })
}

export function matchingValidationCaches(caches: TrainingCache[], train?: TrainingCache, encoderDigest?: string) {
  if (!train) return []
  const versioned = requiresImageProbe(train.model_profile_id)
  return caches.filter(c => {
    if (c.cache_type !== 'val_prompt' || c.status !== 'ready' || c.model_id !== train.model_id ||
      c.backend_id !== train.backend_id || c.cache_schema_version !== train.cache_schema_version) return false
    const visual = c.image_conditioning
    if (!supportsPromptSet(train.model_profile_id, undefined, c)) return false
    if (versioned || visual) {
      if (!encoderDigest || c.encoder_image_digest !== encoderDigest || !c.id.startsWith('vc2_') ||
        c.model_profile_id !== train.model_profile_id) return false
      if (versioned && c.text_encoder_precision !== train.text_encoder_precision) return false
    }
    if (!visual) return !c.prompts_snapshot?.some(p => p.mode || p.image_sha256s?.length)
    return visual.version === 1 && c.text_encoder_precision === 'bf16' && !!c.prompts_snapshot?.length &&
      c.prompts_snapshot.every(p => p.mode === 'edit' ? p.image_sha256s?.length === 1 :
        p.mode === 'reference' && !!p.image_sha256s?.length)
  })
}

export function defaultValidationCache(caches: TrainingCache[], current: Set<string>, triggerWord = '') {
  // Keep image generation opt-in even when the latest cache belongs to an image set.
  const candidates = caches.filter(c => !c.image_conditioning)
  // Preserve legacy-only installations. Once variants exist, never silently
  // substitute a different trigger (or an unknown one) for the requested word.
  const text = candidates.some(c => c.trigger_word != null)
    ? candidates.filter(c => c.trigger_word === triggerWord.trim()) : candidates
  const latest = text[0]
  return text.find(c => current.has(c.id) && c.val_prompt_set_id === latest?.val_prompt_set_id) ?? latest
}

export function validationForm(form: JobForm, cache?: TrainingCache): JobForm {
  const cfg = cache?.image_conditioning
  if (!cfg) return form
  // Use the cache only while selected. Preserve editable text sampling defaults.
  return {
    ...form, val_width: cfg.width, val_height: cfg.height, negative_prompt: cfg.negative_prompt ?? '',
    val_cfg: cfg.negative_prompt === null ? 1 : form.image_cfg ?? (Number(form.val_cfg) > 1 ? form.val_cfg : 2),
    parallel_generation: form.dual_node && form.parallel_generation,
  }
}

export function isReadySftCache(cache: TrainingCache) {
  return isReadyTrainCache(cache) && cache.dataset_purpose !== 'preference'
}

export function cachesForObjective(caches: TrainingCache[], objective: FormObjective, datasets?: ExportedDataset[]) {
  if (objective === 'sft') return caches.filter(isReadySftCache)
  const ids = datasets && new Set(datasets.filter(ds =>
    ds.purpose === 'preference' && isMaskDataset(ds) === (objective === 'mask_dpo')).map(ds => ds.id))
  return caches.filter(c => isReadyTrainCache(c) && c.dataset_purpose === 'preference' && c.backend_id === 'diffsynth_studio'
    && (ids ? ids.has(c.dataset_id ?? '') : objective === 'flow_dpo'))
}

export function versionsForCache(cache: TrainingCache | undefined, datasets: ExportedDataset[]) {
  if (cache?.dataset_purpose !== 'preference') return []
  const dataset = datasets.find(d => d.id === cache.dataset_id && d.purpose === 'preference')
  return dataset?.preference_versions?.filter(v =>
    (!v.model_id || v.model_id === cache.model_id) && v.pair_count > 0 && 2 * v.pair_count === cache.item_count
  ) ?? []
}

export function dpoBatchDefaults(pairCount: number, dualNode: boolean) {
  const dual = dualNode && pairCount >= 2
  return {
    dual_node: dual,
    gradient_accumulation_steps: Math.max(1, Math.floor(Math.min(8, pairCount) / (dual ? 2 : 1))),
  }
}

export function dpoBatchPlan(pairCount: number, dualNode: boolean, accumulation: number) {
  if (!Number.isInteger(pairCount) || !Number.isInteger(accumulation) || accumulation < 1 || accumulation > 256) return null
  const pairsPerStep = accumulation * (dualNode ? 2 : 1)
  if (pairsPerStep > pairCount) return null
  return { pairsPerStep, stepsPerEpoch: Math.floor(pairCount / pairsPerStep), dropped: pairCount % pairsPerStep }
}

type NumericInput = number | string

export interface JobForm {
  objective: FormObjective
  preference_version_id: string
  dpo_checkpoint_id?: string
  dpo_mode: DpoMode
  dpo_beta: NumericInput
  dpo_timestep_sampling: 'uniform' | 'stratified'
  dpo_anchor_ratio: NumericInput
  dpo_mask_ratio?: NumericInput
  display_name: string
  train_cache_id: string
  val_cache_id: string
  auto_validation?: boolean
  image_cfg?: NumericInput
  eval_at_step_zero?: boolean
  backend_id: string
  trainer_image_id?: string
  source_model_id?: string
  source_profile_id?: string
  dual_node: boolean
  parallel_generation: boolean
  parent_job_id: string | null
  init_checkpoint_id: string | null
  training_adapter: string
  training_adapter_strength: NumericInput
  rank: NumericInput
  alpha: NumericInput
  learning_rate: NumericInput
  lr_scheduler: string
  timestep_weighting: string
  epochs: NumericInput
  micro_batch_size: NumericInput
  gradient_accumulation_steps: NumericInput
  save_every_steps: NumericInput
  eval_every_steps: NumericInput
  caption_dropout: NumericInput
  val_resolution_tier?: ResolutionTier
  val_width: NumericInput
  val_height: NumericInput
  target_modules?: string[]
  extra_exclude?: string[]
  val_steps?: NumericInput
  val_cfg?: NumericInput
  negative_prompt?: string
}

export interface JobSpec {
  comfyui_lora_format?: { key_prefix?: string }
  train_cache_key?: string
  model_revision_sha256?: string
  feature_version?: string
  dataset_manifest_sha256?: string
  cache_schema_version?: string
  resolution_profile?: string | Record<string, unknown>
  upstream_commit?: string
  checkpoint_format?: string
  init_checkpoint_sha256?: string
  expected_resume_step?: number
  preference?: { version_id: string; pair_count: number; mask_count?: number; reference_checkpoint_id?: string }
  lora?: { rank?: number; alpha?: number; target_modules?: string[]; extra_exclude?: string[] }
  training?: {
    objective?: TrainingObjective
    dpo_mode?: DpoMode
    dpo_beta?: number
    dpo_timestep_sampling?: JobForm['dpo_timestep_sampling']
    dpo_anchor_ratio?: number
    dpo_mask_ratio?: number
    training_adapter_strength?: number
    micro_batch_size?: number
    gradient_accumulation_steps?: number
    learning_rate?: number
    lr_scheduler?: string
    timestep_weighting?: string
    epochs?: number
    save_every_steps?: number
    eval_every_steps?: number
    caption_dropout?: number
    warmup_ratio?: number
    optimizer?: string
    weight_decay?: number
    keep_last_snapshots?: number
    max_grad_norm?: number
    seed?: number
  }
  validation?: {
    enabled?: boolean; parallel_generation?: boolean; eval_at_step_zero?: boolean; width?: number; height?: number
    prompt_sizes?: Record<string, [number, number]>
    steps?: number; cfg_scale?: number; negative_prompt?: string; image_conditioning?: TrainingCache['image_conditioning']
  }
  model_weights?: { training_adapter?: string | null; precision?: string; text_encoder_precision?: string }
  runtime?: {
    callback_token?: string
    trainer_image?: { image_ref?: string }
    pg_timeout_seconds?: number
    progress_stall_timeout_seconds?: number
  }
  target_nodes?: string[]
  resume_mode?: string
}

export interface TrainJob {
  id: string
  display_name: string
  model_id: string
  model_profile_id: string
  backend_id: string
  trainer_image_id: string
  image_digest: string
  dataset_id: string
  train_cache_id: string
  val_cache_id: string | null
  parent_job_id: string | null
  init_checkpoint_id: string | null
  retry_count: number
  target_nodes: string[]
  spec: JobSpec
  status: 'running' | 'queued' | 'succeeded' | 'failed' | 'cancelled'
  current_stage: string
  current_step: number
  total_steps: number
  training_time_sec?: number | null
  avg_step_time_sec?: number | null
  latest_loss: number | null
  latest_resume_step: number | null
  last_published_step: number | null
  error_code: string | null
  error_detail: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface DpoSummary {
  pairs: number
  delta_chosen: number
  delta_rejected: number
  margin: number
  positive_fraction: number
  saturated_fraction: number
  anchor_loss: number
  loss: number
}

export interface DpoMetric extends Omit<DpoSummary, 'loss'> {
  grad_norm: number
  clip_factor: number
  clipped: boolean
  by_bin: DpoGroup[]
  by_type: Record<'repair' | 'original' | 'unknown', DpoGroup>
}

export type DpoGroup = DpoSummary | { pairs: 0 }

export interface Metric {
  dpo?: DpoMetric
  step: number
  loss: number
  ema_loss: number | null
  recorded_at?: string | null
  step_time_sec?: number | null
  samples_per_sec?: number | null
}

export interface Checkpoint {
  id: string
  step: number
  epoch: number
  loss: number | null
  file_size_bytes: number
  is_pruned: 0 | 1
  published_once: 0 | 1
  is_final: 0 | 1
}

export interface JobDetail {
  job: TrainJob
  batch_plan?: {
    samples: number
    world_size: number
    micro_batch_size: number
    gradient_accumulation_steps: number
    actual_accumulation_steps: number
    steps_per_epoch: number
    effective_batch_size: number
  } | null
  metrics: Metric[]
  checkpoints: Checkpoint[]
  samples: {
    id: string; step: number; prompt_text: string; prompt_index: number; generated_image_id?: string
    mode?: ImageMode; image_sha256s?: string[]; seed_text?: string
  }[]
  lora_assets: LoraAsset[]
}

export interface JobDeletion {
  deleted_nodes: string[]
  deleted_lora_assets: string[]
  total_freed_bytes: number
  deleted_checkpoints_count: number
  deleted_samples_count: number
  failed_nodes: Record<string, string>
}

export interface Adapters {
  recommended_dir: string
  items: { name: string; path: string; file_size_bytes: number }[]
}

export function isActive(job: TrainJob) {
  return job.status === 'running' || job.status === 'queued'
}

export function isResuming(job: TrainJob) {
  return isActive(job) && job.retry_count > 0
}

export function canPublishJob(job: TrainJob, profile?: ModelProfile) {
  if (!job.model_profile_id || job.model_profile_id === 'minimax_h3_image') return true
  return job.model_profile_id === 'qwen_image_21' && profile?.id === job.model_profile_id &&
    !!profile.capabilities?.tasks.includes('evaluation') &&
    job.spec?.checkpoint_format === 'diffsynth_qwen_image_21_v1' &&
    job.spec.comfyui_lora_format?.key_prefix === 'transformer.'
}

export function resumeWouldOverwrite(job: TrainJob) {
  return job.last_published_step != null && job.latest_resume_step != null &&
    job.last_published_step > job.latest_resume_step
}

export function sanitizeSpecForDisplay(spec: JobSpec) {
  if (!spec || typeof spec !== 'object') return {}
  const copy = { ...spec }
  if (copy.runtime && typeof copy.runtime === 'object') {
    const rt = { ...copy.runtime }
    delete rt.callback_token
    copy.runtime = rt
  }
  return copy
}

export function formatLearningRate(value?: number) {
  if (value == null) return '—'
  const num = Number(value)
  if (!Number.isFinite(num)) return String(value)
  if (num > 0 && num < 0.01) return num.toExponential()
  return String(num)
}

export function batchParams(microBatch: number, gradAccum: number, nodes: string[]) {
  const perForward = microBatch * nodes.length
  return { microBatch, gradAccum, nodes, perForward, globalBatch: perForward * gradAccum }
}

function sampleCoverage(count: number, steps: number, effective: number) {
  const used = Math.min(count, effective * steps)
  return { used, dropped: count - used, repeated: effective * steps - used }
}

export function reportedBatch(plan: JobDetail['batch_plan']) {
  if (!plan) return null
  const { samples, steps_per_epoch: steps, effective_batch_size: effective, actual_accumulation_steps: accumulation } = plan
  return { steps, effective, accumulation, ...sampleCoverage(samples, steps, effective) }
}

// The trainer drops incomplete accumulation windows unless the whole epoch fits in one.
export function epochPlan({ perForward, gradAccum, microBatch }: ReturnType<typeof batchParams>, count?: number) {
  if (!count || !Number.isInteger(count) || count < 1 || !Number.isInteger(perForward) || perForward < 1 ||
    !Number.isInteger(gradAccum) || gradAccum < 1 || gradAccum > 256) return null
  const batches = Math.floor(count / perForward)
  if (!batches && microBatch > 1) return null
  // For the legacy single-image path Accelerate can repeat a sample to fill both ranks.
  const accumulation = Math.min(gradAccum, Math.max(1, batches))
  const steps = Math.max(1, Math.floor(batches / accumulation))
  const effective = perForward * accumulation
  return { steps, accumulation, effective, ...sampleCoverage(count, steps, effective) }
}

export function extractJobParams(job: TrainJob) {
  const spec = job?.spec && typeof job.spec === 'object' ? job.spec : {}
  const lora = spec.lora || {}
  const training = spec.training || {}
  const validation = spec.validation || {}
  const modelWeights = spec.model_weights || {}
  const runtime = spec.runtime || {}
  const trainerImage = runtime.trainer_image || {}
  const nodes = job?.target_nodes?.length ? job.target_nodes : spec.target_nodes?.length ? spec.target_nodes : ['spark-0']
  const microBatch = Number(training.micro_batch_size ?? 1)
  const gradAccum = Number(training.gradient_accumulation_steps ?? 8)
  const rank = lora.rank != null ? Number(lora.rank) : null
  const alpha = lora.alpha != null ? Number(lora.alpha) : null
  const scale = rank && alpha != null ? alpha / rank : null
  return {
    spec,
    isDpo: training.objective === 'flow_dpo',
    lora,
    training,
    validation,
    modelWeights,
    runtime,
    trainerImage,
    ...batchParams(microBatch, gradAccum, nodes),
    rank,
    alpha,
    scale,
  }
}

export function jobDraft(job: TrainJob, checkpoint?: Checkpoint): Partial<JobForm> {
  const p = extractJobParams(job)
  return {
    // A clone retains the frozen reference even after a policy-only restart.
    // An explicitly selected checkpoint can instead seed an SFT child with a new cache.
    ...(p.isDpo && !checkpoint ? {
      objective: jobObjective(p.spec),
      ...(jobObjective(p.spec) === 'mask_dpo' ? { dpo_mask_ratio: p.training.dpo_mask_ratio ?? defaultMaskRatio } : {}),
      preference_version_id: p.spec.preference?.version_id ?? '',
      dpo_checkpoint_id: p.spec.preference?.reference_checkpoint_id,
      dpo_mode: p.training.dpo_mode ?? 'low_memory',
      dpo_beta: p.training.dpo_beta ?? 1000,
      dpo_timestep_sampling: p.training.dpo_timestep_sampling ?? 'uniform',
      dpo_anchor_ratio: p.training.dpo_anchor_ratio ?? 0,
    } : {}),
    display_name: checkpoint ? `${job.display_name}_from_s${checkpoint.step}` : `${job.display_name}_copy`,
    train_cache_id: p.isDpo && checkpoint ? '' : job.train_cache_id,
    source_model_id: job.model_id,
    source_profile_id: job.model_profile_id,
    trainer_image_id: p.isDpo && !checkpoint && !requiresImageProbe(job.model_profile_id) ? undefined : job.trainer_image_id,
    val_cache_id: job.val_cache_id ?? '',
    backend_id: job.backend_id,
    dual_node: p.nodes.length > 1,
    parallel_generation: p.validation.parallel_generation ?? false,
    eval_at_step_zero: p.validation.eval_at_step_zero ?? true,
    parent_job_id: checkpoint ? job.id : null,
    init_checkpoint_id: checkpoint?.id ?? null,
    training_adapter: p.isDpo ? '' : p.modelWeights.training_adapter || '',
    training_adapter_strength: p.training.training_adapter_strength ?? 1.0,
    rank: p.rank ?? 32,
    alpha: p.alpha ?? 16,
    target_modules: p.lora.target_modules,
    extra_exclude: p.lora.extra_exclude,
    learning_rate: p.training.learning_rate ?? 3e-5,
    lr_scheduler: p.training.lr_scheduler || 'cosine',
    timestep_weighting: p.isDpo && checkpoint && job.model_profile_id === mossProfile
      ? 'model_default' : p.training.timestep_weighting || 'pdd_balanced',
    epochs: p.training.epochs ?? 3,
    micro_batch_size: p.microBatch,
    gradient_accumulation_steps: p.gradAccum,
    save_every_steps: p.training.save_every_steps ?? 37,
    eval_every_steps: p.training.eval_every_steps ?? 37,
    caption_dropout: p.training.caption_dropout ?? 0.08,
    val_width: p.validation.width ?? 1920,
    val_height: p.validation.height ?? 1088,
    val_steps: p.validation.steps,
    val_cfg: p.validation.cfg_scale,
    negative_prompt: p.validation.negative_prompt,
  }
}

export function trainingJobRequest(form: JobForm, valCacheId: string, nodes: string[], profileId?: string) {
  const dpo = form.objective === 'flow_dpo' || form.objective === 'mask_dpo'
  const adapter = dpo ? '' : form.training_adapter.trim()
  return {
    display_name: form.display_name.trim(),
    train_cache_id: form.train_cache_id,
    val_cache_id: valCacheId || null,
    backend_id: form.backend_id,
    trainer_image_id: form.trainer_image_id || undefined,
    target_nodes: nodes,
    training_adapter: adapter || null,
    ...(dpo ? {
      preference_version_id: form.preference_version_id,
      ...(form.dpo_checkpoint_id ? { init_checkpoint_id: form.dpo_checkpoint_id } : {}),
      model_precision: 'bf16',
    } : {
      parent_job_id: form.parent_job_id,
      init_checkpoint_id: form.init_checkpoint_id,
      lora: {
        rank: Number(form.rank),
        alpha: Number(form.alpha),
        target_modules: form.target_modules,
        extra_exclude: form.extra_exclude,
      },
    }),
    training: {
      ...(dpo ? {
        objective: 'flow_dpo', dpo_mode: form.dpo_mode, dpo_beta: Number(form.dpo_beta),
        dpo_timestep_sampling: form.dpo_timestep_sampling ?? 'uniform',
        dpo_anchor_ratio: Number(form.dpo_anchor_ratio ?? 0),
        ...(form.objective === 'mask_dpo' ? { dpo_mask_ratio: Number(form.dpo_mask_ratio ?? defaultMaskRatio) } : {}),
      } : {}),
      epochs: Number(form.epochs),
      micro_batch_size: dpo ? 1 : Number(form.micro_batch_size),
      gradient_accumulation_steps: Number(form.gradient_accumulation_steps),
      learning_rate: Number(form.learning_rate),
      lr_scheduler: form.lr_scheduler,
      timestep_weighting: dpo ? 'uniform' : form.timestep_weighting,
      training_adapter_strength: adapter ? Number(form.training_adapter_strength) : 1,
      warmup_ratio: 0.05,
      optimizer: profileId === mossProfile ? 'adamw' : 'adamw8bit',
      weight_decay: 0.01,
      caption_dropout: dpo ? 0 : Number(form.caption_dropout),
      save_every_steps: Number(form.save_every_steps),
      eval_every_steps: Number(form.eval_every_steps),
      keep_last_snapshots: 2,
    },
    validation: {
      enabled: Boolean(valCacheId),
      parallel_generation: Boolean(valCacheId && form.parallel_generation),
      steps: form.val_steps == null ? undefined : Number(form.val_steps),
      cfg_scale: form.val_cfg == null ? undefined : Number(form.val_cfg),
      ...(valCacheId && Number(form.val_cfg) > 1 && form.negative_prompt?.trim() ? { negative_prompt: form.negative_prompt } : {}),
      ...(form.val_resolution_tier ? { resolution_tier: form.val_resolution_tier } : {
        width: Number(form.val_width), height: Number(form.val_height),
      }),
      eval_at_step_zero: form.eval_at_step_zero ?? true,
    },
  }
}
