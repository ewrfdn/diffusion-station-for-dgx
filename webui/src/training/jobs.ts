import type { LoraAsset, TrainingCache } from './types'

export function isReadyTrainCache(cache: TrainingCache) {
  return cache.cache_type === 'train_feature' && cache.status === 'ready'
}

export function isReadySftCache(cache: TrainingCache) {
  return isReadyTrainCache(cache) && cache.dataset_purpose !== 'preference'
}

type NumericInput = number | string

export interface JobForm {
  display_name: string
  train_cache_id: string
  val_cache_id: string
  backend_id: string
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
  val_width: NumericInput
  val_height: NumericInput
}

export interface JobSpec {
  lora?: { rank?: number; alpha?: number; target_modules?: string[]; extra_exclude?: string[] }
  training?: {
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
  validation?: { enabled?: boolean; parallel_generation?: boolean; width?: number; height?: number; steps?: number; cfg_scale?: number }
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
  latest_loss: number | null
  latest_resume_step: number | null
  last_published_step: number | null
  error_code: string | null
  error_detail: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface Metric {
  step: number
  loss: number
  ema_loss: number | null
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
  samples: { id: string; step: number; prompt_text: string; prompt_index: number }[]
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
    display_name: checkpoint ? `${job.display_name}_from_s${checkpoint.step}` : `${job.display_name}_copy`,
    train_cache_id: job.train_cache_id,
    val_cache_id: job.val_cache_id ?? '',
    backend_id: job.backend_id,
    dual_node: p.nodes.length > 1,
    parallel_generation: p.validation.parallel_generation ?? false,
    parent_job_id: checkpoint ? job.id : null,
    init_checkpoint_id: checkpoint?.id ?? null,
    training_adapter: p.modelWeights.training_adapter || '',
    training_adapter_strength: p.training.training_adapter_strength ?? 1.0,
    rank: p.rank ?? 32,
    alpha: p.alpha ?? 16,
    learning_rate: p.training.learning_rate ?? 3e-5,
    lr_scheduler: p.training.lr_scheduler || 'cosine',
    timestep_weighting: p.training.timestep_weighting || 'pdd_balanced',
    epochs: p.training.epochs ?? 3,
    micro_batch_size: p.microBatch,
    gradient_accumulation_steps: p.gradAccum,
    save_every_steps: p.training.save_every_steps ?? 37,
    eval_every_steps: p.training.eval_every_steps ?? 37,
    caption_dropout: p.training.caption_dropout ?? 0.08,
    val_width: p.validation.width ?? 1920,
    val_height: p.validation.height ?? 1088,
  }
}

export function trainingJobRequest(form: JobForm, valCacheId: string, nodes: string[]) {
  const adapter = form.training_adapter.trim()
  return {
    display_name: form.display_name.trim(),
    train_cache_id: form.train_cache_id,
    val_cache_id: valCacheId || null,
    backend_id: form.backend_id,
    target_nodes: nodes,
    training_adapter: adapter || null,
    parent_job_id: form.parent_job_id,
    init_checkpoint_id: form.init_checkpoint_id,
    lora: {
      rank: Number(form.rank),
      alpha: Number(form.alpha),
      target_modules: ['attn.qkv_proj', 'attn.out_proj', 'mlp.fc1', 'mlp.fc2'],
      extra_exclude: ['adaln_proj'],
    },
    training: {
      epochs: Number(form.epochs),
      micro_batch_size: Number(form.micro_batch_size),
      gradient_accumulation_steps: Number(form.gradient_accumulation_steps),
      learning_rate: Number(form.learning_rate),
      lr_scheduler: form.lr_scheduler,
      timestep_weighting: form.timestep_weighting,
      training_adapter_strength: adapter ? Number(form.training_adapter_strength) : 1,
      warmup_ratio: 0.05,
      optimizer: 'adamw8bit',
      weight_decay: 0.01,
      caption_dropout: Number(form.caption_dropout),
      save_every_steps: Number(form.save_every_steps),
      eval_every_steps: Number(form.eval_every_steps),
      keep_last_snapshots: 2,
    },
    validation: {
      enabled: Boolean(valCacheId),
      parallel_generation: Boolean(valCacheId && form.parallel_generation),
      steps: 6,
      cfg_scale: 1.0,
      width: Number(form.val_width),
      height: Number(form.val_height),
      eval_at_step_zero: true,
    },
  }
}
