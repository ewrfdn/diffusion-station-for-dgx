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

export function extractJobParams(job: TrainJob) {
  const spec = job?.spec && typeof job.spec === 'object' ? job.spec : {}
  const lora = spec.lora || {}
  const training = spec.training || {}
  const validation = spec.validation || {}
  const modelWeights = spec.model_weights || {}
  const runtime = spec.runtime || {}
  const trainerImage = runtime.trainer_image || {}
  const nodes = (job?.target_nodes?.length ? job.target_nodes : spec.target_nodes) || ['spark-0']
  const microBatch = Number(training.micro_batch_size || 1)
  const gradAccum = Number(training.gradient_accumulation_steps || 1)
  const globalBatch = microBatch * gradAccum * Math.max(nodes.length, 1)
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
    nodes,
    microBatch,
    gradAccum,
    globalBatch,
    rank,
    alpha,
    scale,
  }
}
