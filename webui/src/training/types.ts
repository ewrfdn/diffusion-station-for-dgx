import type { CaptionCollection } from '../tasks.types'
export interface ClusterNode {
  node_id: string
  role: 'master' | 'worker'
  online: boolean
  rdma_ip: string
  hardware: {
    mem_total_gb: number
    mem_available_gb: number
    disk_free_gb: number
    gpu_util_pct: number
    gpu_temp_c: number
    rdma_link_up: boolean
    rdma_speed_gbps: number
  }
}

export interface ClusterStatus {
  agent_online: boolean
  master_node_id: string
  registry_host?: string
  registry_mode?: string
  nodes: ClusterNode[]
}

export interface ResolutionPreset {
  name: string
  label?: string
  mode: 'max_pixels' | 'fixed'
  max_pixels?: number | null
  width?: number | null
  height?: number | null
  align_multiple: number
}

export interface ModelProfile {
  id: string
  display_name: string
  compatible_backends?: string[]
  resolution_presets?: ResolutionPreset[]
  defaults?: {
    lora_rank: number
    lora_alpha: number
    target_modules?: string[]
    learning_rate?: number
    timestep_weighting?: string
    validation_steps: number
    validation_cfg: number
    validation_width: number
    validation_height: number
  }
  capabilities?: {
    tasks: string[]
    objectives: string[]
    required_components?: string[]
    text_encoder_precisions?: string[]
    model_precisions?: string[]
    micro_batch_sizes?: number[]
    feature_version?: string
    custom_target_modules?: boolean
    timestep_weightings: string[]
    cfg_scale: number[]
    cfg_scale_range?: [number, number] | null
    negative_prompt?: boolean
    parallel_steps?: number[]
    resolution_multiple: number
    training_adapter: boolean
    parallel_generation: boolean
  }
}

export interface Plugins {
  source?: 'fallback' | 'train-agent'
  models: ModelProfile[]
  backends: {
    id: string
    display_name: string
    capabilities?: { supports_multi_node: boolean }
    default_docker_image?: string
  }[]
}

export interface LocalModel {
  id: string
  display_name: string
  model_profile_id: string
  bind_mode: 'bundle_dir' | 'component_assembly'
  total_bytes: number
  revision_sha256: string
  created_at: string
}

export interface TrainerImage {
  id: string
  image_ref: string
  image_digest: string
  cache_schema_version?: string
  backend_id: string
  upstream_commit: string
  synced_nodes: string[]
  is_default: 0 | 1
  status: 'active' | 'deprecated'
  notes: string
  created_at: string
}

export interface PreferenceVersion {
  id: string
  mask_count?: number
  model_id?: string
  model_revision_sha256?: string
  group_ids?: string[]
  source_checkpoint_id?: string | null
  source_lora_name?: string | null
  display_name: string
  group_id: string
  pair_count: number
  pairs_sha256: string
  created_at: string
}

export interface ExportedDataset {
  purpose?: 'sft' | 'preference'
  mask_count?: number
  rl_collection_id?: string | null
  rl_export_type?: 'mask_dpo' | 'flow_dpo'
  mask_collection_id?: string
  mask_revision?: number
  mask_is_latest?: boolean
  preference_versions?: PreferenceVersion[]
  collection_ids: string[]
  id: string
  display_name: string
  trigger_word: string
  sample_count: number
  shard_count: number
  total_bytes: number
  mount_dir: string
  created_at: string
}

export type ImageMode = 'edit' | 'reference'
export interface ValidationImage {
  image_id: number
  original_name: string
  file_sha256: string
  position: number
}

export const promptRatios = ['16:9', '9:16', '1:1', '4:3', '3:4', '3:2', '2:3', '5:4', '4:5'] as const
export type PromptRatio = 'auto' | typeof promptRatios[number]

export interface ValPrompt {
  aspect_ratio?: PromptRatio
  id: string
  use_trigger?: boolean
  mode?: 't2i' | ImageMode
  images?: ValidationImage[]
  label: string
  prompt_text: string
  seed: number
  seed_text?: string
}

export interface ValPromptSet {
  id: string
  kind?: 'text' | 'image'
  revision: string
  name: string
  description: string
  items: ValPrompt[]
  updated_at: string
}

export interface CacheSource {
  cache_type: 'train_feature' | 'val_prompt'
  dataset_id: string | null
  val_prompt_set_id: string | null
}

export interface TrainingCache extends CacheSource {
  id: string
  trigger_word?: string | null
  model_profile_id?: string
  dataset_purpose?: ExportedDataset['purpose'] | null
  prompts_snapshot?: {
    aspect_ratio?: PromptRatio
    source_text?: string; use_trigger?: boolean
    label: string; text: string; seed: number; seed_text?: string; mode?: ImageMode; image_sha256s?: string[]
  }[] | null
  image_conditioning?: { version: number; width: number; height: number; negative_prompt: string | null } | null
  encoder_image_digest?: string | null
  cache_schema_version?: string
  created_at: string
  backend_id: string
  model_id: string
  cache_key: string
  resolution_profile: string | null
  text_encoder_precision: string
  item_count: number
  total_bytes: number
  synced_nodes: string[]
  status: 'building' | 'ready' | 'failed' | 'evicted'
}

export interface PrecacheJob extends CacheSource {
  id: string
  feature_cache_id: string
  current_stage: string
  target_nodes: string[]
  status: 'queued' | 'running' | 'pausing' | 'paused' | 'succeeded' | 'failed' | 'cancelled'
  processed_count: number
  total_count: number
  samples_per_sec: number | null
  eta_seconds: number | null
  can_pause: boolean
  can_resume: boolean
  error_detail: string | null
}

export interface LoraAsset {
  id: string
  model_profile_id?: string
  base_model_id: string
  name: string
  version: string
  trigger_word: string
  rank: number
  alpha: number
  recommended_weight: number
  file_size_bytes: number
  sha256: string
  source_job_id: string | null
  source_checkpoint_id: string | null
  comfyui_link_path: string | null
  notes: string
  status: 'active' | 'archived'
  created_at: string
}

export interface TrainingData {
  cluster: ClusterStatus | null
  plugins: Plugins
  localModels: LocalModel[]
  images: TrainerImage[]
  datasets: ExportedDataset[]
  collections: CaptionCollection[]
  valPromptSets: ValPromptSet[]
  caches: TrainingCache[]
  precacheJobs: PrecacheJob[]
  loraAssets: LoraAsset[]
}

export type TrainingTabProps<K extends keyof TrainingData> = Pick<TrainingData, K> & {
  onRefresh: () => void
}
