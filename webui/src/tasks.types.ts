export type TaskStatus = 'pending' | 'running' | 'succeeded' | 'failed'

export interface CaptionReference {
  description: string
  source: string
}

interface CaptionParams {
  template_id: number
  model_id: number
  concurrency: number
  overwrite: boolean
  references: CaptionReference[]
  snapshot: {
    template_name: string
    prompt_role: 'system' | 'user'
    system_prompt: string
    references: { bytes: number; sha256: string }[]
  }
}

interface TaskSummary {
  has_manual_caption?: boolean
  error?: string
  errors?: Array<string | { video?: string; message?: string; error?: string }>
  videos_total?: number
  videos_processed?: number
  images_total?: number
  images_extracted?: number
  images_deleted?: number
  duplicates_removed?: number
  dedup_threshold?: number
  succeeded?: number
  skipped?: number
  failed?: number
  running?: number
  pending?: number
  deleted?: number
  calls_total?: number
  input_tokens?: number
  cached_tokens?: number
  cache_write_tokens?: number
  cache_hit_rate?: number
  output_tokens?: number
  reasoning_tokens?: number
  total_tokens?: number
}

interface TaskRecord {
  id: string
  input_dir: string
  output_dir: string
  result_dir: string | null
  created_by: string
  created_at: string
  started_at: string | null
  finished_at: string | null
  status: TaskStatus
  deletion_pending: boolean
  summary: TaskSummary | null
}

export interface CaptionTask extends TaskRecord {
  task_type: 'image_caption'
  params: CaptionParams
}

export interface ExtractionTask extends TaskRecord {
  task_type: 'video_extract'
  params: { frame_interval: number; snapshot?: never }
}

export type Task = CaptionTask | ExtractionTask

export interface TasksState {
  items: Task[] | null
  error: string
  refresh: () => void
  add: (task: Task) => void
  retry: (id: string) => Promise<Task | null>
  retrying: ReadonlySet<string>
  remove: (id: string) => Promise<void>
}

export interface CaptionItem {
  id: number
  task_id: string
  rel_path: string
  path: string
  sidecar_path: string
  image_id: number | null
  image_url: string
  status: TaskStatus | 'skipped'
  caption: string | null
  attempts: number
  last_error: string | null
  last_call_id: number | null
  updated_at: string
  deleted_at: string | null
}

export interface CaptionItemDetail extends CaptionItem {
  sidecar_exists: boolean
  sidecar_json: Record<string, unknown> | null
  sidecar_error: string | null
}

export interface CaptionTaskCounts {
  active_total: number
  deleted_total: number
  succeeded: number
  skipped: number
  failed: number
  pending: number
  running: number
}

export interface CaptionItemList {
  items: CaptionItem[]
  total: number
  counts: CaptionTaskCounts
}

export interface LlmCallRecord {
  id: number
  task_id: string
  task_input_dir: string | null
  template_name: string | null
  item_id: number | null
  item_rel_path: string | null
  template_id: number | null
  model_id: number | null
  model_key: string
  attempt: number
  status: 'succeeded' | 'failed'
  http_status: number | null
  error: string | null
  prefix_hash: string
  caption: string | null
  input_tokens: number | null
  cached_tokens: number | null
  cache_write_tokens: number | null
  output_tokens: number | null
  reasoning_tokens: number | null
  total_tokens: number | null
  usage_json: Record<string, unknown> | null
  latency_ms: number | null
  started_at: string
  finished_at: string
}
