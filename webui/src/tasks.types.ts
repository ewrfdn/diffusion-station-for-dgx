type ProcessingStatus = 'pending' | 'running' | 'succeeded' | 'failed'
export type TaskStatus = ProcessingStatus | 'pausing' | 'paused'
export type TaskAction = 'pause' | 'resume' | 'retry' | 'relabel'

export interface CaptionRunOptions {
  concurrency: number
  model_id?: number
  template_id?: number
  overwrite?: boolean
}

export interface CaptionReference {
  description: string
  source: string
}

interface CaptionParams {
  remark?: string | null
  archive_name?: string | null
  tags: string[]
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
  unmatched?: number
  scan_errors?: Array<{ image: string; message: string }>
  duplicates_removed?: number
  dedup_threshold?: number
  succeeded?: number
  reused?: number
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
  collection_id: string
  source_task_id?: string | null
  params: CaptionParams
}

export interface ExtractionTask extends TaskRecord {
  task_type: 'video_extract'
  params: { frame_interval: number; tags: string[]; snapshot?: never }
}

export type Task = CaptionTask | ExtractionTask

export interface TasksState {
  items: Task[] | null
  error: string
  refresh: () => void
  add: (task: Task) => void
  runAction: (id: string, action: TaskAction, options?: CaptionRunOptions) => Promise<Task | null>
  updating: ReadonlySet<string>
  remove: (id: string) => Promise<void>
}

export interface CaptionCollection {
  id: string
  name: string
  description: string
  status: 'active' | 'deleted'
  active_total: number
  deleted_total: number
  busy: boolean
  created_at: string
  updated_at: string
}

export interface CaptionItem {
  id: number
  task_id: string
  collection_id: string
  rel_path: string
  path: string
  file_sha256: string
  phash: string
  tags: string[]
  attribute: Record<string, unknown>
  revision: number
  image_id: number | null
  image_url: string
  status: 'active' | 'deleted'
  processing_status: ProcessingStatus
  caption: string | null
  attempts: number
  last_error: string | null
  last_call_id: number | null
  created_at: string
  updated_at: string
}

export interface CaptionTaskCounts {
  active_total: number
  deleted_total: number
  succeeded: number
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
