import { t } from '../i18n'
import type { TrainingCache } from './types'

export const evaluationPath = '/loras/evaluations'
export const maxWeights = 8
export const verdictNames = { get pass() { return t('通过') }, get fail() { return t('不通过') }, get unsure() { return t('待确认') } }
export type Verdict = keyof typeof verdictNames

export interface EvaluationRun {
  id: string
  lora_asset_id: string | null
  val_cache_id: string | null
  asset_snapshot: { id: string; name: string; version: string; base_model_id: string; trigger_word: string }
  lora_sha256: string
  runtime: { val_cache_id: string; trainer_image: { image_ref: string } }
  set_name: string
  lora_weight: number
  width: number
  height: number
  inference_steps: number
  cfg_scale: number
  status: 'queued' | 'running' | 'partial' | 'succeeded' | 'failed' | 'cancelled'
  stage: string
  error_detail: string | null
  created_at: string
  total: number
  generated: number
  decided: number
  passed: number
}

export interface EvaluationSample {
  id: string
  prompt_index: number
  prompt_text: string
  label: string
  encoding_key: string
  seed_text: string
  status: 'pending' | 'running' | 'succeeded' | 'failed' | 'cancelled'
  error_detail: string | null
  verdict: Verdict | null
  review_note: string
}

export interface EvaluationDetail {
  run: EvaluationRun
  samples: EvaluationSample[]
}

export function isActiveRun(run: EvaluationRun) {
  return run.status === 'queued' || run.status === 'running'
}

export function canRetryRun(run: EvaluationRun) {
  return (run.status === 'failed' || run.status === 'cancelled' || run.status === 'partial') &&
    run.generated < run.total && !!run.lora_asset_id && !!run.val_cache_id
}

export function legacySnapshots(caches: TrainingCache[], modelId: string | undefined, setId: string) {
  return caches.filter((cache) => cache.cache_type === 'val_prompt' && cache.status === 'ready' &&
    cache.model_id === modelId && cache.val_prompt_set_id === setId &&
    cache.backend_id === 'diffsynth_studio' && cache.id.startsWith('vc_'))
}

export function parseWeights(text: string) {
  const parts = text.trim().split(/[,，、\s]+/)
  if (parts.length > maxWeights || parts.some((part) => !/^(?:\d+\.?\d*|\.\d+)$/.test(part))) return null
  const weights = parts.map(Number)
  if (weights.some((value) => value > 1) || new Set(weights).size !== weights.length) return null
  return weights
}

// Set edits can reorder or duplicate prompts. Align each occurrence with the
// same text encoding and exact 64-bit seed, independent of its old position.
export function alignSamples(details: EvaluationDetail[]) {
  const rows = new Map<string, { prompt: EvaluationSample; cells: Map<string, EvaluationSample> }>()
  for (const { run, samples } of details) {
    const seen = new Map<string, number>()
    for (const sample of [...samples].sort((a, b) => a.prompt_index - b.prompt_index)) {
      const pair = sample.encoding_key + ':' + sample.seed_text
      const occurrence = seen.get(pair) ?? 0
      seen.set(pair, occurrence + 1)
      const key = pair + ':' + occurrence
      const row = rows.get(key) ?? { prompt: sample, cells: new Map<string, EvaluationSample>() }
      row.cells.set(run.id, sample)
      rows.set(key, row)
    }
  }
  return rows
}

export function runTitle(run: EvaluationRun) {
  return `${run.asset_snapshot.name} ${run.asset_snapshot.version} · ${run.lora_weight === 0 ? t('基模 (0)') : t('权重 ') + run.lora_weight}`
}
