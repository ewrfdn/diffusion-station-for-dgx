import { t } from '../i18n'
import type { TrainerImage, TrainingCache, ValPromptSet } from './types'
import type { PreferenceGroup } from './preferences'

export const evaluationPath = '/loras/evaluations'
export const maxWeights = 8
export const maxSeed = '9223372036854775807'
export type SeedMode = 'cached' | 'fixed' | 'random'
export const verdictNames = { get pass() { return t('通过') }, get fail() { return t('不通过') }, get unsure() { return t('待确认') } }
export type Verdict = keyof typeof verdictNames

export interface EvaluationRun {
  id: string
  type: 'evaluation' | 'batch'
  group_id: string | null
  lora_asset_id: string | null
  val_cache_id: string | null
  asset_snapshot: { id: string; name: string; version: string; base_model_id: string; trigger_word: string }
  lora_sha256: string
  runtime: {
    val_cache_id: string
    trainer_image: { image_ref: string }
    seed_mode?: SeedMode
    seed?: string | null
    images_per_prompt?: number
  }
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
  group?: PreferenceGroup | null
}

// A comparison only contains ordinary jobs. A batch opens its own group.
export function selectCreatedRuns(runs: EvaluationRun[]) {
  return (runs[0]?.type === 'batch' ? runs.slice(0, 1) : runs).map((run) => run.id)
}

export function isActiveRun(run: EvaluationRun) {
  return run.status === 'queued' || run.status === 'running'
}

export function canRetryRun(run: EvaluationRun) {
  return (run.status === 'failed' || run.status === 'cancelled' || run.status === 'partial') &&
    run.generated < run.total && !!run.lora_asset_id && !!run.val_cache_id
}

export function evaluationCaches(
  caches: TrainingCache[], modelId: string | undefined, sets: ValPromptSet[], images: TrainerImage[],
  batch = false,
) {
  const setsById = new Map(sets.map((set) => [set.id, set]))
  return caches.flatMap((cache) => {
    const set = setsById.get(cache.val_prompt_set_id ?? '')
    const legacy = cache.id.startsWith('vc_')
    if ((batch && legacy) || !set || !modelId || cache.model_id !== modelId || cache.backend_id !== 'diffsynth_studio' ||
      cache.cache_type !== 'val_prompt' || cache.status !== 'ready' || !cache.prompts_snapshot?.length ||
      (!legacy && (!cache.id.startsWith('vc2_') || !cache.encoder_image_digest))) return []
    const compatible = images.filter((image) => image.status === 'active' && image.backend_id === cache.backend_id &&
      (image.cache_schema_version ?? 'v1') === (cache.cache_schema_version ?? 'v1') &&
      (legacy || image.image_digest === cache.encoder_image_digest))
    return [{ cache, set, images: compatible }]
  })
}

export function groupOptions(sourceId: string, count: string) {
  const images = Number(count)
  if (!sourceId.startsWith('vc2_') || !Number.isInteger(images) || images < 2 || images > 32) return null
  return { type: 'batch', group_type: 'DPO', images_per_prompt: images, seed_mode: 'random' } as const
}

export function evaluationSeed(mode: SeedMode, text: string) {
  if (mode !== 'fixed') return { seed_mode: mode }
  // Keep 64-bit seeds out of JavaScript's floating-point number conversion.
  const seed = text.trim()
  if (!/^\d{1,19}$/.test(seed) || BigInt(seed) > BigInt(maxSeed)) return null
  return { seed_mode: mode, seed: BigInt(seed).toString() }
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
