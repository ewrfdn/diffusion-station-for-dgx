import { t } from '../i18n'
import { formatSizes } from './generationSizes'
import { mossProfile, supportsPromptSet } from './modelProfiles'
import type { ImageMode, LocalModel, LoraAsset, ModelProfile, TrainerImage, TrainingCache, ValPromptSet } from './types'
import type { PreferenceGroup } from './preferences'
import { maxValidationPrompts } from './validationManifests'

export const evaluationPath = '/loras/evaluations'
export const runPath = (id: string) => `${evaluationPath}/${encodeURIComponent(id)}`
export const maxWeights = 8
export const maxSeed = '9223372036854775807'
export type SeedMode = 'cached' | 'fixed' | 'random'
export type EvaluationAction = 'pause' | 'resume' | 'cancel' | 'retry' | 'delete'
export const verdictNames = { get pass() { return t('通过') }, get fail() { return t('不通过') }, get unsure() { return t('待确认') } }
export type Verdict = keyof typeof verdictNames

export interface EvaluationCheckpoint {
  id: string
  job_id: string
  job_name: string
  step: number
  base_model_id: string
  model_profile_id?: string
  trigger_word: string
  sha256: string
  is_final: boolean
  created_at: string
}

export interface WeightSource {
  key: string
  label: string
  baseModelId: string
  profileId?: string
  triggerWord: string
  weight: string
  input: { lora_asset_id: string } | { checkpoint_id: string }
}

export function evaluationModels(models: LocalModel[], profiles: ModelProfile[]) {
  return models.flatMap(model => {
    const profile = profiles.find(p => p.id === model.model_profile_id)
    if (!profile || profile.compatible_backends?.includes('diffsynth_studio') === false) return []
    const tasks = profile.capabilities?.tasks
    if (tasks ? !tasks.includes('evaluation') && !tasks.includes('batch') : profile.id !== 'minimax_h3_image') return []
    return [{ ...model, profile }]
  })
}

export function matchesBase(source: WeightSource, model?: LocalModel) {
  return !!model && source.baseModelId === model.id &&
    (model.model_profile_id !== mossProfile || 'checkpoint_id' in source.input) &&
    (!source.profileId || source.profileId === model.model_profile_id)
}

export function evaluationSources(assets: LoraAsset[], checkpoints: EvaluationCheckpoint[], assetId: string, profiles: ModelProfile[] = []) {
  function supported(item: LoraAsset | EvaluationCheckpoint) {
    if (!item.model_profile_id || item.model_profile_id === 'minimax_h3_image') return true
    const tasks = profiles.find(p => p.id === item.model_profile_id)?.capabilities?.tasks
    return tasks?.includes('evaluation') || tasks?.includes('batch')
  }
  const published: WeightSource[] = assets.filter((item) =>
    item.status === 'active' && item.model_profile_id !== mossProfile && supported(item)).map((asset) => ({
    key: `asset:${asset.id}`,
    label: `${asset.name} · ${asset.version} · ${asset.sha256.slice(0, 8)}`,
    baseModelId: asset.base_model_id,
    profileId: asset.model_profile_id,
    triggerWord: asset.trigger_word,
    weight: String(Math.min(1, Math.max(0, asset.recommended_weight ?? 1))),
    input: { lora_asset_id: asset.id },
  }))
  const training: WeightSource[] = checkpoints.filter(supported).map((checkpoint) => ({
    key: `checkpoint:${checkpoint.id}`,
    label: `${checkpoint.job_name} · Step ${checkpoint.step} · ${checkpoint.job_id}`,
    baseModelId: checkpoint.base_model_id,
    profileId: checkpoint.model_profile_id,
    triggerWord: checkpoint.trigger_word,
    weight: '1',
    input: { checkpoint_id: checkpoint.id },
  }))
  // Only a link from the asset page should implicitly select a LoRA.
  const initial = assetId ? published.find((item) => item.key === `asset:${assetId}`) : undefined
  return { published, training, initial }
}

export interface EvaluationRun {
  id: string
  type: 'evaluation' | 'batch'
  group_id: string | null
  lora_asset_id: string | null
  val_cache_id: string | null
  asset_snapshot: {
    id: string
    name: string
    version: string
    base_model_id: string
    trigger_word?: string
    source_type?: 'asset' | 'checkpoint' | 'base'
    source_checkpoint_id?: string | null
    source_job_id?: string | null
  }
  lora_sha256: string | null
  runtime: {
    val_cache_id: string
    trigger_word?: string | null
    model_profile_id?: string
    negative_prompt?: string
    trainer_image: { image_ref: string }
    seed_mode?: SeedMode
    seed?: string | null
    images_per_prompt?: number
    output_sizes?: [number, number][]
  }
  set_name: string
  lora_weight: number
  width: number
  height: number
  inference_steps: number
  cfg_scale: number
  status: 'queued' | 'running' | 'pausing' | 'paused' | 'partial' | 'succeeded' | 'failed' | 'cancelled'
  stage: string
  error_detail: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  prior_runtime_ms?: number | null
  retry_count: number
  attempt_generated?: number | null
  total: number
  generated: number
  decided: number
  passed: number
}

export function evaluationSizes(run: EvaluationRun) {
  return formatSizes(run.runtime?.output_sizes ?? [[run.width, run.height]])
}

export interface EvaluationSample {
  width?: number
  height?: number
  id: string
  generated_image_id?: string
  mode?: ImageMode
  image_sha256s?: string[]
  prompt_index: number
  prompt_text: string
  source_text?: string
  use_trigger?: boolean
  comparison_key?: string
  label: string
  encoding_key: string
  seed_text: string
  status: 'pending' | 'running' | 'succeeded' | 'failed' | 'cancelled'
  error_detail: string | null
  verdict: Verdict | null
  quality_score: number | null
  review_note: string
  revision: string
}

export interface EvaluationDetail {
  run: EvaluationRun
  samples: EvaluationSample[]
  group?: PreferenceGroup | null
}

export function validScoreInput(value: string) {
  return value === '' || (/^\d+$/.test(value) && Number(value) <= 100)
}

export function reviewPatch(sample: EvaluationSample, verdict: Verdict | null, note: string, score: string) {
  if (!validScoreInput(score)) return null
  const qualityScore = score === '' ? null : Number(score)
  const changes = {
    ...(verdict !== sample.verdict && { verdict }),
    ...(note !== sample.review_note && { review_note: note }),
    ...(qualityScore !== (sample.quality_score ?? null) && { quality_score: qualityScore }),
  }
  if (!Object.keys(changes).length) return null
  return sample.revision ? { ...changes, revision: sample.revision } : changes
}

export interface ScoreRange { min: string; max: string }

export function scoreSelection(details: EvaluationDetail[], { min, max }: ScoreRange) {
  const lower = min === '' ? 0 : Number(min)
  const upper = max === '' ? 100 : Number(max)
  let error = ''
  if (!validScoreInput(min) || !validScoreInput(max)) error = t('评分须为 0 到 100 的整数')
  else if (lower > upper) error = t('最低分不能高于最高分')

  const active = min !== '' || max !== ''
  const samples = details.flatMap(detail => detail.samples)
  const visible = new Set<string>()
  if (error) return { error, visible, total: samples.length }
  for (const { id, quality_score: score } of samples) {
    if (!active || (score != null && score >= lower && score <= upper)) visible.add(id)
  }
  return { error, visible, total: samples.length }
}

// A comparison only contains ordinary jobs. A batch opens its own group.
export function selectCreatedRuns(runs: EvaluationRun[]) {
  return (runs[0]?.type === 'batch' ? runs.slice(0, 1) : runs).map((run) => run.id)
}

export function isActiveRun(run: EvaluationRun) {
  return run.status === 'queued' || run.status === 'running' || run.status === 'pausing'
}

export function isUnfinishedRun(run: EvaluationRun) {
  return isActiveRun(run) || run.status === 'paused'
}

export function canRetryRun(run: EvaluationRun) {
  return (run.status === 'failed' || run.status === 'cancelled' || run.status === 'partial') &&
    run.generated < run.total && !!run.val_cache_id && !isDeletedAsset(run)
}

export function isDeletedAsset(run: EvaluationRun) {
  return !run.lora_asset_id && run.asset_snapshot?.source_type !== 'checkpoint' && run.asset_snapshot?.source_type !== 'base'
}

export function evaluationCaches(
  caches: TrainingCache[], modelId: string | undefined, sets: ValPromptSet[], images: TrainerImage[],
  batch = false, verified?: { profileId: string; imageId?: string; encoderDigest?: string },
) {
  const setsById = new Map(sets.map((set) => [set.id, set]))
  return caches.flatMap((cache) => {
    const set = setsById.get(cache.val_prompt_set_id ?? '')
    if (!supportsPromptSet(verified?.profileId ?? cache.model_profile_id, set, cache)) return []
    const legacy = cache.id.startsWith('vc_')
    if (set?.kind === 'image' && (!cache.image_conditioning || legacy ||
      !cache.prompts_snapshot?.every(p => p.mode && p.image_sha256s?.length))) return []
    if (verified && (legacy || cache.model_profile_id !== verified.profileId || cache.text_encoder_precision !== 'bf16')) return []
    if ((batch && legacy) || !set || !modelId || cache.model_id !== modelId || cache.backend_id !== 'diffsynth_studio' ||
      cache.cache_type !== 'val_prompt' || cache.status !== 'ready' || !cache.prompts_snapshot?.length ||
      (!legacy && (!cache.id.startsWith('vc2_') || !cache.encoder_image_digest))) return []
    if (cache.prompts_snapshot.length > maxValidationPrompts) return []
    const compatible = images.filter((image) => image.status === 'active' && image.backend_id === cache.backend_id &&
      (image.cache_schema_version ?? 'v1') === (cache.cache_schema_version ?? 'v1') &&
      (verified ? image.id === verified.imageId && verified.encoderDigest === cache.encoder_image_digest :
        legacy || image.image_digest === cache.encoder_image_digest))
    return [{ cache, set, images: compatible }]
  })
}

export function groupOptions(sourceId: string, count: string, mode: SeedMode = 'random', text = '') {
  const images = Number(count)
  if (!sourceId.startsWith('vc2_') || !Number.isInteger(images) || images < 1 || images > 32) return null
  // When the single-image controls are hidden, ignore even an unfinished fixed seed.
  const seed = evaluationSeed(images === 1 ? mode : 'random', text)
  if (!seed || seed.seed_mode === 'cached') return null
  return { type: 'batch', group_type: 'DPO', images_per_prompt: images, ...seed } as const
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

export function evaluationInput(model: LocalModel | undefined, source: WeightSource | undefined, text: string, batch: boolean) {
  if (!model) return null
  if (!source) return batch ? null : { base_model_id: model.id, weights: [0] }
  const weights = parseWeights(text)
  if (!matchesBase(source, model) || !weights) return null
  return { base_model_id: model.id, ...source.input, weights }
}

// Set edits can reorder or duplicate prompts. Align each occurrence with the
// same source prompt and exact 64-bit seed, falling back to legacy encodings.
export function alignSamples(details: EvaluationDetail[], visible?: ReadonlySet<string>) {
  const rows = new Map<string, { prompt: EvaluationSample; cells: Map<string, EvaluationSample> }>()
  // A migrated copy can produce the exact encoding of an old literal sample.
  // Only bridge the two when the rendered input identifies one source unambiguously.
  const sources = new Map<string, string | null>()
  for (const { samples } of details) {
    for (const { encoding_key, comparison_key } of samples) {
      if (!comparison_key) continue
      const prior = sources.get(encoding_key)
      sources.set(encoding_key, prior === undefined || prior === comparison_key ? comparison_key : null)
    }
  }
  for (const { run, samples } of details) {
    const seen = new Map<string, number>()
    for (const sample of [...samples].sort((a, b) => a.prompt_index - b.prompt_index)) {
      const source = sample.comparison_key ?? sources.get(sample.encoding_key) ?? sample.encoding_key
      const pair = source + ':' + sample.seed_text
      const occurrence = seen.get(pair) ?? 0
      seen.set(pair, occurrence + 1)
      const key = pair + ':' + occurrence
      const row = rows.get(key) ?? { prompt: sample, cells: new Map<string, EvaluationSample>() }
      if (row.prompt.source_text == null && sample.source_text != null) row.prompt = sample
      row.cells.set(run.id, sample)
      rows.set(key, row)
    }
  }
  // Filter after alignment so hiding a duplicate never changes which images are compared.
  if (visible) {
    for (const [key, { cells }] of rows) {
      if (![...cells.values()].some(sample => visible.has(sample.id))) rows.delete(key)
    }
  }
  return rows
}

export function sourceName(snapshot: EvaluationRun['asset_snapshot']) {
  if (snapshot.source_type === 'base') return `${snapshot.name} · ${t('仅基模')}`
  const label = `${snapshot.name} ${snapshot.version}`
  return snapshot.source_type === 'checkpoint' && snapshot.source_job_id
    ? `${label} · ${snapshot.source_job_id}` : label
}

export function runTitle(run: EvaluationRun) {
  if (run.asset_snapshot.source_type === 'base') return sourceName(run.asset_snapshot)
  return `${sourceName(run.asset_snapshot)} · ${run.lora_weight === 0 ? t('基模 (0)') : t('权重 ') + run.lora_weight}`
}
