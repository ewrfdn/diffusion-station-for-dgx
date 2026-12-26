import { t } from '../i18n'
import type { EvaluationSample } from './evaluations'

export const groupPath = (groupId: string) => '/training/preference/groups/' + encodeURIComponent(groupId)
export const rubric = 'v1'

export interface GroupPrompt {
  prompt_item_id: string
  index: number
  label: string
  text: string
  encoding_key: string
  cache_seed: string
  seeds: string[]
}

const promptsPerPage = 5

export function promptPages(prompts: GroupPrompt[]) {
  const pages: GroupPrompt[][] = []
  for (let start = 0; start < prompts.length; start += promptsPerPage) {
    pages.push(prompts.slice(start, start + promptsPerPage))
  }
  return pages
}

export interface PromptProgress {
  prompt_item_id: string
  images_per_prompt: number
  available_count: number
  distinct_count: number
  revision: number
  score_count: number
  repair_count?: number
}

export interface PreferenceGroup {
  id: string
  run_id: string
  group_type: 'DPO'
  item_count: number
  val_prompt_set_id: string
  params: { prompts: GroupPrompt[] }
  progress: PromptProgress[]
  annotation_count: number
  pair_count: number
  active_review_task_id?: string | null
}

export interface Candidate {
  id: string
  group_id: string
  prompt_item_id: string
  status: EvaluationSample['status']
  error_detail: string | null
  file_state: string
  ordinal?: number
  seed_text?: string | null
  source_candidate_id?: string | null
  width?: number
  height?: number
  score?: number | null
  score_source?: 'model' | 'human' | null
  score_evidence?: string | null
  score_components?: Record<string, number | null>
}

export type Kind = 'pairwise' | 'rewards'
export type Role = 'vote' | 'decision'

export type Decision = 'pair' | 'tie' | 'both_bad' | 'skip' | 'unsure' | 'scored' | 'withdrawn'

export const decisionName = {
  get pair() { return t('选出优劣') },
  get tie() { return t('相当') },
  get both_bad() { return t('均不合格') },
  get skip() { return t('跳过') },
  get unsure() { return t('无法判断') },
  get scored() { return t('逐图评分') },
  get withdrawn() { return t('已撤回') },
}

export interface Validation {
  version: 1
  decision: Decision
  chosen_id?: string
  rejected_id?: string
  scores?: { candidate_id: string; reward: number; score?: number }[]
  reason_codes?: string[]
  evidence?: string
  based_on_ids?: string[]
  confidence?: number
  display_order?: string[]
  presentation_id?: string
}

export interface CandidateScore {
  candidate_id: string
  score?: number
  components?: Record<string, number | null>
  // Older annotations stored these component values alongside the total.
  total?: number
  detail?: number
  adherence?: number | null
  evidence?: string
}

export interface Annotation {
  id: string
  prompt_item_id: string
  request_id?: string | null
  llm_call_id?: number | null
  revision: number
  kind: Kind
  role: Role
  actor_type: 'human' | 'model' | 'rule'
  actor_ref: string
  rubric_version: string
  validate_json: Validation & { judge_context?: {
    task_id?: string
    llm_call_id?: number
    template_id?: number | null
    template_name?: string
    template_version?: string
    breakdown?: CandidateScore[]
  } }
  created_at: string
}

export interface PromptReview {
  items: Candidate[]
  revision: number
  annotations: Annotation[]
  presentation_id: string | null
}

interface RecordedScore {
  score: number
  components?: Record<string, number | null>
  evidence?: string
}

// Model requests shuffle candidates. Join the normalized scores and per-image evidence by ID.
export function annotationScores(value: Annotation['validate_json']) {
  const scores = new Map<string, RecordedScore>()
  for (const item of value.scores ?? []) {
    const score = item.score ?? Number((item.reward * 100).toFixed(12))
    if (score >= 0 && score <= 100) scores.set(item.candidate_id, { score })
  }
  for (const item of value.judge_context?.breakdown ?? []) {
    const score = item.score ?? item.total ?? scores.get(item.candidate_id)?.score
    if (score == null || !Number.isFinite(score) || score < 0 || score > 100) continue
    const components = item.detail == null ? item.components
      : { [t('细节')]: item.detail, [t('提示词遵循')]: item.adherence ?? null }
    scores.set(item.candidate_id, { score, components, evidence: item.evidence })
  }
  return scores
}

export function modelScores(annotations: Annotation[]) {
  const scores = new Map<string, RecordedScore>()
  const votes = annotations.filter(row => row.actor_type === 'model' && row.rubric_version === rubric)
    .sort((a, b) => b.revision - a.revision)
  for (const { validate_json: value } of votes) {
    for (const [id, result] of annotationScores(value)) {
      if (!scores.has(id)) scores.set(id, { ...result, evidence: result.evidence ?? value.evidence })
    }
  }
  return scores
}

export function available(item: Candidate) {
  return item.status === 'succeeded' && item.file_state === 'available'
}

export function canReview(items: Candidate[], prompt: GroupPrompt, progress?: PromptProgress) {
  const count = prompt.seeds.length
  const originals = items.filter(item => !item.source_candidate_id)
  return progress?.prompt_item_id === prompt.prompt_item_id && count >= 1 &&
    progress.images_per_prompt === count && progress.available_count === count &&
    originals.length === count && new Set(items.map(i => i.id)).size === items.length &&
    originals.every(available) && items.every(i => i.group_id === originals[0].group_id && i.prompt_item_id === prompt.prompt_item_id)
}

export interface ReviewDraft {
  scores: Record<string, string>
  evidence: string
}

export const emptyReview: ReviewDraft = { scores: {}, evidence: '' }
export interface ScoreEdit { candidate_id: string; score: number }

// A partial edit must never turn blank inputs into zeroes, or freeze unedited model scores.
export function scoreChanges(draft: ReviewDraft, items: Candidate[], blind = false): ScoreEdit[] | null {
  const changes: ScoreEdit[] = []
  const candidates = new Map(items.map(item => [item.id, item]))
  if (candidates.size !== items.length) return null
  for (const [id, raw] of Object.entries(draft.scores)) {
    const item = candidates.get(id)
    if (!item || !available(item)) return null
    if (!raw.trim()) {
      if (!blind && item.score != null) return null
      continue
    }
    const score = Number(raw)
    if (!Number.isFinite(score) || score < 0 || score > 100) return null
    if (blind || score !== item.score) changes.push({ candidate_id: id, score })
  }
  return changes
}

// crypto.randomUUID is unavailable on plain HTTP deployments in a local network.
function newRequestId() {
  if (crypto.randomUUID) return crypto.randomUUID()
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  bytes[6] = (bytes[6] & 15) | 64
  bytes[8] = (bytes[8] & 63) | 128
  const hex = Array.from(bytes, (n) => n.toString(16).padStart(2, '0')).join('')
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-')
}

export interface RequestIdentity {
  key: string
  id: string
}

// If a human review reached the server but the response was lost, reuse its id.
export function requestIdentity(body: object, previous?: RequestIdentity) {
  const key = JSON.stringify(body)
  return previous?.key === key ? previous : { key, id: newRequestId() }
}

export type ReviewAction =
  | { scores: ScoreEdit[]; evidence?: string }
  | { model_id: number; template_id?: number }

export function reviewRequest(action: ReviewAction, promptItemId: string, revision: number, previous?: RequestIdentity) {
  const common = { prompt_item_id: promptItemId, expected_revision: revision }
  if ('model_id' in action) {
    const template = action.template_id === undefined ? {} : { template_id: action.template_id }
    const body = { ...common, kind: 'rewards', rubric_version: rubric, model_id: action.model_id, ...template }
    return { path: '/model-review', body }
  }
  const evidence = action.evidence?.trim()
  const review = { ...common, scores: action.scores, ...(evidence && { evidence }) }
  const identity = requestIdentity(review, previous)
  return { path: '/scores', body: { ...review, request_id: identity.id }, identity }
}
