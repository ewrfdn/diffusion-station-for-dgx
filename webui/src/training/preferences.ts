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
  annotated: boolean
  rewards_annotated: boolean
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
  seed_text?: string
}

export type Kind = 'pairwise' | 'rewards'
export type Role = 'vote' | 'decision'

export const pairOptions = ['pair', 'tie', 'both_bad', 'skip', 'unsure'] as const
export type PairOption = typeof pairOptions[number]
export type Decision = PairOption | 'scored' | 'withdrawn'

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
  scores?: { candidate_id: string; reward: number }[]
  reason_codes?: string[]
  evidence?: string
  based_on_ids?: string[]
  confidence?: number
  display_order?: string[]
  presentation_id?: string
}

export interface CandidateScore {
  candidate_id: string
  fatal: boolean
  detail: number
  adherence: number | null
  total: number
  evidence: string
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

export function currentDecision(records: Annotation[], kind: Kind) {
  const latest = records.filter((r) => r.kind === kind && r.rubric_version === rubric && r.role === 'decision')
    .sort((a, b) => b.revision - a.revision)[0]
  return latest?.validate_json.decision === 'withdrawn' ? undefined : latest
}

export function available(item: Candidate) {
  return item.status === 'succeeded' && item.file_state === 'available'
}

export function canReview(items: Candidate[], prompt: GroupPrompt, progress?: PromptProgress, kind: Kind = 'pairwise') {
  const count = prompt.seeds.length
  return progress?.prompt_item_id === prompt.prompt_item_id && count >= 2 && progress.available_count === count &&
    (kind === 'rewards' || progress.distinct_count === count) &&
    items.length === count && new Set(items.map((i) => i.id)).size === count &&
    items.every((i) => available(i) && i.group_id === items[0].group_id && i.prompt_item_id === prompt.prompt_item_id)
}

export interface ReviewDraft {
  kind: Kind
  role: Role
  decision: PairOption
  chosen: string
  rejected: string
  scores: Record<string, string>
  evidence: string
}

export const emptyReview: ReviewDraft = {
  kind: 'pairwise', role: 'decision', decision: 'pair', chosen: '', rejected: '', scores: {}, evidence: '',
}

export function confirmVote(record: Annotation): Validation {
  const value = record.validate_json
  // A new decision points back to the vote. Presentation credentials belong to the original reviewer.
  return {
    version: 1, decision: value.decision, based_on_ids: [record.id],
    chosen_id: value.chosen_id, rejected_id: value.rejected_id, scores: value.scores,
    reason_codes: value.reason_codes, evidence: value.evidence,
  }
}

export function buildValidation(draft: ReviewDraft, review: PromptReview): Validation | null {
  const ids = review.items.map((item) => item.id)
  if (ids.length < 2 || new Set(ids).size !== ids.length) return null
  const validation: Validation = { version: 1, decision: draft.decision }
  if (review.presentation_id) {
    validation.presentation_id = review.presentation_id
    validation.display_order = ids
  }
  if (draft.evidence.trim()) validation.evidence = draft.evidence.trim()
  if (draft.kind === 'rewards') {
    validation.decision = 'scored'
    validation.scores = []
    for (const id of ids) {
      const value = draft.scores[id]?.trim()
      if (!value || !Number.isFinite(Number(value))) return null
      validation.scores.push({ candidate_id: id, reward: Number(value) })
    }
  } else if (draft.decision === 'pair') {
    if (!ids.includes(draft.chosen) || !ids.includes(draft.rejected) || draft.chosen === draft.rejected) return null
    validation.chosen_id = draft.chosen
    validation.rejected_id = draft.rejected
  }
  return validation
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
  | { kind: Kind; role: Role; validate_json: Validation }
  | { kind: Kind; model_id: number; template_id?: number }

export function reviewRequest(action: ReviewAction, promptItemId: string, revision: number, previous?: RequestIdentity) {
  const common = { prompt_item_id: promptItemId, expected_revision: revision, kind: action.kind, rubric_version: rubric }
  if ('model_id' in action) {
    const template = action.template_id === undefined ? {} : { template_id: action.template_id }
    return { path: '/model-review', body: { ...common, model_id: action.model_id, ...template } }
  }
  const review = { ...common, role: action.role, validate_json: action.validate_json }
  const identity = requestIdentity(review, previous)
  return { path: '/annotations', body: { ...review, request_id: identity.id }, identity }
}
