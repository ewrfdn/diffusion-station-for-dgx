import { useRef, useState } from 'react'
import { Check, ChevronLeft, ChevronRight, ExternalLink, LoaderCircle, Sparkles, ThumbsDown, ThumbsUp, Undo2 } from 'lucide-react'
import { ApiError, describeError, imageUrl, request } from '../api'
import { Dialog, Notice, Status, formatDate } from '../components'
import { serviceError, t } from '../i18n'
import { ReviewFields } from './ReviewSettings'
import { detailFirst } from '../DpoScoringHint'
import Thumbnail from '../Thumbnail'
import ViewerImage from '../ViewerImage'
import {
  available, buildValidation, canReview, confirmVote, currentDecision, decisionName, emptyReview,
  groupPath, pairOptions, reviewRequest, rubric,
  type Annotation, type Candidate, type CandidateScore, type GroupPrompt, type Kind, type PairOption,
  type PromptProgress, type PromptReview, type RequestIdentity, type ReviewAction, type ReviewDraft, type Role,
} from './preferences'

interface Props {
  groupId: string
  prompt: GroupPrompt
  progress?: PromptProgress
  review: PromptReview
  history: boolean
  kind: Kind
  setKind: (kind: Kind) => void
  draft?: ReviewDraft
  onDraftChange: (draft: ReviewDraft) => void
  busy: boolean
  batchActive?: boolean
  setBusy: (value: boolean) => void
  onSaved: (message: string, failed?: boolean) => void
}

function kindName(kind: Kind) {
  return kind === 'rewards' ? t('逐图评分') : t('偏好选择')
}

function candidateName(index: number) {
  return t('候选 {0}', index + 1)
}

function CandidateViewer({ items, first, onClose }: { items: Candidate[]; first: number; onClose: () => void }) {
  const [index, setIndex] = useState(first)
  const previous = items.findLastIndex((item, i) => i < index && available(item))
  const next = items.findIndex((item, i) => i > index && available(item))
  return (
    <Dialog title={candidateName(index)} className="pref-viewer" onClose={onClose}>
      <ViewerImage key={items[index].id} src={imageUrl(items[index].id, 'preference_candidate', 'original')} alt={candidateName(index)} />
      <div className="dialog-actions">
        <button type="button" className="button secondary" disabled={previous < 0} onClick={() => setIndex(previous)}>
          <ChevronLeft size={15} />{t('上一张')}
        </button>
        {index + 1} / {items.length}
        <button type="button" className="button secondary" disabled={next < 0} onClick={() => setIndex(next)}>
          {t('下一张')}<ChevronRight size={15} />
        </button>
      </div>
    </Dialog>
  )
}

interface GridProps {
  items: Candidate[]
  history: boolean
  draft: ReviewDraft
  editable: boolean
  change: (patch: Partial<ReviewDraft>) => void
}

export function CandidateGrid({ items, history, draft, editable, change }: GridProps) {
  const [preview, setPreview] = useState<number>()
  const pair = draft.kind === 'pairwise' && draft.decision === 'pair'
  return (
    <>
      <div className="eval-grid pref-grid">
        {items.map((item, index) => {
          const chosen = pair && draft.chosen === item.id
          const rejected = pair && draft.rejected === item.id
          const name = candidateName(index)
          return (
            <article className={'eval-tile' + (chosen ? ' chosen' : rejected ? ' rejected' : '')} key={item.id}>
              {available(item) ? (
                <button type="button" className="eval-preview" onClick={() => setPreview(index)} title={t('查看原图')} aria-label={t('查看{0}原图', name)}>
                  <Thumbnail id={item.id} type="preference_candidate" alt={name} />
                </button>
              ) : (
                <div className="eval-placeholder">
                  {item.status === 'succeeded' ? t('原图不可用') : <Status status={item.status} />}
                  {item.error_detail && <p className="precache-error">{serviceError(item.error_detail)}</p>}
                </div>
              )}
              <div className="pref-card-actions">
                <strong>{name}</strong>
                {history && item.seed_text && <code>Seed {item.seed_text}</code>}
                {editable && pair && (
                  <>
                    <button type="button" aria-pressed={chosen} className="button secondary pref-best" aria-label={t('{0} 优选', name)}
                      onClick={() => change({ chosen: chosen ? '' : item.id, rejected: rejected ? '' : draft.rejected })}>
                      <ThumbsUp size={14} />{t('优选')}
                    </button>
                    <button type="button" aria-pressed={rejected} className="button secondary pref-worst" aria-label={t('{0} 劣选', name)}
                      onClick={() => change({ rejected: rejected ? '' : item.id, chosen: chosen ? '' : draft.chosen })}>
                      <ThumbsDown size={14} />{t('劣选')}
                    </button>
                  </>
                )}
                {editable && draft.kind === 'rewards' && (
                  <input type="number" step="any" required value={draft.scores[item.id] ?? ''} placeholder={t('评分')}
                    aria-label={t('{0} 评分', name)}
                    onChange={(e) => change({ scores: { ...draft.scores, [item.id]: e.target.value } })} />
                )}
              </div>
            </article>
          )
        })}
      </div>
      {preview !== undefined && <CandidateViewer items={items} first={preview} onClose={() => setPreview(undefined)} />}
    </>
  )
}

function ModelReview({ count, kind, submit }: { count: number; kind: Kind; submit: (action: ReviewAction) => void }) {
  return (
    <ReviewFields>{(choice) => <>
      <button type="button" className="button secondary" disabled={!choice}
        onClick={() => choice && submit({ kind, ...choice })}>
        <Sparkles size={15} />{t('请求模型建议')}
      </button>
      <p className="field-help">{t('点击后将本条提示词和全部 {0} 张候选图发送给所选模型供应商。建议需人工确认后才生效。', count)}</p>
    </>}</ReviewFields>
  )
}

interface HistoryProps {
  review: PromptReview
  kind: Kind
  ready: boolean
  submit: (action: ReviewAction) => void
}

function DetailScores({ scores, labels }: { scores: CandidateScore[]; labels: Map<string, string> }) {
  // Scores arrive in the judge's randomized order. Render in the order of the visible candidate grid.
  const byCandidate = new Map(scores.map(item => [item.candidate_id, item]))
  return (
    <ul className="pref-breakdown" aria-label={t('候选图分项评分')}>
      {[...labels].map(([id, label]) => {
        const score = byCandidate.get(id)
        if (!score) return null
        return (
          <li key={id}>
            <strong>{label}{score.fatal && <span className="pref-fatal">{t('硬伤')}</span>}</strong>
            <span>{t('细节 {0}/60', score.detail)}</span>
            <span>{score.adherence == null ? t('提示词遵循度未评') : t('提示词遵循度 {0}/40', score.adherence)}</span>
            <strong>{t('总分 {0}/100', score.total)}</strong>
            <p>{score.evidence}</p>
          </li>
        )
      })}
    </ul>
  )
}

export function ReviewHistory({ review, kind, ready, submit }: HistoryProps) {
  const labels = new Map(review.items.map(({ id }, index) => [id, candidateName(index)]))
  const current = currentDecision(review.annotations, kind)
  const rows = review.annotations.filter((r) => r.kind === kind).sort((a, b) => b.revision - a.revision)
  return (
    <section className="pref-history">
      <h3>{t('{0}记录', kindName(kind))}</h3>
      {!rows.length && <span className="field-help">{t('暂无评审记录')}</span>}
      {rows.map((entry) => {
        const v = entry.validate_json
        const label = entry.role === 'decision' ? t('裁决') : entry.actor_type === 'model' ? t('模型建议') : t('投票')
        const callId = entry.actor_type === 'model' ? entry.llm_call_id : null
        const taskId = v.judge_context?.task_id
        const templateName = v.judge_context?.template_version === 'hands-v1'
          ? t('内置 · 手部与接触') : v.judge_context?.template_name
        const breakdown = entry.actor_type === 'model' && v.judge_context?.template_version === detailFirst
          ? v.judge_context.breakdown : undefined
        return (
          <article key={entry.id}>
            <header>
              <strong>{label} · {decisionName[v.decision]}</strong>
              {entry.actor_type === 'model' && templateName && <span className="training-pill">{templateName}</span>}
              {entry.id === current?.id && <span className="pref-confirmed">{t('当前生效')}</span>}
              {callId != null && (taskId ? (
                <a className="text-link" href={`#/calls/${encodeURIComponent(taskId)}`} target="_blank" rel="noopener noreferrer"
                  aria-label={t('查看调用 #{0} 的请求明细（新标签页）', callId)}>
                  {t('调用 #{0}', callId)}<ExternalLink size={13} aria-hidden="true" />
                </a>
              ) : <span>{t('调用 #{0}', callId)}</span>)}
              <span>#{entry.revision} · {entry.actor_ref} · {formatDate(entry.created_at)}</span>
            </header>
            {v.decision === 'pair' && v.chosen_id && v.rejected_id && (
              <p>{t('优选 {0}，劣选 {1}', labels.get(v.chosen_id), labels.get(v.rejected_id))}</p>
            )}
            {v.scores && <p>{v.scores.map((s) => labels.get(s.candidate_id) + ' · ' + s.reward).join(' / ')}</p>}
            {!!breakdown?.length && <DetailScores labels={labels} scores={breakdown} />}
            {!!v.reason_codes?.length && <p>{v.reason_codes.join(' · ')}</p>}
            {v.evidence && <p>{v.evidence}</p>}
            {v.display_order && <span className="field-help">{t('评审时的顺序为 {0}', v.display_order.map((id) => labels.get(id)).join(' → '))}</span>}
            {entry.id === current?.id && (
              <button type="button" className="button secondary" onClick={() => {
                if (window.confirm(t('撤回本条提示词的{0}裁决？历史记录仍将保留。', kindName(kind)))) {
                  submit({ kind, role: 'decision', validate_json: { version: 1, decision: 'withdrawn' } })
                }
              }}><Undo2 size={14} />{t('撤回')}</button>
            )}
            {ready && entry.role === 'vote' && entry.rubric_version === rubric && v.decision !== 'withdrawn' && (
              <button type="button" className="button secondary" onClick={() => {
                if (window.confirm(t('将第 {0} 条建议确认为新的{1}裁决？', entry.revision, kindName(kind)))) {
                  submit({ kind, role: 'decision', validate_json: confirmVote(entry) })
                }
              }}><Check size={14} />{t('确认并采纳')}</button>
            )}
          </article>
        )
      })}
    </section>
  )
}

export default function PromptReviewer({
  groupId, prompt, progress, review, history, busy, batchActive, setBusy, onSaved, kind, setKind, draft: values = emptyReview, onDraftChange,
}: Props) {
  const draft = { ...values, kind }
  const { role } = draft
  const [error, setError] = useState('')
  const previous = useRef<RequestIdentity>(undefined)
  const submitting = useRef(false)
  const ready = canReview(review.items, prompt, progress, kind)
  const editable = ready && !history && !!review.presentation_id
  const validation = editable ? buildValidation(draft, review) : null

  function change(patch: Partial<ReviewDraft>) {
    setError('')
    onDraftChange({ ...draft, ...patch })
  }

  async function submit(action: ReviewAction) {
    const model = 'model_id' in action
    if (busy || (model && batchActive) || submitting.current) return
    submitting.current = true
    setBusy(true)
    setError('')
    try {
      const { path, body, identity } = reviewRequest(action, prompt.prompt_item_id, review.revision, previous.current)
      previous.current = identity
      await request<Annotation>(groupPath(groupId) + path, { method: 'POST', body })
      onSaved(model ? t('模型建议已保存，请核对后确认。') : t('评审记录已保存。'))
    } catch (failure) {
      if (model) {
        // Reload the history without replaying a potentially billable request.
        const message = describeError(failure, t('未收到模型评审结果。'))
        onSaved(t('{0} 请先核对评审记录，再次请求可能产生额外费用。', message), true)
      } else if (failure instanceof ApiError && failure.status === 409) {
        onSaved(t('未保存。{0} 已刷新记录，请核对后重试。', failure.message), true)
      } else {
        setError(describeError(failure, t('提交评审失败，请重试。')))
      }
    } finally {
      submitting.current = false
      setBusy(false)
    }
  }

  return (
    <fieldset className="pref-review" disabled={busy}>
      {(review.presentation_id || history) && (
        <div className="pref-toolbar">
          <div className="eval-seed-modes eval-job-modes" role="radiogroup" aria-label={t('评审方式')}>
            {(['pairwise', 'rewards'] as const).map((method) => (
              <label key={method}>
                <input type="radio" name={'kind-' + prompt.prompt_item_id} value={method}
                  checked={kind === method} onChange={() => setKind(method)} />
                <span>{kindName(method)}</span>
              </label>
            ))}
          </div>
          {editable && draft.kind === 'pairwise' && (
            <select aria-label={t('评审结果')} value={draft.decision}
              onChange={(e) => change({ decision: e.target.value as PairOption })}>
              {pairOptions.map((value) => <option key={value} value={value}>{decisionName[value]}</option>)}
            </select>
          )}
          {editable && <span className="field-help">{t('盲评 · 随机顺序')}</span>}
        </div>
      )}
      {editable && <p className="field-help">
        {draft.kind === 'rewards' ? t('每张图都需评分，建议使用 0 到 1。空白表示未评分。')
          : t('选择两张构图相近的图，分别标记优选和劣选。难以比较时可跳过。')}
      </p>}
      <CandidateGrid items={review.items} history={history} draft={draft} editable={editable} change={change} />
      {editable && (
        <>
          <label className="field">
            {t('判断依据（可选）')}
            <textarea rows={2} maxLength={2000} value={draft.evidence} onChange={(e) => change({ evidence: e.target.value })} />
          </label>
          <div className="pref-submit">
            <select aria-label={t('记录类型')} value={role} onChange={(e) => change({ role: e.target.value as Role })}>
              <option value="decision">{t('裁决 · 立即生效')}</option>
              <option value="vote">{t('投票 · 待确认')}</option>
            </select>
            <button className="button primary" type="button" disabled={!validation}
              onClick={() => validation && submit({ kind: draft.kind, role, validate_json: validation })}>
              {role === 'decision' ? t('保存裁决') : t('提交投票')}
            </button>
          </div>
        </>
      )}
      {history && ready && (batchActive
        ? <p className="field-help">{t('批量任务结束后可再次请求单条模型建议，人工裁决仍可提交。')}</p>
        : <ModelReview count={review.items.length} kind={draft.kind} submit={submit} />)}
      {busy && <span className="inline-loading compact"><LoaderCircle size={16} className="spin" />{t('提交中…')}</span>}
      {error && <Notice>{error}</Notice>}
      {history && <ReviewHistory kind={draft.kind} review={review} ready={ready} submit={submit} />}
    </fieldset>
  )
}
