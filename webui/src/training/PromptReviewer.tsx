import { useRef, useState } from 'react'
import { Check, ChevronLeft, ChevronRight, ExternalLink, History, LoaderCircle, Sparkles, Undo2 } from 'lucide-react'
import { ApiError, describeError, imageUrl, request } from '../api'
import { Dialog, Notice, Status, formatDate } from '../components'
import { serviceError, t } from '../i18n'
import { ReviewFields } from './ReviewSettings'
import Thumbnail from '../Thumbnail'
import ViewerImage from '../ViewerImage'
import {
  available, canReview, decisionName, emptyReview, groupPath, reviewRequest, scoreChanges,
  type Annotation, type Candidate, type GroupPrompt, type PromptProgress, type PromptReview,
  type RequestIdentity, type ReviewAction, type ReviewDraft,
} from './preferences'

interface Props {
  groupId: string
  prompt: GroupPrompt
  progress?: PromptProgress
  review: PromptReview
  blind: boolean
  draft?: ReviewDraft
  onDraftChange: (draft?: ReviewDraft) => void
  onDiscard: () => void
  busy: boolean
  batchActive?: boolean
  setBusy: (value: boolean) => void
  onSaved: (message: string, failed?: boolean) => void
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

function Components({ values }: { values?: Record<string, number | null> }) {
  if (!values || !Object.keys(values).length) return null
  return <div className="pref-components">{Object.entries(values).map(([name, value]) => (
    <span key={name}>{name} <b>{value ?? '—'}</b></span>
  ))}</div>
}

interface GridProps {
  items: Candidate[]
  blind: boolean
  editable: boolean
  draft: ReviewDraft
  change: (item: Candidate, value: string) => void
}

export function CandidateGrid({ items, blind, editable, draft, change }: GridProps) {
  const [preview, setPreview] = useState<number>()
  return (
    <>
      <div className="eval-grid pref-grid">
        {items.map((item, index) => {
          const name = candidateName(index)
          const score = blind ? null : item.score
          const source = item.score_source === 'human' ? t('人工评分') : t('模型评分')
          const edited = Object.hasOwn(draft.scores, item.id)
          return (
            <article className="eval-tile" key={item.id}>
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
                {available(item) && <label className="pref-score-field">
                  <input type="number" min="0" max="100" step="any" inputMode="decimal" disabled={!editable}
                    value={draft.scores[item.id] ?? score ?? ''} placeholder={t('评分')}
                    aria-label={t('{0} 评分', name)} onChange={e => change(item, e.target.value)} />
                  <span>/ 100</span>
                </label>}
                {score != null && <span className="pref-score-source">
                  {edited ? t('{0} · 原分 {1}', source, score) : source}
                </span>}
                {!blind && <>
                  <Components values={item.score_components} />
                  {item.score_evidence && <p>{item.score_evidence}</p>}
                  {item.seed_text && <code>Seed {item.seed_text}</code>}
                </>}
              </div>
            </article>
          )
        })}
      </div>
      {preview !== undefined && <CandidateViewer items={items} first={preview} onClose={() => setPreview(undefined)} />}
    </>
  )
}

function HistoryScores({ entry, labels }: { entry: Annotation; labels: Map<string, string> }) {
  const v = entry.validate_json
  // Historical model requests used a shuffled display order. Resolve all scores by candidate ID.
  const details = new Map(v.judge_context?.breakdown?.map(item => [item.candidate_id, item]))
  const saved = new Map(v.scores?.map(item => [item.candidate_id, item.score ?? Number((item.reward * 100).toFixed(12))]))
  if (!details.size && !saved.size) return null
  return (
    <ul className="pref-breakdown" aria-label={t('候选图分项评分')}>
      {[...labels].map(([id, label]) => {
        const item = details.get(id)
        const score = item?.score ?? item?.total ?? saved.get(id)
        if (!item && score == null) return null
        return (
          <li key={id}>
            <strong>{label}</strong>
            {score != null && <strong>{t('总分 {0}/100', score)}</strong>}
            <Components values={item?.components} />
            {item?.evidence && <p>{item.evidence}</p>}
          </li>
        )
      })}
    </ul>
  )
}

export function ReviewHistory({ review }: { review: PromptReview }) {
  const labels = new Map(review.items.map(({ id }, index) => [id, candidateName(index)]))
  const rows = [...review.annotations].sort((a, b) => b.revision - a.revision)
  return (
    <section className="pref-history">
      <h3>{t('标注历史')}</h3>
      {rows.map(entry => {
        const v = entry.validate_json
        const model = entry.actor_type === 'model'
        const label = entry.kind === 'pairwise' ? t('历史偏好选择') : model ? t('模型评分') : t('人工评分')
        const callId = model ? entry.llm_call_id : null
        const taskId = v.judge_context?.task_id
        const templateName = v.judge_context?.template_version === 'hands-v1'
          ? t('内置 · 手部与接触') : v.judge_context?.template_name
        return (
          <article key={entry.id}>
            <header>
              <strong>{label}{v.decision !== 'scored' && ' · ' + decisionName[v.decision]}</strong>
              {model && templateName && <span className="training-pill">{templateName}</span>}
              {callId != null && (taskId ? (
                <a className="text-link" href={'#/calls/' + encodeURIComponent(taskId)} target="_blank" rel="noopener noreferrer"
                  aria-label={t('查看调用 #{0} 的请求明细（新标签页）', callId)}>
                  {t('调用 #{0}', callId)}<ExternalLink size={13} aria-hidden="true" />
                </a>
              ) : <span>{t('调用 #{0}', callId)}</span>)}
              <span>#{entry.revision} · {entry.actor_ref} · {formatDate(entry.created_at)}</span>
            </header>
            {v.decision === 'pair' && v.chosen_id && v.rejected_id && (
              <p>{t('优选 {0}，劣选 {1}', labels.get(v.chosen_id), labels.get(v.rejected_id))}</p>
            )}
            <HistoryScores entry={entry} labels={labels} />
            {!!v.reason_codes?.length && <p>{v.reason_codes.join(' · ')}</p>}
            {v.evidence && <p>{v.evidence}</p>}
            {v.display_order && <span className="field-help">{t('评审时的顺序为 {0}', v.display_order.map(id => labels.get(id)).join(' → '))}</span>}
          </article>
        )
      })}
    </section>
  )
}

export default function PromptReviewer({
  groupId, prompt, progress, review, blind, busy, batchActive, setBusy, onSaved, draft, onDraftChange, onDiscard,
}: Props) {
  const [error, setError] = useState('')
  const [history, setHistory] = useState(false)
  const [modelOpen, setModelOpen] = useState(false)
  const previous = useRef<RequestIdentity>(undefined)
  const submitting = useRef(false)
  const ready = canReview(review.items, prompt, progress)
  const values = draft ?? emptyReview
  const changes = scoreChanges(values, review.items, blind)

  function edit(item: Candidate, value: string) {
    setError('')
    const scores = { ...values.scores }
    if (value === (blind || item.score == null ? '' : String(item.score))) delete scores[item.id]
    else scores[item.id] = value
    onDraftChange(Object.keys(scores).length || values.evidence ? { ...values, scores } : undefined)
  }

  async function submit(action: ReviewAction) {
    const model = 'model_id' in action
    if (busy || !ready || (model && (batchActive || draft || blind)) || submitting.current) return
    submitting.current = true
    setBusy(true)
    setError('')
    try {
      const { path, body, identity } = reviewRequest(action, prompt.prompt_item_id, review.revision, previous.current)
      previous.current = identity
      const saved = await request<Annotation>(groupPath(groupId) + path, { method: 'POST', body })
      onSaved(model && saved.validate_json.decision === 'skip' ? t('模型已跳过本条，请查看标注历史。') : t('评分已保存。'))
    } catch (failure) {
      if (model) {
        const message = describeError(failure, t('未收到模型评审结果。'))
        onSaved(t('{0} 请先核对评审记录，再次请求可能产生额外费用。', message), true)
      } else if (failure instanceof ApiError && failure.status === 409) {
        onSaved(t('评分已变化，请核对最新结果和保留的修改后再保存。'), true)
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
      {blind && <span className="field-help">{t('盲评 · 随机顺序')}</span>}
      <CandidateGrid items={review.items} editable={ready} blind={blind} draft={values} change={edit} />
      {draft && <label className="field">
        {t('修改依据（可选）')}
        <textarea rows={2} maxLength={2000} value={values.evidence}
          onChange={event => onDraftChange({ ...values, evidence: event.target.value })} />
      </label>}
      <div className="pref-submit">
        {!blind && !!review.annotations.length && <button className="button secondary" type="button"
          aria-expanded={history} onClick={() => setHistory(!history)}>
          <History size={14} />{t('标注历史（{0}）', review.annotations.length)}
        </button>}
        {!blind && ready && !batchActive && <button className="button secondary" type="button"
          aria-expanded={modelOpen} disabled={!!draft} onClick={() => setModelOpen(!modelOpen)}>
          <Sparkles size={14} />{t('模型评分')}
        </button>}
        {batchActive && !blind && <span className="field-help">{t('批量评分期间可手动修改分数。')}</span>}
        {draft && <button className="button secondary" type="button" onClick={onDiscard}>
          <Undo2 size={14} />{t('放弃修改')}
        </button>}
        <button className="button primary" type="button" disabled={!ready || !changes?.length}
          onClick={() => changes?.length && submit({ scores: changes, evidence: values.evidence })}>
          <Check size={14} />{t('保存评分')}
        </button>
      </div>
      {!changes && <p className="pref-warning">{t('请输入 0 到 100 之间的分数，已评分图片不能留空。')}</p>}
      {!blind && modelOpen && ready && !batchActive && !draft && (
        <ReviewFields>{choice => <>
          <button type="button" className="button primary" disabled={!choice} onClick={() => choice && submit(choice)}>
            {t('开始评分')}
          </button>
          <p className="field-help">{t('将本条提示词和 {0} 张候选图发送给所选模型供应商。模型评分自动保存，人工分数优先。', review.items.length)}</p>
        </>}</ReviewFields>
      )}
      {busy && <span className="inline-loading compact"><LoaderCircle size={16} className="spin" />{t('提交中…')}</span>}
      {error && <Notice>{error}</Notice>}
      {!blind && history && <ReviewHistory review={review} />}
    </fieldset>
  )
}
