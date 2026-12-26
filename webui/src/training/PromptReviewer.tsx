import { useRef, useState } from 'react'
import { Check, ChevronLeft, ChevronRight, ExternalLink, History, ImagePlus, LoaderCircle, Sparkles, Undo2 } from 'lucide-react'
import { ApiError, describeError, imageUrl, request } from '../api'
import { Dialog, Notice, Status, formatDate } from '../components'
import { serviceError, t } from '../i18n'
import { ReviewFields } from './ReviewSettings'
import RepairDialog from './RepairDialog'
import Thumbnail from '../Thumbnail'
import ViewerImage from '../ViewerImage'
import {
  annotationScores, available, canReview, decisionName, emptyReview, groupPath, modelScores, reviewRequest, scoreChanges,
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
  groupBusy?: boolean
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
  annotations?: Annotation[]
  blind: boolean
  editable: boolean
  draft: ReviewDraft
  change: (item: Candidate, value: string) => void
}

export function CandidateGrid({ items, annotations = [], blind, editable, draft, change }: GridProps) {
  const [preview, setPreview] = useState<number>()
  const aiScores = blind ? undefined : modelScores(annotations)
  const originals = items.filter(item => !item.source_candidate_id)
  const repairs = blind ? [] : items.filter(item => item.source_candidate_id)
  const visible = [...originals, ...repairs]

  function grid(candidates: Candidate[], offset = 0) {
    return (
      <div className={'eval-grid pref-grid' + (offset ? ' pref-repair-grid' : '')}>
        {candidates.map((item, position) => {
          const index = position + offset
          const name = candidateName(index)
          const sourceIndex = item.source_candidate_id ? originals.findIndex(origin => origin.id === item.source_candidate_id) : -1
          const score = blind ? null : item.score
          const ai = item.score_source === 'human' ? aiScores?.get(item.id) : undefined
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
                {item.source_candidate_id && <span className="training-pill">{t('修复图')}</span>}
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
                  {ai && <div className="pref-model-score">
                    <strong>{t('AI 评分 {0}/100', ai.score)}</strong>
                    <Components values={ai.components} />
                    {ai.evidence && <p>{ai.evidence}</p>}
                  </div>}
                  {sourceIndex >= 0 && <button type="button" className="button-reset text-link"
                    onClick={() => setPreview(sourceIndex)} disabled={!available(originals[sourceIndex])}>
                    {t('来自候选 {0}', sourceIndex + 1)}
                  </button>}
                  {item.seed_text && <code>Seed {item.seed_text}</code>}
                </>}
              </div>
            </article>
          )
        })}
      </div>
    )
  }

  return (
    <>
      {grid(originals)}
      {repairs.length > 0 && (
        <section className="pref-repairs">
          <h4>{t('修复图 {0} 张', repairs.length)}</h4>
          <p className="field-help">{t('修复图仅使用人工评分，导出时与原始候选图一起比较。')}</p>
          {grid(repairs, originals.length)}
        </section>
      )}
      {preview !== undefined && <CandidateViewer items={visible} first={preview} onClose={() => setPreview(undefined)} />}
    </>
  )
}

function HistoryScores({ entry, labels }: { entry: Annotation; labels: Map<string, string> }) {
  const scores = annotationScores(entry.validate_json)
  if (!scores.size) return null
  return (
    <ul className="pref-breakdown" aria-label={t('候选图分项评分')}>
      {[...labels].map(([id, label]) => {
        const item = scores.get(id)
        if (!item) return null
        return (
          <li key={id}>
            <strong>{label}</strong>
            <strong>{t('总分 {0}/100', item.score)}</strong>
            <Components values={item.components} />
            {item.evidence && <p>{item.evidence}</p>}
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
  groupId, prompt, progress, review, blind, busy, batchActive, groupBusy, setBusy, onSaved, draft, onDraftChange, onDiscard,
}: Props) {
  const [error, setError] = useState('')
  const [history, setHistory] = useState(false)
  const [modelOpen, setModelOpen] = useState(false)
  const [repairOpen, setRepairOpen] = useState(false)
  const previous = useRef<RequestIdentity>(undefined)
  const submitting = useRef(false)
  const ready = canReview(review.items, prompt, progress)
  const repairBlocked = !ready || !!batchActive || (!!groupBusy && !busy)
  const values = draft ?? emptyReview
  const changes = scoreChanges(values, review.items, blind)
  const overLimit = (changes?.length ?? 0) > 32

  function edit(item: Candidate, value: string) {
    setError('')
    const scores = { ...values.scores }
    if (value === (blind || item.score == null ? '' : String(item.score))) delete scores[item.id]
    else scores[item.id] = value
    onDraftChange(Object.keys(scores).length || values.evidence ? { ...values, scores } : undefined)
  }

  async function submit(action: ReviewAction) {
    const model = 'model_id' in action
    if (busy || !ready || overLimit || (model && (batchActive || draft || blind)) || submitting.current) return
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
      <CandidateGrid items={review.items} annotations={review.annotations} editable={ready} blind={blind} draft={values} change={edit} />
      {!blind && ready && review.items.length === 1 && (
        <p className="field-help">{t('只生成 1 张时，需添加修复图并给原图和修复图打不同的分数，才能导出偏好对。')}</p>
      )}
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
        {!blind && <button className="button secondary" type="button" aria-haspopup="dialog"
          title={draft ? t('请先保存或放弃当前评分修改。') : repairBlocked ? t('请在原图全部就绪且评分结束后添加修复图。') : undefined}
          disabled={repairBlocked || !!draft} onClick={() => setRepairOpen(true)}>
          <ImagePlus size={14} />{t('添加修复图')}
        </button>}
        {!blind && ready && !batchActive && <button className="button secondary" type="button"
          aria-expanded={modelOpen} disabled={!!draft} onClick={() => setModelOpen(!modelOpen)}>
          <Sparkles size={14} />{t('模型评分')}
        </button>}
        {batchActive && !blind && <span className="field-help">{t('批量评分期间可手动修改分数。')}</span>}
        {draft && <button className="button secondary" type="button" onClick={onDiscard}>
          <Undo2 size={14} />{t('放弃修改')}
        </button>}
        <button className="button primary" type="button" disabled={!ready || !changes?.length || overLimit}
          onClick={() => changes?.length && submit({ scores: changes, evidence: values.evidence })}>
          <Check size={14} />{t('保存评分')}
        </button>
      </div>
      {repairOpen && !blind && <RepairDialog groupId={groupId} promptId={prompt.prompt_item_id} review={review}
        blocked={repairBlocked} setBusy={setBusy} onClose={() => setRepairOpen(false)}
        onSaved={() => onSaved(t('修复图和评分已保存。'))} />}
      {!changes && <p className="pref-warning">{t('请输入 0 到 100 之间的分数，已评分图片不能留空。')}</p>}
      {overLimit && <p className="pref-warning">{t('每次最多保存 32 张图片的分数，请减少本次修改的数量。')}</p>}
      {!blind && modelOpen && ready && !batchActive && !draft && (
        <ReviewFields>{choice => <>
          <button type="button" className="button primary" disabled={!choice} onClick={() => choice && submit(choice)}>
            {t('开始评分')}
          </button>
          <p className="field-help">{t('向所选模型供应商发送本条提示词和 {0} 张原始候选图。修复图不会发送，人工分数优先。', prompt.seeds.length)}</p>
        </>}</ReviewFields>
      )}
      {busy && <span className="inline-loading compact"><LoaderCircle size={16} className="spin" />{t('提交中…')}</span>}
      {error && <Notice>{error}</Notice>}
      {!blind && history && <ReviewHistory review={review} />}
    </fieldset>
  )
}
