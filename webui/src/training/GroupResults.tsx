import { memo, useCallback, useEffect, useId, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Eye, EyeOff, Layers, LoaderCircle, Trash2 } from 'lucide-react'
import { ApiError, describeError, request } from '../api'
import { Dialog, Notice } from '../components'
import { t } from '../i18n'
import { isUnfinishedRun, runTitle, type EvaluationRun } from './evaluations'
import {
  emptyReview, groupPath, promptPages, type GroupPrompt, type Kind, type PreferenceGroup,
  type PromptProgress, type PromptReview, type ReviewDraft,
} from './preferences'
import PromptReviewer from './PromptReviewer'
import { GenerationHistory } from './GenerationFields'
import './preferences.css'

interface Props {
  run: EvaluationRun
  group: PreferenceGroup
  onSaved: () => void
  onDeleted: () => void
}

export async function deleteGroup(id: string) {
  const result = await request<{ deleted: boolean }>(groupPath(id), { method: 'DELETE' })
  if (!result.deleted) throw new ApiError(409, t('删除素材组失败'))
}

export function DeleteGroupDialog({ run, group, onClose, onDeleted }: Omit<Props, 'onSaved'> & { onClose: () => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function remove() {
    if (isUnfinishedRun(run) || busy) return
    setBusy(true)
    try {
      await deleteGroup(group.id)
      onDeleted()
    } catch (failure) {
      setError(describeError(failure, t('删除素材组失败')))
      setBusy(false)
    }
  }
  return (
    <Dialog title={t('删除整组素材？')} titleIcon={Trash2} busy={busy} onClose={onClose}>
      <div className="dialog-body delete-task-body">
        <strong>{runTitle(run)} · {run.set_name}</strong>
        <p>{t('素材组 {0}', group.id)}<br />{t('关联任务 {0}', run.id)}</p>
        <p>{t('共 {0} 条提示词、{1} 张候选图、{2} 条标注记录。', group.params.prompts.length, group.item_count, group.annotation_count)}</p>
        <p>{t('将删除该任务、所有候选和标注历史。其他任务、LoRA 和提示词集合不受影响。此操作无法撤销。')}</p>
        {error && <Notice>{error}</Notice>}
      </div>
      <footer className="dialog-actions">
        <button type="button" className="button secondary" onClick={onClose} disabled={busy}>{t('取消')}</button>
        <button type="button" className="button danger-button" onClick={remove} disabled={busy || isUnfinishedRun(run)}>
          {busy && <LoaderCircle className="spin" size={15} />}{t('确认删除')}
        </button>
      </footer>
    </Dialog>
  )
}

// A blind draft must keep the original shuffled order, presentation ID and revision together.
interface PendingReview {
  review: PromptReview
  draft: ReviewDraft
}

interface SavingProps {
  savingPrompts: string[]
  onSavingChange: (id: string, saving: boolean) => void
}

interface ReviewProps {
  groupId: string
  runStatus: EvaluationRun['status']
  prompt: GroupPrompt
  progress?: PromptProgress
  pending?: PendingReview
  updateDraft: (id: string, pending?: PendingReview) => void
  onSaved: () => void
  onSavingChange: SavingProps['onSavingChange']
  busy: boolean
}

const PromptPanel = memo(function PromptPanel({
  groupId, runStatus, prompt, progress, pending, updateDraft, onSaved, busy, onSavingChange,
}: ReviewProps) {
  const headingId = useId()
  const [history, setHistory] = useState(false)
  const [kind, setKind] = useState<Kind>(pending?.draft.kind ?? 'pairwise')
  const [loaded, setLoaded] = useState<PromptReview>()
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const [conflict, setConflict] = useState(false)
  const [revision, setRevision] = useState(0)
  const count = prompt.seeds.length
  const ready = progress?.available_count === count
  const blind = !history
  const resumeDraft = blind && ready && !!pending
  const review = resumeDraft ? pending.review : loaded
  const promptId = prompt.prompt_item_id
  const received = progress?.available_count
  const heading = [
    '#' + prompt.index, (received ?? 0) + '/' + count,
    progress?.annotated && t('偏好 ✓'), progress?.rewards_annotated && t('评分 ✓'), prompt.label,
  ].filter(Boolean).join(' · ')
  // Group polling must not shuffle the active blind presentation or reset its draft.
  const historyRevision = history ? progress?.revision : undefined
  const pendingStatus = ready ? undefined : runStatus

  function reload(showHistory: boolean, notice = '', failed = false) {
    if (pending) updateDraft(promptId)
    setLoaded(undefined)
    setError('')
    setMessage(notice)
    setConflict(failed)
    setHistory(showHistory)
    setRevision((n) => n + 1)
  }

  useEffect(() => {
    if (resumeDraft) return
    const controller = new AbortController()
    const params = new URLSearchParams({ prompt_item_id: promptId, blind: String(blind) })
    const { signal } = controller
    request<PromptReview>(groupPath(groupId) + '/candidates?' + params, { signal }).then((result) => {
      if (signal.aborted) return
      if (blind && !result.presentation_id) throw new ApiError(409, t('盲评凭证缺失，请重新加载。'))
      setLoaded(result)
      setError('')
    }).catch((failure) => {
      if (!signal.aborted) setError(describeError(failure, t('加载候选图失败')))
    })
    return () => controller.abort()
  }, [groupId, promptId, blind, received, pendingStatus, historyRevision, revision, resumeDraft])

  return (
    <section className="pref-panel" aria-labelledby={headingId}>
      <header className="pref-panel-head">
        <div>
          <h3 id={headingId}>{heading}</h3>
          <p>{prompt.text}</p>
        </div>
        <button type="button" className="button secondary" disabled={busy}
          aria-pressed={history} onClick={() => reload(!history)}>
          {history ? <><EyeOff size={15} />{t('返回盲评')}</> : <><Eye size={15} />{t('历史与模型建议')}</>}
        </button>
      </header>
      {!ready && <p className="pref-warning">{t('此条已有 {0} / {1} 张可用。全部原图就绪后即可评审。', received ?? 0, count)}</p>}
      {ready && progress.distinct_count < count && <p className="pref-warning">{t('此条含重复图片，仅可逐图评分。')}</p>}
      {message && (conflict ? <Notice>{message}</Notice> : <p role="status" className="pref-confirmed">{message}</p>)}
      {error ? <Notice>{error} <button className="button-reset text-link" type="button" onClick={() => reload(history)}>{t('重试')}</button></Notice>
        : !review || (blind && !review.presentation_id) ? <div className="inline-loading"><LoaderCircle size={16} className="spin" />{t('加载中…')}</div>
          : <PromptReviewer key={review.presentation_id ?? 'history'} groupId={groupId} prompt={prompt}
            progress={progress} review={review} history={history} busy={busy} setBusy={(saving) => onSavingChange(promptId, saving)}
            kind={kind} draft={resumeDraft ? pending.draft : undefined}
            onDraftChange={(draft) => updateDraft(promptId, { review, draft })}
            setKind={(method) => {
              setKind(method)
              if (blind && ready) updateDraft(promptId, { review, draft: { ...(pending?.draft ?? emptyReview), kind: method } })
            }}
            onSaved={(feedback, failed) => {
              reload(true, feedback, failed)
              onSaved()
            }} />}
    </section>
  )
})

export default function GroupResults({
  run, group, onSaved, onDeleted, savingPrompts = [], onSavingChange,
}: Props & SavingProps) {
  const [page, setPage] = useState(0)
  const [drafts, setDrafts] = useState(() => new Map<string, PendingReview>())
  const topPager = useRef<HTMLElement>(null)
  const [deleting, setDeleting] = useState(false)
  const prompts = group.params.prompts
  const pages = promptPages(prompts)
  const currentPage = Math.min(page, Math.max(0, pages.length - 1))
  const byPrompt = new Map(group.progress.map((item) => [item.prompt_item_id, item]))
  const busy = savingPrompts.length > 0
  const available = group.progress.reduce((sum, item) => sum + item.available_count, 0)
  const annotated = group.progress.filter((item) => item.annotated).length
  const rated = group.progress.filter((item) => item.rewards_annotated).length
  const active = isUnfinishedRun(run)

  const updateDraft = useCallback((id: string, pending?: PendingReview) => {
    setDrafts((previous) => {
      const next = new Map(previous)
      if (pending) next.set(id, pending)
      else next.delete(id)
      return next
    })
  }, [])

  function goToPage(next: number) {
    setPage(next)
    if (!topPager.current?.contains(document.activeElement)) {
      topPager.current?.focus({ preventScroll: true })
      topPager.current?.scrollIntoView({ block: 'start' })
    }
  }

  function pager(top: boolean) {
    if (pages.length <= 1) return null
    return (
      <nav className="pref-nav" aria-label={t('提示词分页')} ref={top ? topPager : undefined} tabIndex={-1}>
        <button className="icon-button" type="button" aria-label={t('上一页')}
          disabled={busy || currentPage === 0} onClick={() => goToPage(currentPage - 1)}><ChevronLeft size={18} /></button>
        <select aria-label={t('选择页码')} value={currentPage} disabled={busy} onChange={(e) => goToPage(Number(e.target.value))}>
          {pages.map((items, i) => (
            <option key={i} value={i}>
              {t('第 {0} / {1} 页', i + 1, pages.length)} · #{items[0].index}{items.length > 1 && '–#' + items[items.length - 1].index}
            </option>
          ))}
        </select>
        <button className="icon-button" type="button" aria-label={t('下一页')}
          disabled={busy || currentPage === pages.length - 1} onClick={() => goToPage(currentPage + 1)}><ChevronRight size={18} /></button>
      </nav>
    )
  }

  return (
    <section className="panel eval-results pref-group" aria-label={t('DPO 素材组')}>
      <header className="panel-heading">
        <div>
          <h2><Layers size={17} />{runTitle(run)} <span className="training-pill">{group.group_type}</span></h2>
          <p>{run.set_name} · {run.width} × {run.height} · {t('{0} 步', run.inference_steps)} · CFG {run.cfg_scale}</p>
          <p>{t('素材组 {0}', group.id)} · {t('关联任务 {0}', run.id)}</p>
          <GenerationHistory run={run} />
        </div>
        <button type="button" className="button danger-button" onClick={() => setDeleting(true)}
          disabled={active || busy} title={active ? t('请先停止任务或等待生成结束') : undefined}>
          <Trash2 size={15} />{t('删除整组')}
        </button>
      </header>
      <div className="pref-summary">
        <span>{t('{0} 条词 × 每词 {1} 张', prompts.length, run.runtime.images_per_prompt)}</span>
        <span>{t('原图可用 {0} / {1}', available, group.item_count)}</span>
        <strong>{t('偏好裁决 {0} / {1} 条', annotated, prompts.length)}</strong>
        <strong>{t('评分裁决 {0} / {1} 条', rated, prompts.length)}</strong>
      </div>
      {pager(true)}
      {pages[currentPage]?.map((prompt) => {
        const id = prompt.prompt_item_id
        return (
          <PromptPanel key={id} groupId={group.id} runStatus={run.status} prompt={prompt} progress={byPrompt.get(id)}
            pending={drafts.get(id)} updateDraft={updateDraft} onSaved={onSaved}
            busy={savingPrompts.includes(id)} onSavingChange={onSavingChange} />
        )
      })}
      {pager(false)}
      {deleting && <DeleteGroupDialog run={run} group={group} onClose={() => setDeleting(false)} onDeleted={onDeleted} />}
    </section>
  )
}
