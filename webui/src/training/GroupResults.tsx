import { memo, useCallback, useEffect, useId, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Eye, EyeOff, Layers, LoaderCircle, Trash2 } from 'lucide-react'
import { ApiError, describeError, request } from '../api'
import { Dialog, Notice, useConfirm } from '../components'
import { t } from '../i18n'
import { evaluationSizes, isUnfinishedRun, runTitle, type EvaluationRun } from './evaluations'
import {
  groupPath, promptPages, type GroupPrompt, type PreferenceGroup,
  type PromptProgress, type PromptReview, type ReviewDraft,
} from './preferences'
import PromptReviewer from './PromptReviewer'
import { ReviewSettings } from './ReviewSettings'
import ReviewTaskPanel from './ReviewTaskPanel'
import { useReviewTasks } from './reviewTasks'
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
    if (isUnfinishedRun(run) || group.active_review_task_id || busy) return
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
        {group.active_review_task_id && <Notice>{t('请先停止批量标注或等待标注结束。')}</Notice>}
        {error && <Notice>{error}</Notice>}
      </div>
      <footer className="dialog-actions">
        <button type="button" className="button secondary" onClick={onClose} disabled={busy}>{t('取消')}</button>
        <button type="button" className="button danger-button" onClick={remove} disabled={busy || isUnfinishedRun(run) || !!group.active_review_task_id}>
          {busy && <LoaderCircle className="spin" size={15} />}{t('确认删除')}
        </button>
      </footer>
    </Dialog>
  )
}

// Always keep a draft tied to its revision and (in blind mode) the original presentation.
interface PendingReview {
  review: PromptReview
  draft: ReviewDraft
  refreshing?: boolean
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
  batchActive: boolean
  groupBusy: boolean
  selected?: boolean
  toggle: (id: string) => void
}

const PromptPanel = memo(function PromptPanel({
  groupId, runStatus, prompt, progress, pending, updateDraft, onSaved, busy, onSavingChange, batchActive, groupBusy, selected, toggle,
}: ReviewProps) {
  const { confirmAction, confirmDialog } = useConfirm()
  const headingId = useId()
  const [blind, setBlind] = useState(!!pending?.review.presentation_id)
  const [loaded, setLoaded] = useState<PromptReview>()
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const [conflict, setConflict] = useState(false)
  const [revision, setRevision] = useState(0)
  const count = prompt.seeds.length
  const ready = progress?.available_count === count
  const resumeDraft = !!pending && !pending.refreshing
  const review = resumeDraft ? pending.review : loaded
  const promptId = prompt.prompt_item_id
  const received = progress?.available_count
  const heading = [
    '#' + prompt.index, (received ?? 0) + '/' + count,
    !blind && t('已评分 {0}/{1}', progress?.score_count ?? 0, count),
    !blind && !!progress?.repair_count && t('修复图 {0} 张', progress.repair_count), prompt.label,
  ].filter(Boolean).join(' · ')
  // Refresh completed scores during batch runs without replacing unsaved manual edits.
  const latestRevision = progress?.revision
  const pendingStatus = ready ? undefined : runStatus

  function reload(showBlind: boolean, notice = '', failed = false) {
    if (pending) updateDraft(promptId)
    setLoaded(undefined)
    setError('')
    setMessage(notice)
    setConflict(failed)
    setBlind(showBlind)
    setRevision((n) => n + 1)
  }

  async function switchView() {
    if (pending && !await confirmAction({
      title: t('切换视图'),
      message: t('切换视图会丢弃本条未保存的评分。继续吗？'),
      confirmLabel: t('放弃修改'),
      danger: true,
    })) return
    reload(!blind)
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
      if (pending?.refreshing) updateDraft(promptId, { review: result, draft: pending.draft })
      setError('')
    }).catch((failure) => {
      if (!signal.aborted) setError(describeError(failure, t('加载候选图失败')))
    })
    return () => controller.abort()
  }, [groupId, promptId, blind, received, pendingStatus, latestRevision, revision, resumeDraft, pending, updateDraft])

  return (
    <section className="pref-panel" aria-labelledby={headingId} id={groupId + '-' + promptId} tabIndex={-1}>
      {confirmDialog}
      <header className="pref-panel-head">
        {selected !== undefined && <label className="pref-task-check">
          <input type="checkbox" checked={selected} onChange={() => toggle(promptId)} disabled={busy}
            aria-label={t('勾选提示词 #{0}', prompt.index)} />
          {t('批量标注')}
        </label>}
        <div>
          <h3 id={headingId}>{heading}</h3>
          <p>{prompt.text}</p>
        </div>
        <button type="button" className="button secondary" disabled={busy}
          aria-pressed={blind} onClick={switchView}>
          {blind ? <><Eye size={15} />{t('查看评分')}</> : <><EyeOff size={15} />{t('盲评')}</>}
        </button>
      </header>
      {!ready && <p className="pref-warning">{t('已有 {0} / {1} 张可用。全部原图就绪后可评分。', received ?? 0, count)}</p>}
      {message && (conflict ? <Notice>{message}</Notice> : <p role="status" className="pref-confirmed">{message}</p>)}
      {error ? <Notice>{error} <button className="button-reset text-link" type="button" onClick={() => setRevision(n => n + 1)}>{t('重试')}</button></Notice>
        : !review || (blind && !review.presentation_id) ? <div className="inline-loading"><LoaderCircle size={16} className="spin" />{t('加载中…')}</div>
          : <PromptReviewer key={review.presentation_id ?? 'scores'} groupId={groupId} prompt={prompt}
            progress={progress} review={review} blind={blind} busy={busy} batchActive={batchActive} groupBusy={groupBusy}
            setBusy={(saving) => onSavingChange(promptId, saving)}
            draft={resumeDraft ? pending.draft : undefined}
            onDraftChange={(draft) => updateDraft(promptId, draft && { review, draft })}
            onDiscard={() => reload(blind)}
            onSaved={(feedback, failed) => {
              if (failed && pending) {
                // A concurrent model or human score changed this prompt. Refresh the baseline only.
                setLoaded(undefined)
                setConflict(true)
                setMessage(feedback)
                updateDraft(promptId, { ...pending, refreshing: true })
              } else reload(false, feedback, failed)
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
  const [selection, select] = useState<Set<string> | null>(null)
  const batchKey = groupPath(group.id) + '/review-tasks'
  const changing = savingPrompts.includes(batchKey)
  const tasksState = useReviewTasks(group.id, group.active_review_task_id, changing, onSaved)
  const reviewing = tasksState.reserved
  const prompts = group.params.prompts
  const pages = promptPages(prompts)
  const currentPage = Math.min(page, Math.max(0, pages.length - 1))
  const byPrompt = new Map(group.progress.map((item) => [item.prompt_item_id, item]))
  const busy = savingPrompts.length > 0
  const available = group.progress.reduce((sum, item) => sum + item.available_count, 0)
  const scored = group.progress.reduce((sum, item) => sum + (item.score_count ?? 0), 0)
  const complete = group.progress.filter(item => item.score_count > 0 && item.score_count === item.images_per_prompt).length
  const repairs = group.progress.reduce((sum, item) => sum + (item.repair_count ?? 0), 0)
  const active = isUnfinishedRun(run)

  const updateDraft = useCallback((id: string, pending?: PendingReview) => {
    setDrafts((previous) => {
      const next = new Map(previous)
      if (pending) next.set(id, pending)
      else next.delete(id)
      return next
    })
  }, [])

  const toggle = useCallback((id: string) => {
    select(previous => {
      const next = new Set(previous)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }, [])

  function jump(id: string) {
    const target = pages.findIndex(items => items.some(item => item.prompt_item_id === id))
    if (target < 0 || busy) return
    setPage(target)
    window.requestAnimationFrame(() => {
      const element = document.getElementById(group.id + '-' + id)
      element?.focus({ preventScroll: true })
      element?.scrollIntoView({ block: 'start' })
    })
  }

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
          <p>{run.set_name} · {evaluationSizes(run)} · {t('{0} 步', run.inference_steps)} · CFG {run.cfg_scale}</p>
          <p>{t('素材组 {0}', group.id)} · {t('关联任务 {0}', run.id)}</p>
          <GenerationHistory run={run} />
        </div>
        <button type="button" className="button danger-button" onClick={() => setDeleting(true)}
          disabled={active || busy || reviewing}
          title={active ? t('请先停止任务或等待生成结束') : reviewing ? t('请先停止批量标注或等待标注结束。') : undefined}>
          <Trash2 size={15} />{t('删除整组')}
        </button>
      </header>
      <div className="pref-summary">
        <span>{t('{0} 条词 × 每词 {1} 张', prompts.length, run.runtime.images_per_prompt)}</span>
        <span>{run.runtime.seed_mode === 'fixed' && run.runtime.seed != null
          ? t('固定种子 {0}', run.runtime.seed) : t('随机种子')}</span>
        <span>{t('原图可用 {0} / {1}', available, group.item_count)}</span>
        <strong>{t('已评分 {0} / {1} 张', scored, group.item_count)}</strong>
        <strong>{t('完整评分 {0} / {1} 条', complete, prompts.length)}</strong>
        {!!repairs && <strong>{t('修复图 {0} 张', repairs)}</strong>}
        <strong>{t('可导出 {0} 对', group.pair_count)}</strong>
      </div>
      <ReviewSettings key={group.id}>
        <ReviewTaskPanel group={group} tasksState={tasksState} page={pages[currentPage] ?? []}
          selection={selection} select={select} drafts={new Set(drafts.keys())} onJump={jump} busy={busy}
          setBusy={saving => onSavingChange(batchKey, saving)} onSaved={onSaved} />
        {pager(true)}
        {pages[currentPage]?.map((prompt) => {
          const id = prompt.prompt_item_id
          return (
            <PromptPanel key={id} groupId={group.id} runStatus={run.status} prompt={prompt} progress={byPrompt.get(id)}
              pending={drafts.get(id)} updateDraft={updateDraft} onSaved={onSaved}
              batchActive={reviewing} selected={reviewing ? undefined : selection?.has(id)} toggle={toggle}
              groupBusy={busy} busy={changing || savingPrompts.includes(id)} onSavingChange={onSavingChange} />
          )
        })}
      </ReviewSettings>
      {pager(false)}
      {deleting && <DeleteGroupDialog run={run} group={group} onClose={() => setDeleting(false)} onDeleted={onDeleted} />}
    </section>
  )
}
