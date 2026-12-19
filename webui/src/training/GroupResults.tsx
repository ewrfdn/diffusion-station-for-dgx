import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, Eye, EyeOff, Layers, LoaderCircle, Trash2 } from 'lucide-react'
import { ApiError, describeError, request } from '../api'
import { Dialog, Notice } from '../components'
import { t } from '../i18n'
import { isUnfinishedRun, runTitle, type EvaluationRun } from './evaluations'
import { groupPath, type GroupPrompt, type Kind, type PreferenceGroup, type PromptProgress, type PromptReview } from './preferences'
import PromptReviewer from './PromptReviewer'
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

interface ReviewProps {
  groupId: string
  runStatus: EvaluationRun['status']
  prompt: GroupPrompt
  progress?: PromptProgress
  onSaved: () => void
  setBusy: (value: boolean) => void
  busy: boolean
}

function PromptPanel({ groupId, runStatus, prompt, progress, onSaved, busy, setBusy }: ReviewProps) {
  const [history, setHistory] = useState(false)
  const [kind, setKind] = useState<Kind>('pairwise')
  const [review, setReview] = useState<PromptReview>()
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const [conflict, setConflict] = useState(false)
  const [revision, setRevision] = useState(0)
  const count = prompt.seeds.length
  const ready = progress?.available_count === count
  const blind = !history
  const promptId = prompt.prompt_item_id
  const received = progress?.available_count
  // Group polling must not shuffle the active blind presentation or reset its draft.
  const historyRevision = history ? progress?.revision : undefined
  const pendingStatus = ready ? undefined : runStatus

  function reload(showHistory: boolean, notice = '', failed = false) {
    setReview(undefined)
    setError('')
    setMessage(notice)
    setConflict(failed)
    setHistory(showHistory)
    setRevision((n) => n + 1)
  }

  useEffect(() => {
    const controller = new AbortController()
    const params = new URLSearchParams({ prompt_item_id: promptId, blind: String(blind) })
    const { signal } = controller
    request<PromptReview>(groupPath(groupId) + '/candidates?' + params, { signal }).then((result) => {
      if (signal.aborted) return
      if (blind && !result.presentation_id) throw new ApiError(409, t('盲评凭证缺失，请重新加载。'))
      setReview(result)
      setError('')
    }).catch((failure) => {
      if (!signal.aborted) setError(describeError(failure, t('加载候选图失败')))
    })
    return () => controller.abort()
  }, [groupId, promptId, blind, received, pendingStatus, historyRevision, revision])

  return (
    <div className="pref-panel">
      <div className="pref-panel-head">
        <p>{prompt.text}</p>
        <button type="button" className="button secondary" disabled={busy}
          aria-pressed={history} onClick={() => reload(!history)}>
          {history ? <><EyeOff size={15} />{t('返回盲评')}</> : <><Eye size={15} />{t('历史与模型建议')}</>}
        </button>
      </div>
      {!ready && <p className="pref-warning">{t('此条已有 {0} / {1} 张可用。全部原图就绪后即可评审。', received ?? 0, count)}</p>}
      {ready && progress.distinct_count < count && <p className="pref-warning">{t('此条含重复图片，仅可逐图评分。')}</p>}
      {message && (conflict ? <Notice>{message}</Notice> : <p role="status" className="pref-confirmed">{message}</p>)}
      {error ? <Notice>{error} <button className="button-reset text-link" type="button" onClick={() => reload(history)}>{t('重试')}</button></Notice>
        : !review || (blind && !review.presentation_id) ? <div className="inline-loading"><LoaderCircle size={16} className="spin" />{t('加载中…')}</div>
          : <PromptReviewer key={review.presentation_id ?? 'history'} groupId={groupId} prompt={prompt}
            progress={progress} review={review} history={history} busy={busy} setBusy={setBusy} kind={kind} setKind={setKind}
            onSaved={(feedback, failed) => {
              reload(true, feedback, failed)
              onSaved()
            }} />}
    </div>
  )
}

export default function GroupResults({
  run, group, onSaved, onDeleted, busy, setBusy,
}: Props & Pick<ReviewProps, 'busy' | 'setBusy'>) {
  const [index, setIndex] = useState(0)
  const [deleting, setDeleting] = useState(false)
  const prompts = group.params.prompts
  const byPrompt = new Map(group.progress.map((item) => [item.prompt_item_id, item]))
  const prompt = prompts[index]
  const available = group.progress.reduce((sum, item) => sum + item.available_count, 0)
  const annotated = group.progress.filter((item) => item.annotated).length
  const rated = group.progress.filter((item) => item.rewards_annotated).length
  const active = isUnfinishedRun(run)

  return (
    <section className="panel eval-results pref-group" aria-label={t('DPO 素材组')}>
      <header className="panel-heading">
        <div>
          <h2><Layers size={17} />{runTitle(run)} <span className="training-pill">{group.group_type}</span></h2>
          <p>{run.set_name} · {run.width} × {run.height} · {t('{0} 步', run.inference_steps)} · CFG {run.cfg_scale}</p>
          <p>{t('素材组 {0}', group.id)} · {t('关联任务 {0}', run.id)}</p>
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
      <nav className="pref-nav" aria-label={t('按提示词评审')}>
        <button className="icon-button" type="button" aria-label={t('上一条提示词')}
          disabled={busy || !index} onClick={() => setIndex(index - 1)}><ChevronLeft size={18} /></button>
        <select aria-label={t('选择提示词')} value={index} disabled={busy} onChange={(e) => setIndex(Number(e.target.value))}>
          {prompts.map((item, i) => {
            const stats = byPrompt.get(item.prompt_item_id)
            return (
              <option key={item.prompt_item_id} value={i}>
                #{item.index} · {stats?.available_count ?? 0}/{item.seeds.length} · {stats?.annotated && t('偏好 ✓ · ')}
                {stats?.rewards_annotated && t('评分 ✓ · ')}{item.label || item.text}
              </option>
            )
          })}
        </select>
        <button className="icon-button" type="button" aria-label={t('下一条提示词')}
          disabled={busy || index + 1 >= prompts.length} onClick={() => setIndex(index + 1)}><ChevronRight size={18} /></button>
      </nav>
      {prompt && <PromptPanel key={prompt.prompt_item_id} groupId={group.id} runStatus={run.status} prompt={prompt}
        progress={byPrompt.get(prompt.prompt_item_id)} onSaved={onSaved} busy={busy} setBusy={setBusy} />}
      {deleting && <DeleteGroupDialog run={run} group={group} onClose={() => setDeleting(false)} onDeleted={onDeleted} />}
    </section>
  )
}
