import { useRef, useState } from 'react'
import { ChevronDown, ChevronUp, History, LoaderCircle, Sparkles } from 'lucide-react'
import { describeError } from '../api'
import { formatDate, Notice, statusLabels } from '../components'
import { t } from '../i18n'
import { ReviewFields } from './ReviewSettings'
import ReviewTaskStatus, { ReviewTaskPreview } from './ReviewTaskStatus'
import type { GroupPrompt, Kind, PreferenceGroup } from './preferences'
import {
  batchRequest, batchTemplateName, changeTask, createTask, previewTask,
  type BatchPreview, type BatchRequest, type TaskAction, type useReviewTasks,
} from './reviewTasks'

interface Props {
  group: PreferenceGroup
  tasksState: ReturnType<typeof useReviewTasks>
  page: GroupPrompt[]
  drafts: ReadonlySet<string>
  selection: Set<string> | null
  select: (value: Set<string> | null) => void
  onJump: (id: string) => void
  busy: boolean
  setBusy: (saving: boolean) => void
  onSaved: () => void
}

type Command =
  | { action: 'preview'; body: BatchRequest }
  | { action: 'start'; body: BatchRequest; preview: BatchPreview }
  | { action: TaskAction; retryUnknown?: boolean }

export default function ReviewTaskPanel({
  group, tasksState, page, drafts, selection, select, onJump, busy, setBusy, onSaved,
}: Props) {
  const [kind, setKind] = useState<Kind>('pairwise')
  const [concurrency, setConcurrency] = useState('1')
  const [skip, setSkip] = useState(true)
  const [form, setForm] = useState(false)
  const [historyId, setHistoryId] = useState('')
  const [confirm, setConfirm] = useState<{ body: BatchRequest; preview: BatchPreview }>()
  const [error, setError] = useState('')
  const [working, setWorking] = useState(false)
  const lock = useRef(false)
  const { active, tasks, reserved, error: loadError, update, refresh } = tasksState
  const task = active ?? tasks.find(item => item.id === historyId) ?? tasks[0]
  const disabled = busy || working

  function toggleForm(open: boolean) {
    setForm(open)
    select(null)
    setError('')
  }

  async function run(command: Command) {
    if (lock.current || disabled) return
    lock.current = true
    setBusy(true)
    setWorking(true)
    setError('')
    try {
      if (command.action === 'preview') {
        const preview = await previewTask(group.id, command.body)
        setConfirm({ body: command.body, preview })
        return
      }
      const result = command.action === 'start'
        ? await createTask(group.id, command.body, command.preview)
        : await changeTask(task, command.action, command.retryUnknown)
      update(result)
      setHistoryId(result.id)
      toggleForm(false)
      onSaved()
    } catch (failure) {
      // An interrupted POST may still have created a billable job. Refresh before another attempt.
      setError(describeError(failure, t('批量标注操作失败，请核对任务状态后重试。')))
      refresh()
      onSaved()
    } finally {
      if (command.action === 'start') setConfirm(undefined)
      lock.current = false
      setBusy(false)
      setWorking(false)
    }
  }

  return (
    <div className="pref-tasks">
      <div className="pref-task-row">
        <h3><Sparkles size={16} />{t('批量自动标注')}</h3>
        {tasks.length > 1 && <label className="pref-task-history">
          <History size={15} />
          <select aria-label={t('标注任务历史')} disabled={disabled || !!active} value={task.id}
            onChange={e => setHistoryId(e.target.value)}>
            {tasks.map(item => <option key={item.id} value={item.id}>
              {formatDate(item.created_at)} · {item.model_name} · {batchTemplateName(item)} · {statusLabels[item.status]}
            </option>)}
          </select>
        </label>}
        {working && <LoaderCircle className="spin" size={16} />}
        {!reserved && <button type="button" className="button secondary pref-task-start" disabled={disabled}
          aria-expanded={form} onClick={() => toggleForm(!form)}>
          {form ? <ChevronUp size={15} /> : <ChevronDown size={15} />}{form ? t('收起配置') : t('新建批量标注')}
        </button>}
      </div>
      {loadError && <Notice>{loadError} <button className="button-reset text-link" type="button" onClick={refresh}>{t('重试')}</button></Notice>}
      {error && <Notice>{error}</Notice>}
      {task && <ReviewTaskStatus key={task.id + task.status} task={task} busy={disabled || (!active && reserved)}
        drafts={drafts} change={(action, retryUnknown) => run({ action, retryUnknown })} onJump={onJump} />}
      {form && !reserved && <fieldset className="pref-review pref-task-form" disabled={disabled}>
        <ReviewFields>{choice => {
          const body = batchRequest(choice, kind, Number(concurrency), skip, selection, drafts)
          return <>
            <label className="field pref-task-kind">
              {t('评审方式')}
              <select value={kind} onChange={event => setKind(event.target.value as Kind)}>
                <option value="pairwise">{t('偏好选择')}</option>
                <option value="rewards">{t('逐图评分')}</option>
              </select>
            </label>
            <label className="field pref-task-count">
              {t('并发请求数')}
              <input type="number" min="1" step="1" required value={concurrency} onChange={event => setConcurrency(event.target.value)} />
            </label>
            <button type="button" className="button primary" disabled={!body} onClick={() => body && run({ action: 'preview', body })}>
              {t('预览标注范围')}
            </button>
          </>
        }}</ReviewFields>
        <div className="pref-task-row">
          <label className="pref-task-check">
            <input type="radio" name="batch-scope" checked={!selection} onChange={() => select(null)} />
            {t('全组（{0} 条）', group.params.prompts.length)}
          </label>
          <label className="pref-task-check">
            <input type="radio" name="batch-scope" checked={!!selection} onChange={() => select(new Set())} />
            {t('仅勾选（{0} 条）', selection?.size ?? 0)}
          </label>
          {selection && <>
            <button className="button-reset text-link" type="button"
              onClick={() => select(new Set([...selection, ...page.map(item => item.prompt_item_id)]))}>
              {t('全选本页')}
            </button>
            <button className="button-reset text-link" type="button" onClick={() => select(new Set())}>{t('清空选择')}</button>
          </>}
          <label className="pref-task-check">
            <input type="checkbox" checked={skip} onChange={event => setSkip(event.target.checked)} />
            {t('跳过已标注和结果未知的条目（同模型、同模板）')}
          </label>
        </div>
        <p className="field-help">{t('始终跳过已人工标注的条目和本页签中的未保存草稿。每条提示词的全部候选图会一起评审，仅保存模型建议。')}</p>
      </fieldset>}
      {confirm && <ReviewTaskPreview {...confirm} busy={disabled} onStart={() => run({ action: 'start', ...confirm })} onClose={() => setConfirm(undefined)} />}
    </div>
  )
}
