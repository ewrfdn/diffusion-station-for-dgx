import { useState } from 'react'
import { ExternalLink, Pause, Play, RotateCw, Square } from 'lucide-react'
import { Dialog, digits, formatDate, Status } from '../components'
import { t, serviceError } from '../i18n'
import { batchTemplateName, type BatchPreview, type BatchRequest, type ReviewTask, type TaskAction } from './reviewTasks'

function SkipReasons({ reasons }: { reasons: Record<string, number> }) {
  const names: Record<string, string> = {
    draft: t('未保存的草稿'), unavailable: t('候选图未就绪'), duplicate: t('候选图重复'),
    human: t('已人工标注'), model: t('同模型与模板已评'), conflict: t('标注已变更'),
    unknown: t('同模型与模板曾有结果未知的请求'),
  }
  const labels = Object.entries(reasons).filter(([, value]) => value > 0)
    .map(([reason, value]) => (names[reason] ?? reason) + ' ' + value)
  return labels.length ? <p className="field-help">{t('跳过原因')} · {labels.join(' · ')}</p> : null
}

const mode = (kind: BatchRequest['kind']) => kind === 'pairwise' ? t('偏好选择') : t('逐图评分')

interface PreviewProps {
  body: BatchRequest
  preview: BatchPreview
  busy: boolean
  onStart: () => void
  onClose: () => void
}

export function ReviewTaskPreview({ body, preview, busy, onStart, onClose }: PreviewProps) {
  return (
    <Dialog title={t('确认批量自动标注')} busy={busy} onClose={onClose}>
      <div className="dialog-body pref-task-preview">
        <strong>{preview.model_name} · {body.template_id ? preview.template_name : t('内置 · 手部与接触')}</strong>
        <p>{mode(body.kind)} · {t('并发 {0}', body.concurrency)}</p>
        <p>{t('共 {0} 条，可评 {1} 条，跳过 {2} 条。', preview.total, preview.eligible, preview.skipped)}</p>
        <SkipReasons reasons={preview.skip_reasons} />
        {preview.eligible > 0 && <>
          <p>{t('将向所选模型供应商发送 {0} 条提示词和 {1} 张候选图，预计发起 {0} 次请求。', preview.eligible, preview.image_count)}</p>
          <p className="pref-warning">{t('模型调用可能产生费用。模型建议须人工采纳后才会生效。')}</p>
          {!body.skip_annotated && <p className="pref-warning">{t('同模型与模板已评过或结果未知的条目也将重新发送，可能重复计费。')}</p>}
        </>}
      </div>
      <footer className="dialog-actions">
        <button className="button secondary" type="button" disabled={busy} onClick={onClose}>{t('取消')}</button>
        <button className="button primary" type="button" disabled={busy || preview.eligible === 0} onClick={onStart}>
          {t('开始标注')}
        </button>
      </footer>
    </Dialog>
  )
}

interface StatusProps {
  task: ReviewTask
  busy: boolean
  drafts: ReadonlySet<string>
  change: (action: TaskAction, retryUnknown?: boolean) => void
  onJump: (id: string) => void
}

export default function ReviewTaskStatus({ task, busy, drafts, change, onJump }: StatusProps) {
  const [retryUnknown, setRetryUnknown] = useState(false)
  const issues = task.items.filter(item => item.status === 'failed' || item.status === 'unknown')
  const retries = issues.filter(item => item.status === 'failed' || retryUnknown)
  const draftConflict = retries.some(item => drafts.has(item.prompt_item_id))
  const finished = task.succeeded + task.failed + task.unknown + task.skipped
  const canPause = task.status === 'pending' || task.status === 'running'
  return (
    <section className="pref-task-status" aria-label={t('批量标注进度')}>
      <div className="pref-task-row">
        <Status status={task.status} />
        <strong>{task.model_name} · {batchTemplateName(task)}</strong>
        <span>{mode(task.kind)} · {t('并发 {0}', task.concurrency)}</span>
        <span>{formatDate(task.created_at)}</span>
        <div className="pref-task-actions">
          {task.call_count > 0 && (
            <a className="text-link" href={'#/calls/' + encodeURIComponent(task.id)} target="_blank" rel="noopener noreferrer">
              {t('请求明细')} <ExternalLink size={13} aria-hidden="true" />
            </a>
          )}
          {canPause && <button type="button" className="button secondary" disabled={busy} onClick={() => change('pause')}>
            <Pause size={14} />{t('暂停')}
          </button>}
          {task.status === 'paused' && <>
            <button type="button" className="button primary" disabled={busy} onClick={() => change('resume')}>
              <Play size={14} />{t('继续')}
            </button>
            <button type="button" className="button secondary" disabled={busy}
              onClick={() => window.confirm(t('停止本次批量标注？已保存的建议会保留，剩余条目将不再派发。')) && change('cancel')}>
              <Square size={14} />{t('停止')}
            </button>
          </>}
        </div>
      </div>
      <div className="pref-task-row">
        <progress aria-label={t('批量标注进度')} max={Math.max(1, task.total)} value={finished} />
        <strong>{finished} / {task.total}</strong>
        <span>{t('已评 {0} · 在途 {1} · 跳过 {2} · 失败 {3} · 结果未知 {4}',
          task.succeeded, task.running, task.skipped, task.failed, task.unknown)}</span>
        <span>{t('{0} 次调用', task.call_count)} · {task.total_tokens == null ? t('用量未知') : digits.format(task.total_tokens) + ' tokens'}</span>
      </div>
      <SkipReasons reasons={task.skip_reasons} />
      {task.status === 'pausing' && <p className="field-help">{t('已停止派发，正在等待已发送的请求结束。')}</p>}
      {task.unknown > 0 && <p className="pref-warning">{t('结果未知的请求可能已计费。请先核对请求明细，再决定是否重试。')}</p>}
      {issues.length > 0 && <details>
        <summary>{t('查看失败与结果未知的条目（{0}）', issues.length)}</summary>
        <ul>{issues.map(item => <li key={item.prompt_item_id}>
          <button type="button" className="button-reset text-link" onClick={() => onJump(item.prompt_item_id)}>
            {t('提示词 #{0}', item.prompt_index)}
          </button>
          <strong>{item.status === 'failed' ? t('失败') : t('结果未知')}</strong>
          <span>{t('尝试 {0} 次', item.attempts)}</span>
          {item.call_ids.map(id => <span key={id}>{t('调用 #{0}', id)}</span>)}
          {item.error && <span>{serviceError(item.error)}</span>}
        </li>)}</ul>
      </details>}
      {task.status === 'failed' && issues.length > 0 && <div className="pref-task-row">
        {task.unknown > 0 && <label className="pref-task-check">
          <input type="checkbox" checked={retryUnknown} disabled={busy} onChange={event => setRetryUnknown(event.target.checked)} />
          {t('同时重试结果未知的 {0} 条，可能重复计费', task.unknown)}
        </label>}
        {draftConflict && <span className="pref-warning">{t('重试范围内有未保存的草稿，请先处理。')}</span>}
        <button type="button" className="button secondary" disabled={busy || !retries.length || draftConflict}
          onClick={() => window.confirm(t('确认重新发送 {0} 条请求？可能产生额外费用。', retries.length)) && change('retry', retryUnknown)}>
          <RotateCw size={14} />{retryUnknown ? t('重试 {0} 条', retries.length) : t('重试失败项（{0}）', task.failed)}
        </button>
      </div>}
    </section>
  )
}
