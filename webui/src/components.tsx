import { t } from './i18n'
import { useId, useLayoutEffect, useRef, useState, type KeyboardEventHandler, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { AlertCircle, TriangleAlert, X, type LucideIcon } from 'lucide-react'
import type { CaptionItem, CaptionTask, Task } from './tasks.types'

export function taskDisplayName(task: Task) {
  if (task.task_type === 'image_caption' && task.params.remark) return task.params.remark
  return basename(task.input_dir)
}

export function captionProgress(summary: CaptionTask['summary']) {
  const total = summary?.images_total ?? 0
  const done = (summary?.succeeded ?? 0) + (summary?.failed ?? 0)
  const percent = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0
  return { total, done, percent }
}

export const captionItemStatusLabels: Readonly<Record<CaptionItem['processing_status'], string>> = {
  get succeeded() { return t('已完成') },
  get failed() { return t('失败') },
  get pending() { return t('等待中') },
  get running() { return t('处理中') },
}

export const statusLabels: Readonly<Record<string, string>> = {
  get pending() { return t('等待处理') },
  get running() { return t('正在处理') },
  get pausing() { return t('暂停中') },
  get paused() { return t('已暂停') },
  get succeeded() { return t('已完成') },
  get failed() { return t('失败') },
  get deletion_pending() { return t('待完成删除') },
  get queued() { return t('排队中') },
  get cancelled() { return t('已停止') },
}

export { digits, formatDate } from './i18n'

export function formatBytes(bytes?: number | null) {
  if (bytes == null) return '—'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let index = 0
  let value = bytes
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024
    index++
  }
  return `${value.toFixed(index === 0 ? 0 : 2)} ${units[index]}`
}

export function basename(path: string) {
  return path.split(/[/\\]/).filter(Boolean).at(-1) || path
}

export function Brand() {
  return (
    <span className="brand">
      <svg className="brand-mark" viewBox="0 0 36 36" aria-hidden="true">
        <path fill="currentColor" d="M2 5h17a14 14 0 0 1 0 28H2l5-8h12a6 6 0 0 0 0-12H7Z" />
        <path fill="var(--accent-highlight)" d="M2 5h17a14 14 0 0 1 12.3 7.3l-6.6 4.9A6 6 0 0 0 19 13H7Z" />
        <path fill="currentColor" d="M2 16h18l-4 6H2Z" />
      </svg>
      <span className="wordmark">DiffusionStation <span>for DGX</span></span>
    </span>
  )
}

export function Notice({ children }: { children: ReactNode }) {
  return (
    <div className="notice" role="alert">
      <AlertCircle size={18} aria-hidden="true" />
      <div>{children}</div>
    </div>
  )
}

interface StatePanelProps {
  icon: LucideIcon
  title: ReactNode
  description?: ReactNode
  children?: ReactNode
}

export function StatePanel({ icon: Icon, title, description, children }: StatePanelProps) {
  return (
    <div className="state-panel">
      <div className="state-icon"><Icon size={25} strokeWidth={1.6} aria-hidden="true" /></div>
      <h3>{title}</h3>
      {description && <p>{description}</p>}
      {children}
    </div>
  )
}

export function Status({ status }: { status: string }) {
  return <span className={`status status-${status}`}><i />{statusLabels[status] ?? status}</span>
}

interface DialogProps {
  title: ReactNode
  titleIcon?: LucideIcon
  descriptionId?: string
  headerActions?: ReactNode
  onKeyDown?: KeyboardEventHandler<HTMLDialogElement>
  children: ReactNode
  onClose: () => void
  busy?: boolean
  className?: string
}

export function Dialog({
  title, titleIcon: TitleIcon, descriptionId, headerActions, children, onClose, onKeyDown, busy = false, className = '',
}: DialogProps) {
  const dialog = useRef<HTMLDialogElement>(null)
  const titleId = useId()

  // Close while the dialog is still in the DOM so the browser restores focus to its opener.
  useLayoutEffect(() => {
    const element = dialog.current
    if (!element) return
    element.showModal()
    return () => element.close()
  }, [])

  return (
    <dialog
      ref={dialog}
      className={`dialog ${className}`}
      aria-labelledby={titleId}
      aria-describedby={descriptionId}
      onKeyDown={onKeyDown}
      onCancel={(event) => {
        event.preventDefault()
        event.stopPropagation()
        if (!busy) onClose()
      }}
    >
      <div className="dialog-heading">
        {TitleIcon ? (
          <div className="dialog-title">
            <span className="dialog-title-icon"><TitleIcon size={19} aria-hidden="true" /></span>
            <h2 id={titleId}>{title}</h2>
          </div>
        ) : <h2 id={titleId}>{title}</h2>}
        {headerActions}
        <button className="icon-button" type="button" aria-label={t('关闭')} onClick={onClose} disabled={busy}>
          <X size={20} aria-hidden="true" />
        </button>
      </div>
      {children}
    </dialog>
  )
}

interface ConfirmOptions {
  title: string
  subject?: string
  message: string
  confirmLabel: string
  danger?: boolean
}

export function ConfirmDialog({
  title, subject, message, confirmLabel, danger, onDecision,
}: ConfirmOptions & { onDecision: (confirmed: boolean) => void }) {
  const descriptionId = useId()
  const cancelButton = useRef<HTMLButtonElement>(null)
  useLayoutEffect(() => { cancelButton.current?.focus() }, [])
  const cancel = () => onDecision(false)

  return (
    <Dialog title={title} titleIcon={danger ? TriangleAlert : AlertCircle} descriptionId={descriptionId}
      className={danger ? 'confirm-dialog confirm-danger' : 'confirm-dialog'} onClose={cancel}>
      <div className="dialog-body" id={descriptionId}>
        {subject && <div className="confirm-subject">{subject}</div>}
        <p>{message}</p>
      </div>
      <div className="dialog-actions">
        <button ref={cancelButton} className="button secondary" type="button" onClick={cancel}>{t('取消')}</button>
        <button className={danger ? 'button danger-button' : 'button primary'} type="button" onClick={() => onDecision(true)}>
          {confirmLabel}
        </button>
      </div>
    </Dialog>
  )
}

export function useConfirm() {
  const [options, setOptions] = useState<ConfirmOptions | null>(null)
  const pending = useRef<((confirmed: boolean) => void) | null>(null)

  // A page change or a polling update can remove the caller while it waits.
  useLayoutEffect(() => () => {
    pending.current?.(false)
    pending.current = null
  }, [])

  function confirmAction(next: ConfirmOptions) {
    if (pending.current) return Promise.resolve(false)
    return new Promise<boolean>((resolve) => {
      pending.current = resolve
      setOptions(next)
    })
  }

  function finish(confirmed: boolean) {
    pending.current?.(confirmed)
    pending.current = null
    setOptions(null)
  }

  const confirmDialog = options && createPortal(<ConfirmDialog {...options} onDecision={finish} />, document.body)
  return { confirmAction, confirmDialog }
}
