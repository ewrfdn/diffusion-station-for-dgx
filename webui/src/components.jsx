import { useEffect, useId, useRef } from 'react'
import { AlertCircle, ScanLine, X } from 'lucide-react'

export const statusLabels = {
  pending: '等待处理',
  running: '正在处理',
  succeeded: '已完成',
  failed: '失败',
  deletion_pending: '待完成删除',
}

const dateFormat = new Intl.DateTimeFormat('zh-CN', {
  dateStyle: 'medium',
  timeStyle: 'short',
  hour12: false,
})

export const digits = new Intl.NumberFormat('zh-CN')

export function formatDate(value) {
  return value ? dateFormat.format(new Date(value)) : '—'
}

export function basename(path) {
  return path.split(/[/\\]/).filter(Boolean).at(-1) || path
}

export function Brand() {
  return (
    <div className="brand">
      <span className="brand-mark"><ScanLine size={23} strokeWidth={1.8} aria-hidden="true" /></span>
      <span>帧标工作台</span>
    </div>
  )
}

export function Notice({ children }) {
  return (
    <div className="notice" role="alert">
      <AlertCircle size={18} aria-hidden="true" />
      <div>{children}</div>
    </div>
  )
}

export function StatePanel({ icon: Icon, title, description, children }) {
  return (
    <div className="state-panel">
      <div className="state-icon"><Icon size={25} strokeWidth={1.6} aria-hidden="true" /></div>
      <h3>{title}</h3>
      {description && <p>{description}</p>}
      {children}
    </div>
  )
}

export function Status({ status }) {
  return <span className={`status status-${status}`}><i />{statusLabels[status]}</span>
}

export function Dialog({ title, titleIcon: TitleIcon, children, onClose, busy = false, className = '' }) {
  const dialog = useRef(null)
  const titleId = useId()

  useEffect(() => {
    const element = dialog.current
    element.showModal()
    return () => element.close()
  }, [])

  return (
    <dialog
      ref={dialog}
      className={`dialog ${className}`}
      aria-labelledby={titleId}
      onCancel={(event) => {
        event.preventDefault()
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
        <button className="icon-button" type="button" aria-label="关闭" onClick={onClose} disabled={busy}>
          <X size={20} aria-hidden="true" />
        </button>
      </div>
      {children}
    </dialog>
  )
}
