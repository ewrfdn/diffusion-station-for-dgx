import { useEffect, useRef, useState } from 'react'
import {
  Check, ChevronDown, ChevronLeft, ChevronRight, Copy, FileImage, ImageOff,
  LoaderCircle, Pencil, RotateCcw, Scan, Trash2,
} from 'lucide-react'
import { ApiError, describeError, request, taskPath } from './api'
import { basename, Dialog, formatDate, Notice, Status } from './components'
import type { CaptionItem, CaptionItemDetail } from './tasks.types'
import './caption-viewer.css'

interface ViewerProps {
  taskId: string
  item: CaptionItem
  index: number
  total: number
  loadingPage: boolean
  taskRunning?: boolean
  mutating?: boolean
  actionError?: string
  onPrev: () => void
  onNext: () => void
  onToggleDeleted?: (item: CaptionItem) => void
  onSaved: (updated: CaptionItemDetail) => void
  onClose: () => void
}

function ViewerImage({ item }: { item: CaptionItem }) {
  const [dimensions, setDimensions] = useState('')
  const [failed, setFailed] = useState(false)
  const [actualSize, setActualSize] = useState(false)

  return (
    <div className="viewer-stage">
      {failed ? (
        <div className="viewer-image-error">
          <ImageOff size={28} aria-hidden="true" />
          <p>无法读取原图</p>
          <button type="button" className="button secondary" onClick={() => setFailed(false)}>重试</button>
        </div>
      ) : (
        <div className={`viewer-image${actualSize ? ' actual-size' : ''}`}>
          <img src={item.image_url} alt={item.rel_path} onError={() => setFailed(true)}
            onLoad={({ currentTarget: image }) => setDimensions(`${image.naturalWidth} × ${image.naturalHeight}`)} />
          {!dimensions && <LoaderCircle className="spin" aria-label="正在加载原图" size={24} />}
        </div>
      )}
      {dimensions && !failed && (
        <button type="button" className="button viewer-scale" title={actualSize ? '适应窗口' : '原始尺寸'}
          aria-label="原始尺寸" aria-pressed={actualSize} onClick={() => setActualSize(!actualSize)}>
          <Scan size={16} aria-hidden="true" />{dimensions}
        </button>
      )}
    </div>
  )
}

type EditorMode = 'view' | 'edit' | 'dirty' | 'saving'

interface PanelProps extends Pick<ViewerProps, 'taskId' | 'item' | 'onSaved'> {
  mode: EditorMode
  setMode: (mode: EditorMode) => void
  readOnlyReason: string
}

function diskCaption(detail: CaptionItemDetail | null) {
  const value = detail?.sidecar_json?.caption
  return typeof value === 'string' ? value : null
}

function CaptionPanel({ taskId, item, mode, setMode, readOnlyReason, onSaved }: PanelProps) {
  const [detail, setDetail] = useState<CaptionItemDetail | null>(null)
  const [error, setError] = useState('')
  const [draft, setDraft] = useState('')
  const [saveError, setSaveError] = useState('')
  const [conflict, setConflict] = useState<CaptionItemDetail | null>(null)
  const [feedback, setFeedback] = useState<'idle' | 'copied' | 'failed' | 'saved'>('idle')
  const textRef = useRef<HTMLDivElement>(null)
  const path = `${taskPath(taskId)}/caption-items/${item.id}`
  const expected = diskCaption(detail)
  const caption = expected ?? detail?.caption ?? item.caption ?? ''
  const editing = mode !== 'view'
  const saving = mode === 'saving'
  const loading = !detail && !error
  const fileError = error || detail?.sidecar_error
  const blocked = readOnlyReason || fileError || (loading ? '正在读取标注文件' : '')
  const canSave = !blocked && !saving && !conflict && !!draft.trim() && draft !== expected

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    request<CaptionItemDetail>(path, { signal })
      .then(data => { if (!signal.aborted) setDetail(data) })
      .catch(failure => { if (!signal.aborted) setError(describeError(failure, '无法读取标注文件。')) })
    return () => controller.abort()
  }, [path])

  useEffect(() => {
    if (feedback === 'idle') return
    const timer = window.setTimeout(() => setFeedback('idle'), 2400)
    return () => window.clearTimeout(timer)
  }, [feedback])

  async function copyCaption() {
    try {
      await navigator.clipboard.writeText(caption)
      setFeedback('copied')
    } catch {
      if (textRef.current) window.getSelection()?.selectAllChildren(textRef.current)
      setFeedback('failed')
    }
  }

  function startEditing() {
    setDraft(caption)
    setFeedback('idle')
    setSaveError('')
    setMode('edit')
  }

  function resolveConflict(keepDraft: boolean) {
    if (!conflict) return
    setDetail(conflict)
    onSaved(conflict)
    setConflict(null)
    setSaveError('')
    setMode(keepDraft ? 'dirty' : 'view')
  }

  async function save() {
    if (!canSave) return
    setMode('saving')
    setSaveError('')
    try {
      const updated = await request<CaptionItemDetail>(path, {
        method: 'PATCH', body: { caption: draft, expected_caption: expected },
      })
      setDetail(updated)
      setMode('view')
      setFeedback('saved')
      onSaved(updated)
    } catch (failure) {
      setSaveError(describeError(failure, '保存标注失败，请重试。'))
      if (failure instanceof ApiError && failure.status === 409) {
        const latest = await request<CaptionItemDetail>(path).catch(() => null)
        if (latest && !latest.sidecar_error && diskCaption(latest) !== expected) setConflict(latest)
      }
      setMode(draft === caption ? 'edit' : 'dirty')
    }
  }

  return (
    <section className="viewer-panel" aria-label="标注详情">
      <header>
        <h3>{editing ? '编辑标注' : '标注内容'}</h3>
        <div className="viewer-caption-actions">
          {editing ? (
            <>
              <button type="button" className="button secondary row-retry" disabled={saving}
                onClick={() => conflict ? resolveConflict(false) : setMode('view')}>取消</button>
              <button type="button" className="button primary row-retry" title="保存标注 (Ctrl + Enter)"
                onClick={save} disabled={!canSave}>
                {saving ? <LoaderCircle className="spin" size={15} /> : <Check size={15} />}
                {saving ? '保存中' : '保存'}
              </button>
            </>
          ) : (
            <>
              {caption && (
                <button type="button" className="button secondary row-retry" aria-label="复制标注" title="复制标注" onClick={copyCaption}>
                  {feedback === 'copied' ? <Check size={15} /> : <Copy size={15} />}
                  <span>{feedback === 'copied' ? '已复制' : '复制标注'}</span>
                </button>
              )}
              <button type="button" className="button secondary row-retry" disabled={!!blocked}
                title={blocked || '编辑标注'} aria-label="编辑标注" onClick={startEditing}>
                <Pencil size={14} />编辑
              </button>
            </>
          )}
        </div>
      </header>
      {feedback === 'failed' && <p role="alert" className="muted">无法访问剪贴板，请手动复制。</p>}
      {feedback === 'saved' && <div role="status" className="caption-saved"><Check size={14} />已保存</div>}
      {editing ? (
        <div className="caption-editor">
          <textarea aria-label="标注正文" autoFocus rows={8} readOnly={saving} value={draft}
            placeholder="输入标注内容"
            onChange={(event) => {
              const value = event.target.value
              setDraft(value)
              if (!conflict) setSaveError('')
              setMode(value === caption ? 'edit' : 'dirty')
            }}
            onKeyDown={(event) => {
              if (event.nativeEvent.isComposing || !(event.ctrlKey || event.metaKey)) return
              if (event.key === 'Enter' || event.key.toLowerCase() === 's') {
                event.preventDefault()
                void save()
              }
            }}
          />
          {saveError && <Notice>{saveError}</Notice>}
          {conflict && (
            <div className="caption-conflict">
              <strong>磁盘上的最新标注</strong>
              <p>{diskCaption(conflict) || '暂无标注内容'}</p>
              <div className="viewer-caption-actions">
                <button className="button secondary row-retry" type="button" onClick={() => resolveConflict(false)}>采用最新内容</button>
                <button className="button secondary row-retry" type="button" onClick={() => resolveConflict(true)}>保留草稿</button>
              </div>
            </div>
          )}
        </div>
      ) : caption ? (
        <div className="caption-preview-fulltext" ref={textRef}>{caption}</div>
      ) : item.last_error || fileError ? (
        <Notice>{item.last_error || fileError}</Notice>
      ) : loading ? (
        <p className="inline-loading compact"><LoaderCircle className="spin" size={16} aria-label="正在读取标注" /></p>
      ) : <p className="muted">暂无标注内容</p>}
      <dl className="details-list">
        <dt>相对路径</dt><dd><code>{item.rel_path}</code></dd>
        <dt>图片路径</dt><dd><code>{item.path}</code></dd>
        <dt>标注文件</dt><dd><code>{item.sidecar_path}</code></dd>
        <dt>尝试次数</dt><dd>{item.attempts} 次</dd>
        <dt>更新时间</dt><dd>{formatDate(detail?.updated_at ?? item.updated_at)}</dd>
        {item.deleted_at && <><dt>软删除时间</dt><dd>{formatDate(item.deleted_at)}</dd></>}
      </dl>
      <details>
        <summary>原始 JSON<ChevronDown size={16} aria-hidden="true" /></summary>
        {loading ? (
          <p className="inline-loading compact"><LoaderCircle className="spin" size={16} aria-label="正在读取 JSON" /></p>
        ) : fileError ? (
          <Notice>{fileError}</Notice>
        ) : detail?.sidecar_exists && detail.sidecar_json ? (
          <pre className="prompt-preview">{JSON.stringify(detail.sidecar_json, null, 2)}</pre>
        ) : <p className="muted">未找到同名 JSON 文件</p>}
      </details>
    </section>
  )
}

export default function CaptionViewer({
  taskId, item, index, total, loadingPage, taskRunning, mutating, actionError, onPrev, onNext, onClose, onToggleDeleted, onSaved,
}: ViewerProps) {
  const [mode, setMode] = useState<EditorMode>('view')
  const [confirmDiscard, setConfirmDiscard] = useState(false)
  const busy = mutating || loadingPage || mode !== 'view'
  const canPrev = !busy && index > 0
  const canNext = !busy && index < total - 1
  const restoring = Boolean(item.deleted_at)
  const readOnlyReason = restoring ? '恢复后可编辑标注'
    : taskRunning ? '任务结束后可编辑标注'
    : mutating || loadingPage ? '正在处理' : ''
  const ActionIcon = mutating ? LoaderCircle : restoring ? RotateCcw : Trash2

  useEffect(() => {
    function handleKey(event: KeyboardEvent) {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return
      if (event.target instanceof HTMLElement && event.target.closest('input,textarea,select,[contenteditable]')) return
      if (event.key === 'ArrowLeft' && canPrev) {
        event.preventDefault()
        onPrev()
      } else if (event.key === 'ArrowRight' && canNext) {
        event.preventDefault()
        onNext()
      }
    }
    window.addEventListener('keydown', handleKey)
    return () => window.removeEventListener('keydown', handleKey)
  }, [canPrev, canNext, onPrev, onNext])

  useEffect(() => {
    if (mode !== 'dirty' && mode !== 'saving') return
    const preventUnload = (event: BeforeUnloadEvent) => event.preventDefault()
    window.addEventListener('beforeunload', preventUnload)
    return () => window.removeEventListener('beforeunload', preventUnload)
  }, [mode])

  function closeViewer() {
    if (mode === 'dirty') setConfirmDiscard(true)
    else if (mode !== 'saving') onClose()
  }

  const title = (
    <>
      <span title={item.rel_path}>{basename(item.rel_path)}</span>
      <Status status={item.status} />
      {restoring && <span className="status status-failed">已软删除</span>}
    </>
  )

  return (
    <Dialog title={title} titleIcon={FileImage} onClose={closeViewer} busy={mode === 'saving'} className="caption-preview-dialog">
      <div className="viewer-content" key={`${taskId}/${item.id}`}>
        <ViewerImage item={item} />
        <CaptionPanel item={item} taskId={taskId} mode={mode} setMode={setMode}
          readOnlyReason={readOnlyReason} onSaved={onSaved} />
      </div>
      <footer className="viewer-toolbar">
        {actionError && <Notice>{actionError}</Notice>}
        <div className="viewer-pager">
          <button type="button" className="button secondary" aria-label="上一张" title="上一张 (←)" disabled={!canPrev} onClick={onPrev}>
            <ChevronLeft size={17} aria-hidden="true" /><span>上一张</span>
          </button>
          <span aria-live="polite">{loadingPage ? '加载中…' : `${index + 1} / ${total}`}</span>
          <button type="button" className="button secondary" aria-label="下一张" title="下一张 (→)" disabled={!canNext} onClick={onNext}>
            <span>下一张</span><ChevronRight size={17} aria-hidden="true" />
          </button>
        </div>
        {onToggleDeleted && (
          <button type="button" className={`button ${restoring ? 'primary' : 'danger-button'}`}
            disabled={taskRunning || busy} onClick={() => onToggleDeleted(item)}
            title={taskRunning ? '任务结束后可删除或恢复' : restoring ? '恢复后可导出' : '保留磁盘原文件，导出时自动跳过'}>
            <ActionIcon size={16} className={mutating ? 'spin' : undefined} aria-hidden="true" />
            {restoring ? '恢复' : '软删除'}
          </button>
        )}
      </footer>
      {confirmDiscard && (
        <Dialog title="放弃未保存的标注？" onClose={() => setConfirmDiscard(false)}>
          <div className="dialog-actions">
            <button type="button" className="button secondary" onClick={() => setConfirmDiscard(false)}>继续编辑</button>
            <button type="button" className="button danger-button" onClick={onClose}>放弃修改</button>
          </div>
        </Dialog>
      )}
    </Dialog>
  )
}
