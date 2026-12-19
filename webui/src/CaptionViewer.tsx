import { serviceError, t } from './i18n'
import { useEffect, useRef, useState } from 'react'
import {
  Check, ChevronDown, ChevronLeft, ChevronRight, Copy, FileImage,
  LoaderCircle, Pencil, RotateCcw, Trash2,
} from 'lucide-react'
import { ApiError, describeError, imageUrl, request } from './api'
import { basename, Dialog, formatDate, Notice, Status } from './components'
import { CaptionLength, CaptionScore } from './CaptionSummary'
import type { CaptionItem } from './tasks.types'
import TagInput, { parseTags } from './TagInput'
import ViewerImage from './ViewerImage'

interface ViewerProps {
  itemsPath: string
  item: CaptionItem
  index: number
  total: number
  loadingPage: boolean
  taskRunning?: boolean
  collectionDeleted?: boolean
  mutating?: boolean
  actionError?: string
  onPrev: () => void
  onNext: () => void
  onToggleDeleted?: (item: CaptionItem) => void
  onSaved: (updated: CaptionItem) => void
  onClose: () => void
}

type EditorMode = 'view' | 'edit' | 'dirty' | 'saving'

interface PanelProps extends Pick<ViewerProps, 'itemsPath' | 'item' | 'onSaved'> {
  mode: EditorMode
  setMode: (mode: EditorMode) => void
  readOnlyReason: string
}

export function captionDraft(item: CaptionItem) {
  return {
    caption: item.caption ?? '',
    tags: (item.tags ?? []).join('，'),
    attribute: JSON.stringify(item.attribute ?? {}, null, 2),
  }
}

type Draft = ReturnType<typeof captionDraft>

export function captionUpdate(item: CaptionItem, draft: Draft) {
  const before = captionDraft(item)
  const editedTags = before.tags !== draft.tags
  const editedAttribute = before.attribute !== draft.attribute
  const { tags, error } = parseTags(draft.tags)
  let attribute: Record<string, unknown> | undefined
  let attributeError = ''
  if (editedAttribute) {
    try {
      const parsed = JSON.parse(draft.attribute)
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) attribute = parsed
      else attributeError = t('属性必须是对象，例如 {}。')
    } catch {
      attributeError = t('请检查属性格式，键名和字符串应使用双引号。')
    }
  }
  return {
    changed: draft.caption !== before.caption || editedTags || editedAttribute,
    valid: !attributeError && (!editedTags || !error),
    attributeError,
    body: {
      caption: draft.caption,
      expected_caption: item.caption,
      expected_revision: item.revision,
      ...(editedTags ? { tags } : {}),
      ...(editedAttribute ? { attribute } : {}),
    },
  }
}

function CaptionPanel({ itemsPath, item, mode, setMode, readOnlyReason, onSaved }: PanelProps) {
  const [detail, setDetail] = useState<CaptionItem | null>(null)
  const [error, setError] = useState('')
  const [draft, setDraft] = useState(() => captionDraft(item))
  const [saveError, setSaveError] = useState('')
  const [conflict, setConflict] = useState<CaptionItem | null>(null)
  const [feedback, setFeedback] = useState<'idle' | 'copied' | 'failed' | 'saved'>('idle')
  const textRef = useRef<HTMLDivElement>(null)
  const path = `${itemsPath}/${item.id}`
  const record = detail ?? item
  const caption = record.caption ?? ''
  const update = captionUpdate(record, draft)
  const editing = mode !== 'view'
  const saving = mode === 'saving'
  const loading = !detail && !error
  const blocked = readOnlyReason || error || (loading ? t('正在读取标注') : record.status === 'deleted' ? t('恢复后可编辑标注') : '')
  const canSave = !blocked && !saving && !conflict && update.valid && update.changed

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    request<CaptionItem>(path, { signal })
      .then(data => { if (!signal.aborted) setDetail(data) })
      .catch(failure => { if (!signal.aborted) setError(describeError(failure, t('无法读取标注。'))) })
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
    setDraft(captionDraft(record))
    setFeedback('idle')
    setSaveError('')
    setMode('edit')
  }

  function changeDraft(fields: Partial<Draft>) {
    const next = { ...draft, ...fields }
    setDraft(next)
    if (!conflict) setSaveError('')
    setMode(captionUpdate(record, next).changed ? 'dirty' : 'edit')
  }

  function resolveConflict(keepDraft: boolean) {
    if (!conflict) return
    setDetail(conflict)
    onSaved(conflict)
    setConflict(null)
    setSaveError('')
    if (!keepDraft) {
      setMode('view')
      return
    }
    // Rebase only fields edited locally, keeping the latest data for all other fields.
    const before = captionDraft(record)
    const latest = captionDraft(conflict)
    const next = {
      caption: draft.caption === before.caption ? latest.caption : draft.caption,
      tags: draft.tags === before.tags ? latest.tags : draft.tags,
      attribute: draft.attribute === before.attribute ? latest.attribute : draft.attribute,
    }
    setDraft(next)
    setMode(captionUpdate(conflict, next).changed ? 'dirty' : 'edit')
  }

  async function save() {
    if (!canSave) return
    setMode('saving')
    setSaveError('')
    try {
      const updated = await request<CaptionItem>(path, {
        method: 'PATCH', body: update.body,
      })
      setDetail(updated)
      setMode('view')
      setFeedback('saved')
      onSaved(updated)
    } catch (failure) {
      setSaveError(describeError(failure, t('保存标注失败，请重试。')))
      if (failure instanceof ApiError && failure.status === 409) {
        const latest = await request<CaptionItem>(path).catch(() => null)
        if (latest && (latest.revision !== record.revision || latest.caption !== record.caption)) setConflict(latest)
      }
      setMode(update.changed ? 'dirty' : 'edit')
    }
  }

  return (
    <section className="viewer-panel" aria-label={t('标注详情')}>
      <header>
        <div className="viewer-caption-title">
          <h3>{editing ? t('编辑标注') : t('标注内容')}</h3>
          <CaptionLength text={editing ? draft.caption : caption} />
        </div>
        <div className="viewer-caption-actions">
          {editing ? (
            <>
              <button type="button" className="button secondary row-retry" disabled={saving}
                onClick={() => conflict ? resolveConflict(false) : setMode('view')}>{t('取消')}</button>
              <button type="button" className="button primary row-retry" title={t('保存标注 (Ctrl + Enter)')}
                onClick={save} disabled={!canSave}>
                {saving ? <LoaderCircle className="spin" size={15} /> : <Check size={15} />}
                {saving ? t('保存中') : t('保存')}
              </button>
            </>
          ) : (
            <>
              {caption && (
                <button type="button" className="button secondary row-retry copy-caption" aria-label={t('复制标注')} title={t('复制标注')} onClick={copyCaption}>
                  {feedback === 'copied' ? <Check size={15} /> : <Copy size={15} />}
                  <span>{feedback === 'copied' ? t('已复制') : t('复制标注')}</span>
                </button>
              )}
              <button type="button" className="button secondary row-retry" disabled={!!blocked}
                title={blocked || t('编辑标注')} aria-label={t('编辑标注')} onClick={startEditing}>
                <Pencil size={14} />{t('编辑')}
              </button>
            </>
          )}
        </div>
      </header>
      {feedback === 'failed' && <p role="alert" className="muted">{t('无法访问剪贴板，请手动复制。')}</p>}
      {feedback === 'saved' && <div role="status" className="caption-saved"><Check size={14} />{t('已保存')}</div>}
      {record.last_error && <Notice>{serviceError(record.last_error)}</Notice>}
      {error && <Notice>{error}</Notice>}
      {!editing && <CaptionScore item={record} detailed />}
      {editing ? (
        <div className="caption-editor" onKeyDown={event => {
          if (event.nativeEvent.isComposing || !(event.ctrlKey || event.metaKey)) return
          if (event.key === 'Enter' || event.key.toLowerCase() === 's') {
            event.preventDefault()
            void save()
          }
        }}>
          <textarea aria-label={t('标注正文')} autoFocus rows={8} readOnly={saving} value={draft.caption}
            placeholder={t('可清空标注正文')}
            onChange={event => changeDraft({ caption: event.target.value })}
          />
          <TagInput value={draft.tags} disabled={saving} onChange={tags => changeDraft({ tags })} />
          <label className="field">
            <span>{t('属性 ')}<span className="field-help">{t('JSON 对象')}</span></span>
            <textarea className="attribute-editor" aria-label={t('标注属性')} rows={3} readOnly={saving} spellCheck={false}
              value={draft.attribute} onChange={event => changeDraft({ attribute: event.target.value })} />
            {update.attributeError && <span className="caption-error-text">{update.attributeError}</span>}
          </label>
          {blocked && <p className="muted">{blocked}</p>}
          {saveError && <Notice>{saveError}</Notice>}
          {conflict && (
            <div className="caption-conflict">
              <strong>{t('最新标注 · 版本 {0}', conflict.revision)}</strong>
              <p>{conflict.caption || t('暂无标注内容')}</p>
              <p>{t('标签 {0}', conflict.tags.join(t('、')) || '—')}</p>
              <pre className="prompt-preview">{JSON.stringify(conflict.attribute, null, 2)}</pre>
              <div className="viewer-caption-actions">
                <button className="button secondary row-retry" type="button" onClick={() => resolveConflict(false)}>{t('采用最新内容')}</button>
                <button className="button secondary row-retry" type="button" onClick={() => resolveConflict(true)}>{t('保留草稿')}</button>
              </div>
            </div>
          )}
        </div>
      ) : caption ? (
        <div className="caption-preview-fulltext" ref={textRef}>{caption}</div>
      ) : loading ? (
        <p className="inline-loading compact"><LoaderCircle className="spin" size={16} aria-label={t('正在读取标注')} /></p>
      ) : <p className="muted">{t('暂无标注内容')}</p>}
      <dl className="details-list">
        <dt>{t('相对路径')}</dt><dd><code>{item.rel_path}</code></dd>
        <dt>{t('图片路径')}</dt><dd><code>{item.path}</code></dd>
        <dt>{t('标签')}</dt><dd>{record.tags?.join(t('、')) || '—'}</dd>
        <dt>{t('文件 SHA256')}</dt><dd><code>{record.file_sha256 || '—'}</code></dd>
        <dt>pHash</dt><dd><code>{record.phash || '—'}</code></dd>
        <dt>{t('标注版本')}</dt><dd>{record.revision}</dd>
        <dt>{t('尝试次数')}</dt><dd>{t('{0} 次', record.attempts)}</dd>
        <dt>{t('更新时间')}</dt><dd>{formatDate(record.updated_at)}</dd>
      </dl>
      {!editing && (
        <details>
          <summary>{t('标注属性')}<ChevronDown size={16} aria-hidden="true" /></summary>
          <pre className="prompt-preview">{JSON.stringify(record.attribute ?? {}, null, 2)}</pre>
        </details>
      )}
    </section>
  )
}

export default function CaptionViewer({
  itemsPath, item, index, total, loadingPage, taskRunning, collectionDeleted, mutating, actionError, onPrev, onNext, onClose, onToggleDeleted, onSaved,
}: ViewerProps) {
  const [mode, setMode] = useState<EditorMode>('view')
  const [confirmDiscard, setConfirmDiscard] = useState(false)
  const busy = mutating || loadingPage || mode !== 'view'
  const canPrev = !busy && index > 0
  const canNext = !busy && index < total - 1
  const restoring = item.status === 'deleted'
  const readOnlyReason = collectionDeleted ? t('请先从回收站恢复标注集合')
    : restoring ? t('恢复后可编辑标注')
    : taskRunning ? t('任务暂停或结束后可编辑标注')
    : mutating || loadingPage ? t('正在处理') : ''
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
      <Status status={item.processing_status} />
      {restoring && <span className="status status-failed">{t('已软删除')}</span>}
    </>
  )

  return (
    <Dialog title={title} titleIcon={FileImage} onClose={closeViewer} busy={mode === 'saving'} className="caption-preview-dialog">
      <div className="viewer-content" key={`${itemsPath}/${item.id}`}>
        <ViewerImage src={item.id == null ? item.image_url : imageUrl(item.id, 'caption', 'original')} alt={item.rel_path} />
        <CaptionPanel key={item.status} item={item} itemsPath={itemsPath} mode={mode} setMode={setMode}
          readOnlyReason={readOnlyReason} onSaved={onSaved} />
      </div>
      <footer className="viewer-toolbar">
        {actionError && <Notice>{actionError}</Notice>}
        <div className="viewer-pager">
          <button type="button" className="button secondary" aria-label={t('上一张')} title={t('上一张 (←)')} disabled={!canPrev} onClick={onPrev}>
            <ChevronLeft size={17} aria-hidden="true" /><span>{t('上一张')}</span>
          </button>
          <span aria-live="polite">{loadingPage ? t('加载中…') : `${index + 1} / ${total}`}</span>
          <button type="button" className="button secondary" aria-label={t('下一张')} title={t('下一张 (→)')} disabled={!canNext} onClick={onNext}>
            <span>{t('下一张')}</span><ChevronRight size={17} aria-hidden="true" />
          </button>
        </div>
        {onToggleDeleted && (
          <button type="button" className={`button ${restoring ? 'primary' : 'danger-button'}`}
            disabled={taskRunning || busy} onClick={() => onToggleDeleted(item)}
            title={taskRunning ? t('任务暂停或结束后可删除或恢复') : restoring ? t('恢复后可导出') : t('保留磁盘原文件，导出时自动跳过')}>
            <ActionIcon size={16} className={mutating ? 'spin' : undefined} aria-hidden="true" />
            {restoring ? t('恢复') : t('软删除')}
          </button>
        )}
      </footer>
      {confirmDiscard && (
        <Dialog title={t('放弃未保存的标注？')} onClose={() => setConfirmDiscard(false)}>
          <div className="dialog-actions">
            <button type="button" className="button secondary" onClick={() => setConfirmDiscard(false)}>{t('继续编辑')}</button>
            <button type="button" className="button danger-button" onClick={onClose}>{t('放弃修改')}</button>
          </div>
        </Dialog>
      )}
    </Dialog>
  )
}
