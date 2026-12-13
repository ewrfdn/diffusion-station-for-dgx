import { useEffect, useState } from 'react'
import {
  ArrowRight,
  Check,
  ChevronLeft,
  ChevronRight,
  CircleCheck,
  Copy,
  Eye,
  FileImage,
  LayoutGrid,
  List,
  LoaderCircle,
  PackageCheck,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react'
import { describeError, request, taskPath } from './api.js'
import { basename, Dialog, digits, formatDate, Notice, StatePanel, Status } from './components.jsx'
import DatasetExportDialog from './DatasetExportDialog.jsx'

const pageSize = 36

const itemStatusLabels = {
  all: '全部状态',
  succeeded: '已完成',
  skipped: '已跳过',
  failed: '失败',
  pending: '等待中',
  running: '处理中',
}

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let idx = 0
  let val = Number(bytes)
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024
    idx += 1
  }
  return `${val.toFixed(val >= 100 || idx === 0 ? 0 : 1)} ${units[idx]}`
}

function Pager({ page, total, onChange }) {
  const pages = Math.ceil(total / pageSize)
  if (pages <= 1) return null
  return (
    <nav className="pager" aria-label="标注文件分页">
      <button className="button secondary" type="button" disabled={page <= 0} onClick={() => onChange(page - 1)}>
        <ChevronLeft size={16} aria-hidden="true" />上一页
      </button>
      <span>第 {page + 1} / {pages} 页（共 {digits.format(total)} 条）</span>
      <button className="button secondary" type="button" disabled={page + 1 >= pages} onClick={() => onChange(page + 1)}>
        下一页<ChevronRight size={16} aria-hidden="true" />
      </button>
    </nav>
  )
}

function CaptionFilePreview({
  taskId,
  item,
  index,
  totalOnPage,
  taskRunning,
  mutating,
  onPrev,
  onNext,
  onDelete,
  onRestore,
  onClose,
}) {
  const [detailState, setDetailState] = useState({ itemId: null, data: null, error: '' })
  const [copied, setCopied] = useState(false)
  const detail = detailState.itemId === item.id ? detailState.data : null
  const detailError = detailState.itemId === item.id ? detailState.error : ''
  const detailLoading = detailState.itemId !== item.id

  useEffect(() => {
    const controller = new AbortController()
    request(`${taskPath(taskId)}/caption-items/${item.id}`, { signal: controller.signal })
      .then((res) => {
        if (!controller.signal.aborted) {
          setDetailState({ itemId: item.id, data: res, error: '' })
        }
      })
      .catch((failure) => {
        if (!controller.signal.aborted) {
          setDetailState({ itemId: item.id, data: null, error: describeError(failure, '无法读取同名 JSON 详情。') })
        }
      })
    return () => controller.abort()
  }, [taskId, item.id])

  useEffect(() => {
    function handleKey(event) {
      if (event.target instanceof HTMLElement && ['INPUT', 'TEXTAREA', 'SELECT'].includes(event.target.tagName)) {
        return
      }
      if (event.key === 'ArrowLeft' && index > 0) {
        event.preventDefault()
        onPrev()
      } else if (event.key === 'ArrowRight' && index < totalOnPage - 1) {
        event.preventDefault()
        onNext()
      }
    }
    window.addEventListener('keydown', handleKey)
    return () => window.removeEventListener('keydown', handleKey)
  }, [index, totalOnPage, onPrev, onNext])

  async function copyCaption() {
    const text = item.caption || detail?.sidecar_json?.caption || ''
    if (!text) return
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch {
      // Clipboard API may be unavailable in non-HTTPS contexts
    }
  }

  const isDeleted = Boolean(item.deleted_at)
  const effectiveCaption = item.caption || (typeof detail?.sidecar_json?.caption === 'string' ? detail.sidecar_json.caption : '')

  return (
    <Dialog title={basename(item.rel_path)} onClose={onClose} className="preview-dialog caption-preview-dialog">
      <div className="preview-photo">
        <img src={item.image_url} alt={item.rel_path} />
      </div>
      <div className="dialog-body caption-preview-body">
        <div className="caption-preview-nav">
          <span className="muted">本页第 {index + 1} / {totalOnPage} 项（支持 ← / → 方向键切换）</span>
          <div className="caption-preview-nav-btns">
            <button className="button secondary row-retry" type="button" disabled={index <= 0} onClick={onPrev}>
              <ChevronLeft size={15} aria-hidden="true" />上一张
            </button>
            <button className="button secondary row-retry" type="button" disabled={index >= totalOnPage - 1} onClick={onNext}>
              下一张<ChevronRight size={15} aria-hidden="true" />
            </button>
          </div>
        </div>

        <section className="caption-preview-text-box">
          <div className="caption-preview-text-head">
            <h3>标注内容（Caption）</h3>
            {effectiveCaption && (
              <button className="button secondary row-retry" type="button" onClick={copyCaption}>
                {copied ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
                {copied ? '已复制' : '复制标注'}
              </button>
            )}
          </div>
          {effectiveCaption ? (
            <div className="caption-preview-fulltext">{effectiveCaption}</div>
          ) : item.last_error ? (
            <Notice>{item.last_error}</Notice>
          ) : (
            <p className="muted">暂无标注内容。</p>
          )}
        </section>

        <dl className="details-list">
          <dt>标注状态</dt>
          <dd className="caption-preview-status-row">
            <span className={`status status-${item.status === 'skipped' ? 'pending' : item.status}`}>
              <i />{itemStatusLabels[item.status] || item.status}
            </span>
            {isDeleted && (
              <span className="status status-failed">
                <i />已软删除（{formatDate(item.deleted_at)}）
              </span>
            )}
          </dd>
          <dt>相对路径</dt><dd><code>{item.rel_path}</code></dd>
          <dt>图片路径</dt><dd><code>{item.path}</code></dd>
          <dt>标注文件</dt><dd><code>{item.sidecar_path}</code></dd>
          <dt>尝试次数</dt><dd>{item.attempts} 次</dd>
          <dt>更新时间</dt><dd>{formatDate(item.updated_at)}</dd>
        </dl>

        <section className="caption-section">
          <h3>磁盘同名 JSON 文件内容</h3>
          {detailLoading ? (
            <p className="inline-loading compact"><LoaderCircle size={15} className="spin" aria-hidden="true" />正在读取同名 .json…</p>
          ) : detailError ? (
            <Notice>{detailError}</Notice>
          ) : detail?.sidecar_error ? (
            <Notice>{detail.sidecar_error}</Notice>
          ) : detail?.sidecar_exists && detail.sidecar_json ? (
            <pre className="prompt-preview caption-prompt-snapshot">{JSON.stringify(detail.sidecar_json, null, 2)}</pre>
          ) : (
            <p className="muted">磁盘上未找到同名 .json 标注文件。</p>
          )}
        </section>
      </div>
      <div className="dialog-actions">
        <button className="button secondary" type="button" onClick={onClose}>关闭</button>
        {isDeleted ? (
          <button
            className="button primary"
            type="button"
            disabled={taskRunning || mutating}
            onClick={() => onRestore(item)}
          >
            <RotateCcw size={16} aria-hidden="true" />恢复该标注文件
          </button>
        ) : (
          <button
            className="button danger-button"
            type="button"
            disabled={taskRunning || mutating}
            title={taskRunning ? '任务处理结束后可软删除' : '仅在数据库软删除，不改动磁盘文件'}
            onClick={() => onDelete(item)}
          >
            <Trash2 size={16} aria-hidden="true" />软删除（仅 DB）
          </button>
        )}
      </div>
    </Dialog>
  )
}

function BatchDeleteDialog({ count, busy, onCancel, onConfirm }) {
  return (
    <Dialog title="批量软删除标注文件" onClose={onCancel} busy={busy}>
      <div className="dialog-body delete-task-body">
        <p>确认将已选中的 <strong>{digits.format(count)}</strong> 个标注文件标记为软删除？</p>
        <p className="muted">
          删除操作仅在数据库（<code>caption_items</code>）层面进行软删除，不会删除磁盘上的原始图片和同名 <code>.json</code> 文件；导出训练文件时将自动过滤已软删除文件，也可随时在「已软删除」页签恢复。
        </p>
      </div>
      <div className="dialog-actions">
        <button className="button secondary" type="button" disabled={busy} onClick={onCancel}>取消</button>
        <button className="button danger-button" type="button" disabled={busy} onClick={onConfirm}>
          {busy ? '正在处理…' : `确认软删除（${digits.format(count)}）`}
        </button>
      </div>
    </Dialog>
  )
}

function TaskCaptionFiles({ task, allCaptionTasks, onTaskChanged }) {
  const [deletedFilter, setDeletedFilter] = useState('active')
  const [statusFilter, setStatusFilter] = useState('all')
  const [searchInput, setSearchInput] = useState('')
  const [appliedQuery, setAppliedQuery] = useState('')
  const [viewMode, setViewMode] = useState('grid')
  const [page, setPage] = useState(0)
  const [reloadTick, setReloadTick] = useState(0)

  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [actionError, setActionError] = useState('')
  const [feedback, setFeedback] = useState(null)
  const [exportResult, setExportResult] = useState(null)

  const [selectedIds, setSelectedIds] = useState(() => new Set())
  const [mutatingIds, setMutatingIds] = useState(() => new Set())
  const [batchBusy, setBatchBusy] = useState(false)
  const [confirmBatchDelete, setConfirmBatchDelete] = useState(false)
  const [previewItemId, setPreviewItemId] = useState(null)
  const [showExport, setShowExport] = useState(false)

  const isRunning = task.status === 'running'
  const canExport = !task.deletion_pending && task.status !== 'pending' && task.status !== 'running'
  const templateName = task.params?.snapshot?.template_name || ''

  // Debounce search input
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setAppliedQuery((prev) => {
        if (prev !== searchInput.trim()) {
          setPage(0)
          return searchInput.trim()
        }
        return prev
      })
    }, 300)
    return () => window.clearTimeout(timer)
  }, [searchInput])

  // Fetch paginated caption items
  useEffect(() => {
    const controller = new AbortController()
    const query = new URLSearchParams({
      deleted: deletedFilter,
      offset: String(page * pageSize),
      limit: String(pageSize),
    })
    if (statusFilter !== 'all') query.set('status', statusFilter)
    if (appliedQuery) query.set('q', appliedQuery)

    request(`${taskPath(task.id)}/caption-items?${query}`, { signal: controller.signal })
      .then((res) => {
        if (controller.signal.aborted) return
        if (page > 0 && res.items.length === 0 && res.total > 0) {
          setPage(Math.max(0, Math.ceil(res.total / pageSize) - 1))
          return
        }
        setData(res)
        setError('')
        setSelectedIds((prev) => {
          if (prev.size === 0) return prev
          const visibleIds = new Set(res.items.map((item) => item.id))
          const next = new Set([...prev].filter((id) => visibleIds.has(id)))
          return next.size === prev.size ? prev : next
        })
      })
      .catch((failure) => {
        if (!controller.signal.aborted) {
          setError(describeError(failure, '无法读取标注文件列表，请重试。'))
        }
      })
    return () => controller.abort()
  }, [task.id, deletedFilter, statusFilter, appliedQuery, page, reloadTick])

  const items = data?.items || []
  const counts = data?.counts || {
    active_total: task.summary?.images_total ?? 0,
    deleted_total: task.summary?.deleted ?? 0,
    succeeded: task.summary?.succeeded ?? 0,
    skipped: task.summary?.skipped ?? 0,
    failed: task.summary?.failed ?? 0,
    pending: task.summary?.pending ?? 0,
    running: task.summary?.running ?? 0,
  }

  const previewIndex = previewItemId != null ? items.findIndex((item) => item.id === previewItemId) : -1
  const previewItem = previewIndex >= 0 ? items[previewIndex] : null

  const allOnPageSelected = items.length > 0 && items.every((item) => selectedIds.has(item.id))
  const selectedItems = items.filter((item) => selectedIds.has(item.id))
  const selectedActiveIds = selectedItems.filter((item) => !item.deleted_at).map((item) => item.id)
  const selectedDeletedIds = selectedItems.filter((item) => Boolean(item.deleted_at)).map((item) => item.id)

  function toggleSelect(itemId) {
    setSelectedIds((prev) => {
      const next = new Set(prev)
      if (next.has(itemId)) next.delete(itemId)
      else next.add(itemId)
      return next
    })
  }

  function toggleSelectAllOnPage() {
    if (allOnPageSelected) {
      setSelectedIds(new Set())
    } else {
      setSelectedIds(new Set(items.map((item) => item.id)))
    }
  }

  function changeDeletedFilter(next) {
    setDeletedFilter(next)
    setPage(0)
    setSelectedIds(new Set())
    setPreviewItemId(null)
  }

  function changeStatusFilter(next) {
    setStatusFilter(next)
    setPage(0)
    setSelectedIds(new Set())
  }

  function advancePreviewAfterRemoval(removedId) {
    if (previewItemId !== removedId) return
    if (deletedFilter === 'all') return
    const idx = items.findIndex((it) => it.id === removedId)
    if (idx < 0) {
      setPreviewItemId(null)
      return
    }
    const nextItem = items[idx + 1] || items[idx - 1] || null
    setPreviewItemId(nextItem ? nextItem.id : null)
  }

  async function softDeleteOne(item) {
    if (isRunning || mutatingIds.has(item.id)) return
    setActionError('')
    setMutatingIds((prev) => new Set(prev).add(item.id))
    try {
      await request(`${taskPath(task.id)}/caption-items/${item.id}`, { method: 'DELETE' })
      advancePreviewAfterRemoval(item.id)
      setSelectedIds((prev) => {
        if (!prev.has(item.id)) return prev
        const next = new Set(prev)
        next.delete(item.id)
        return next
      })
      setFeedback({
        kind: 'deleted',
        message: `已软删除「${item.rel_path}」（仅数据库标记，未改动磁盘原文件，导出训练文件时将自动过滤）。`,
        undoIds: [item.id],
      })
      setReloadTick((n) => n + 1)
      onTaskChanged?.()
    } catch (failure) {
      setActionError(describeError(failure, '软删除标注文件失败，请重试。'))
    } finally {
      setMutatingIds((prev) => {
        const next = new Set(prev)
        next.delete(item.id)
        return next
      })
    }
  }

  async function restoreOne(item) {
    if (isRunning || mutatingIds.has(item.id)) return
    setActionError('')
    setMutatingIds((prev) => new Set(prev).add(item.id))
    try {
      await request(`${taskPath(task.id)}/caption-items/${item.id}/restore`, { method: 'POST' })
      advancePreviewAfterRemoval(item.id)
      setSelectedIds((prev) => {
        if (!prev.has(item.id)) return prev
        const next = new Set(prev)
        next.delete(item.id)
        return next
      })
      setFeedback({
        kind: 'restored',
        message: `已恢复标注文件「${item.rel_path}」，导出训练文件时将重新纳入候选。`,
        undoIds: [],
      })
      setReloadTick((n) => n + 1)
      onTaskChanged?.()
    } catch (failure) {
      setActionError(describeError(failure, '恢复标注文件失败，请重试。'))
    } finally {
      setMutatingIds((prev) => {
        const next = new Set(prev)
        next.delete(item.id)
        return next
      })
    }
  }

  async function executeBatchDelete() {
    if (isRunning || batchBusy || !selectedActiveIds.length) return
    setBatchBusy(true)
    setActionError('')
    const targetIds = [...selectedActiveIds]
    try {
      const res = await request(`${taskPath(task.id)}/caption-items/batch-delete`, {
        method: 'POST',
        body: { item_ids: targetIds },
      })
      setConfirmBatchDelete(false)
      setSelectedIds(new Set())
      if (previewItemId != null && targetIds.includes(previewItemId) && deletedFilter !== 'all') {
        setPreviewItemId(null)
      }
      setFeedback({
        kind: 'deleted',
        message: `已批量软删除 ${digits.format(res.affected)} 个标注文件（仅数据库标记，未改动磁盘原文件）。`,
        undoIds: targetIds,
      })
      setReloadTick((n) => n + 1)
      onTaskChanged?.()
    } catch (failure) {
      setActionError(describeError(failure, '批量软删除失败，请重试。'))
    } finally {
      setBatchBusy(false)
    }
  }

  async function executeBatchRestore(ids) {
    const targetIds = ids || selectedDeletedIds
    if (isRunning || batchBusy || !targetIds.length) return
    setBatchBusy(true)
    setActionError('')
    try {
      const res = await request(`${taskPath(task.id)}/caption-items/batch-restore`, {
        method: 'POST',
        body: { item_ids: targetIds },
      })
      setSelectedIds(new Set())
      setFeedback({
        kind: 'restored',
        message: `已恢复 ${digits.format(res.affected)} 个标注文件。`,
        undoIds: [],
      })
      setReloadTick((n) => n + 1)
      onTaskChanged?.()
    } catch (failure) {
      setActionError(describeError(failure, '恢复标注文件失败，请重试。'))
    } finally {
      setBatchBusy(false)
    }
  }

  const exportableTasks = allCaptionTasks.filter(
    (t) => !t.deletion_pending && t.status !== 'pending' && t.status !== 'running',
  )

  return (
    <section className="panel gallery-panel" aria-label="标注文件列表">
      <div className="gallery-toolbar">
        <div className="gallery-location">
          <span className="task-type-icon caption-icon"><Sparkles size={20} aria-hidden="true" /></span>
          <div>
            <div className="caption-browser-title-row">
              <strong>{basename(task.input_dir)}</strong>
              <Status status={task.deletion_pending ? 'deletion_pending' : task.status} />
              {templateName && <span className="task-kind-pill">{templateName}</span>}
            </div>
            <code title={task.input_dir}>{task.input_dir}</code>
          </div>
        </div>
        <div className="caption-browser-toolbar-actions">
          <button
            className="button secondary"
            type="button"
            onClick={() => setReloadTick((n) => n + 1)}
            aria-label="刷新标注文件"
          >
            <RefreshCw size={16} aria-hidden="true" />刷新
          </button>
          <button
            className="button primary"
            type="button"
            disabled={!canExport}
            title={canExport ? '结合数据库软删除记录过滤后打包为训练文件' : '任务结束后可导出训练文件'}
            onClick={() => { setExportResult(null); setShowExport(true) }}
          >
            <PackageCheck size={17} aria-hidden="true" />导出训练文件
          </button>
        </div>
      </div>

      <div className="gallery-dedup-summary">
        <span>正常文件 <strong>{digits.format(counts.active_total)}</strong></span>
        <span>已完成 <strong>{digits.format(counts.succeeded)}</strong></span>
        {counts.skipped > 0 && <span>已跳过 <strong>{digits.format(counts.skipped)}</strong></span>}
        {counts.failed > 0 && <span>失败 <strong className="caption-stat-danger">{digits.format(counts.failed)}</strong></span>}
        <span>
          已软删除{' '}
          <strong className={counts.deleted_total > 0 ? 'caption-stat-danger' : ''}>
            {digits.format(counts.deleted_total)}
          </strong>
        </span>
        <span className="caption-db-hint">删除仅作用于数据库，磁盘原图与 .json 保持不变</span>
      </div>

      <div className="caption-browser-controls">
        <div className="filter-bar" role="group" aria-label="软删除状态筛选">
          <button
            type="button"
            className="filter"
            aria-pressed={deletedFilter === 'active'}
            onClick={() => changeDeletedFilter('active')}
          >
            正常文件（{digits.format(counts.active_total)}）
          </button>
          <button
            type="button"
            className="filter"
            aria-pressed={deletedFilter === 'deleted'}
            onClick={() => changeDeletedFilter('deleted')}
          >
            已软删除（{digits.format(counts.deleted_total)}）
          </button>
          <button
            type="button"
            className="filter"
            aria-pressed={deletedFilter === 'all'}
            onClick={() => changeDeletedFilter('all')}
          >
            全部（{digits.format(counts.active_total + counts.deleted_total)}）
          </button>
        </div>

        <div className="caption-browser-right-controls">
          <select
            className="caption-status-select"
            aria-label="按标注状态筛选"
            value={statusFilter}
            onChange={(event) => changeStatusFilter(event.target.value)}
          >
            {Object.entries(itemStatusLabels).map(([value, label]) => (
              <option key={value} value={value}>{label}</option>
            ))}
          </select>

          <div className="caption-search-box">
            <Search size={15} className="caption-search-icon" aria-hidden="true" />
            <input
              type="search"
              value={searchInput}
              onChange={(event) => setSearchInput(event.target.value)}
              placeholder="搜索文件名或标注内容…"
              aria-label="搜索文件名或标注内容"
            />
            {searchInput && (
              <button
                type="button"
                className="icon-button caption-search-clear"
                aria-label="清空搜索"
                onClick={() => { setSearchInput(''); setAppliedQuery(''); setPage(0) }}
              >
                <X size={14} aria-hidden="true" />
              </button>
            )}
          </div>

          <div className="caption-view-toggle" role="group" aria-label="切换视图">
            <button
              type="button"
              className="icon-button"
              aria-pressed={viewMode === 'grid'}
              aria-label="卡片视图"
              title="卡片视图"
              onClick={() => setViewMode('grid')}
            >
              <LayoutGrid size={16} aria-hidden="true" />
            </button>
            <button
              type="button"
              className="icon-button"
              aria-pressed={viewMode === 'list'}
              aria-label="列表视图"
              title="列表视图"
              onClick={() => setViewMode('list')}
            >
              <List size={16} aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>

      {items.length > 0 && (
        <div className="caption-batch-bar">
          <label className="checkbox-label caption-select-all">
            <input
              type="checkbox"
              checked={allOnPageSelected}
              onChange={toggleSelectAllOnPage}
            />
            <span>全选本页（{digits.format(items.length)}）</span>
          </label>
          {selectedIds.size > 0 ? (
            <div className="caption-batch-actions">
              <span className="muted">已选 {digits.format(selectedIds.size)} 项</span>
              {selectedActiveIds.length > 0 && (
                <button
                  type="button"
                  className="button danger-button row-retry"
                  disabled={isRunning || batchBusy}
                  onClick={() => setConfirmBatchDelete(true)}
                >
                  <Trash2 size={15} aria-hidden="true" />批量软删除（{digits.format(selectedActiveIds.length)}）
                </button>
              )}
              {selectedDeletedIds.length > 0 && (
                <button
                  type="button"
                  className="button secondary row-retry"
                  disabled={isRunning || batchBusy}
                  onClick={() => executeBatchRestore(selectedDeletedIds)}
                >
                  <RotateCcw size={15} aria-hidden="true" />批量恢复（{digits.format(selectedDeletedIds.length)}）
                </button>
              )}
              <button
                type="button"
                className="button subtle row-retry"
                disabled={batchBusy}
                onClick={() => setSelectedIds(new Set())}
              >
                取消选择
              </button>
            </div>
          ) : (
            <span className="muted caption-batch-tip">
              {isRunning ? '任务运行中，请等待结束后再执行软删除或恢复操作。' : `当前筛选共 ${digits.format(data?.total ?? 0)} 个标注文件`}
            </span>
          )}
        </div>
      )}

      <div className="gallery-content caption-browser-content">
        {actionError && <Notice>{actionError}</Notice>}

        {feedback && (
          <div className="task-retry-feedback caption-feedback-bar" role="status">
            <CircleCheck size={18} aria-hidden="true" />
            <span>{feedback.message}</span>
            <div className="caption-feedback-actions">
              {feedback.undoIds?.length > 0 && !isRunning && (
                <button
                  type="button"
                  className="button secondary row-retry"
                  disabled={batchBusy}
                  onClick={() => executeBatchRestore(feedback.undoIds)}
                >
                  <RotateCcw size={14} aria-hidden="true" />撤销删除
                </button>
              )}
              <button
                type="button"
                className="icon-button"
                aria-label="关闭提示"
                onClick={() => setFeedback(null)}
              >
                <X size={15} aria-hidden="true" />
              </button>
            </div>
          </div>
        )}

        {exportResult && (
          <div className="task-retry-feedback caption-feedback-bar" role="status">
            <PackageCheck size={18} aria-hidden="true" />
            <span>
              训练文件已打包导出：<strong>{exportResult.display_name}</strong>（有效样本 {digits.format(exportResult.sample_count)} 张，
              {exportResult.shard_count} 个 .tar 分片，共 {formatBytes(exportResult.total_bytes)}，目录 <code>{exportResult.mount_dir}</code>）。
            </span>
            <div className="caption-feedback-actions">
              <a className="text-link" href="#/training">
                前往训练中心<ArrowRight size={14} aria-hidden="true" />
              </a>
              <button
                type="button"
                className="icon-button"
                aria-label="关闭提示"
                onClick={() => setExportResult(null)}
              >
                <X size={15} aria-hidden="true" />
              </button>
            </div>
          </div>
        )}

        {error && (
          <div className="gallery-error">
            <Notice>{error}</Notice>
            <button className="button secondary" type="button" onClick={() => setReloadTick((n) => n + 1)}>重试</button>
          </div>
        )}

        {!data && !error && (
          <p className="inline-loading gallery-loading" role="status">
            <LoaderCircle className="spin" size={18} aria-hidden="true" />正在读取标注文件…
          </p>
        )}

        {data && !error && (
          items.length === 0 ? (
            <StatePanel
              icon={FileImage}
              title={
                deletedFilter === 'deleted'
                  ? '暂无已软删除的标注文件'
                  : appliedQuery || statusFilter !== 'all'
                    ? '当前筛选条件下没有标注文件'
                    : deletedFilter === 'active' && counts.deleted_total > 0
                      ? '当前没有正常标注文件'
                      : '该标注任务还没有标注文件'
              }
              description={
                deletedFilter === 'deleted'
                  ? '在「正常文件」中点击软删除的文件会出现在这里，且不会改动磁盘原文件。'
                  : deletedFilter === 'active' && counts.deleted_total > 0 && !appliedQuery && statusFilter === 'all'
                    ? `该任务全部 ${digits.format(counts.deleted_total)} 个标注文件均已软删除，可切换到「已软删除」页签查看或恢复。`
                    : undefined
              }
            />
          ) : viewMode === 'grid' ? (
            <>
              <div className="caption-file-grid">
                {items.map((item) => {
                  const isDeleted = Boolean(item.deleted_at)
                  const isSelected = selectedIds.has(item.id)
                  const busy = mutatingIds.has(item.id) || batchBusy
                  return (
                    <article
                      key={item.id}
                      className={`caption-file-card ${isDeleted ? 'is-soft-deleted' : ''} ${isSelected ? 'is-selected' : ''}`}
                    >
                      <div className="caption-file-media">
                        <button
                          type="button"
                          className="image-thumb caption-file-thumb-btn"
                          aria-label={`阅览标注文件 ${item.rel_path}`}
                          onClick={() => setPreviewItemId(item.id)}
                        >
                          <img src={item.image_url} alt={item.rel_path} loading="lazy" decoding="async" />
                        </button>
                        <label
                          className="caption-card-check"
                          aria-label={`选择 ${item.rel_path}`}
                        >
                          <input
                            type="checkbox"
                            checked={isSelected}
                            onChange={() => toggleSelect(item.id)}
                          />
                        </label>
                        {isDeleted ? (
                          <span className="image-badge soft-deleted-badge">已软删除</span>
                        ) : (
                          <span className={`image-badge caption-status-badge-${item.status}`}>
                            {itemStatusLabels[item.status] || item.status}
                          </span>
                        )}
                      </div>

                      <div className="caption-file-body" onClick={() => setPreviewItemId(item.id)}>
                        <div className="caption-file-name-row">
                          <strong title={item.rel_path}>{basename(item.rel_path)}</strong>
                          <span className="caption-sidecar-tag" title={item.sidecar_path}>.json</span>
                        </div>
                        {item.rel_path !== basename(item.rel_path) && (
                          <code className="caption-file-subpath" title={item.rel_path}>{item.rel_path}</code>
                        )}
                        {item.caption ? (
                          <p className="caption-card-excerpt" title={item.caption}>{item.caption}</p>
                        ) : item.last_error ? (
                          <p className="caption-error-text">{item.last_error}</p>
                        ) : (
                          <p className="muted caption-card-empty">暂无标注内容</p>
                        )}
                      </div>

                      <div className="caption-file-footer">
                        <button
                          type="button"
                          className="button secondary row-retry"
                          onClick={() => setPreviewItemId(item.id)}
                        >
                          <Eye size={14} aria-hidden="true" />详情
                        </button>
                        {isDeleted ? (
                          <button
                            type="button"
                            className="button secondary row-retry caption-restore-btn"
                            disabled={isRunning || busy}
                            onClick={() => restoreOne(item)}
                          >
                            <RotateCcw size={14} aria-hidden="true" />恢复
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="button danger-button row-retry"
                            disabled={isRunning || busy}
                            title={isRunning ? '任务处理结束后可软删除' : '仅数据库软删除，不删除磁盘原文件'}
                            onClick={() => softDeleteOne(item)}
                          >
                            <Trash2 size={14} aria-hidden="true" />删除
                          </button>
                        )}
                      </div>
                    </article>
                  )
                })}
              </div>
              <Pager page={page} total={data.total} onChange={setPage} />
            </>
          ) : (
            <>
              <div className="table-scroll">
                <table className="task-table caption-detail-table">
                  <thead>
                    <tr>
                      <th className="caption-check-col"><span className="sr-only">选择</span></th>
                      <th>标注文件</th>
                      <th>状态</th>
                      <th>标注内容 / 错误</th>
                      <th>更新时间</th>
                      <th style={{ textAlign: 'right' }}>操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {items.map((item) => {
                      const isDeleted = Boolean(item.deleted_at)
                      const isSelected = selectedIds.has(item.id)
                      const busy = mutatingIds.has(item.id) || batchBusy
                      return (
                        <tr key={item.id} className={isDeleted ? 'caption-row-soft-deleted' : ''}>
                          <td className="caption-check-col">
                            <input
                              type="checkbox"
                              checked={isSelected}
                              aria-label={`选择 ${item.rel_path}`}
                              onChange={() => toggleSelect(item.id)}
                            />
                          </td>
                          <td>
                            <div className="caption-item-cell">
                              <button
                                className="caption-mini-thumb"
                                type="button"
                                onClick={() => setPreviewItemId(item.id)}
                              >
                                <img src={item.image_url} alt={item.rel_path} loading="lazy" />
                              </button>
                              <code className="caption-rel-path" title={item.path}>{item.rel_path}</code>
                            </div>
                          </td>
                          <td>
                            <div className="caption-table-status">
                              <span className={`status status-${item.status === 'skipped' ? 'pending' : item.status}`}>
                                <i />{itemStatusLabels[item.status] || item.status}
                              </span>
                              {isDeleted && <span className="status status-failed"><i />已软删除</span>}
                            </div>
                          </td>
                          <td className="caption-text-cell">
                            {item.caption ? (
                              <div className="caption-excerpt" title={item.caption}>{item.caption}</div>
                            ) : item.last_error ? (
                              <span className="caption-error-text">{item.last_error}</span>
                            ) : '—'}
                          </td>
                          <td>{formatDate(item.updated_at)}</td>
                          <td>
                            <div className="row-actions">
                              <button
                                className="button secondary row-retry"
                                type="button"
                                onClick={() => setPreviewItemId(item.id)}
                              >
                                详情
                              </button>
                              {isDeleted ? (
                                <button
                                  className="button secondary row-retry caption-restore-btn"
                                  type="button"
                                  disabled={isRunning || busy}
                                  onClick={() => restoreOne(item)}
                                >
                                  <RotateCcw size={14} aria-hidden="true" />恢复
                                </button>
                              ) : (
                                <button
                                  className="button danger-button row-retry"
                                  type="button"
                                  disabled={isRunning || busy}
                                  onClick={() => softDeleteOne(item)}
                                >
                                  <Trash2 size={14} aria-hidden="true" />删除
                                </button>
                              )}
                            </div>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
              <Pager page={page} total={data.total} onChange={setPage} />
            </>
          )
        )}
      </div>

      {previewItem && (
        <CaptionFilePreview
          taskId={task.id}
          item={previewItem}
          index={previewIndex}
          totalOnPage={items.length}
          taskRunning={isRunning}
          mutating={mutatingIds.has(previewItem.id) || batchBusy}
          onPrev={() => previewIndex > 0 && setPreviewItemId(items[previewIndex - 1].id)}
          onNext={() => previewIndex < items.length - 1 && setPreviewItemId(items[previewIndex + 1].id)}
          onDelete={softDeleteOne}
          onRestore={restoreOne}
          onClose={() => setPreviewItemId(null)}
        />
      )}

      {confirmBatchDelete && (
        <BatchDeleteDialog
          count={selectedActiveIds.length}
          busy={batchBusy}
          onCancel={() => setConfirmBatchDelete(false)}
          onConfirm={executeBatchDelete}
        />
      )}

      {showExport && (
        <DatasetExportDialog
          captionTasks={exportableTasks}
          initialTaskIds={[task.id]}
          initialDisplayName={`${basename(task.input_dir)}_dataset`}
          onClose={() => setShowExport(false)}
          onExported={(exported) => {
            setShowExport(false)
            setExportResult(exported)
          }}
        />
      )}
    </section>
  )
}

export default function CaptionGallery({ tasks, routeId }) {
  const captionTasks = (tasks.items || []).filter(
    (task) => task.task_type === 'image_caption' && !task.deletion_pending,
  )
  const current = routeId ? captionTasks.find((task) => task.id === routeId) : captionTasks[0]

  return (
    <>
      <header className="page-heading">
        <div>
          <h1>标注文件阅览</h1>
          <p>按标注任务浏览图片与标注内容，支持仅在数据库层软删除标注文件，导出训练文件时自动过滤。</p>
        </div>
        {captionTasks.length > 0 && (
          <label className="gallery-select">
            <span>标注任务</span>
            <select
              value={current?.id || ''}
              onChange={(event) => {
                window.location.hash = `/captions/${encodeURIComponent(event.target.value)}`
              }}
            >
              {!current && <option value="" disabled>选择标注任务</option>}
              {captionTasks.map((task) => {
                const tpl = task.params?.snapshot?.template_name
                const deletedCount = task.summary?.deleted ?? 0
                return (
                  <option value={task.id} key={task.id}>
                    {basename(task.input_dir)}
                    {tpl ? ` · ${tpl}` : ''}
                    {deletedCount > 0 ? ` (软删 ${deletedCount})` : ''}
                    {` · ${formatDate(task.created_at)} · ${task.id.slice(0, 8)}`}
                  </option>
                )
              })}
            </select>
          </label>
        )}
      </header>

      {tasks.error && <Notice>{tasks.error}</Notice>}

      {current ? (
        <TaskCaptionFiles
          key={current.id}
          task={current}
          allCaptionTasks={captionTasks}
          onTaskChanged={tasks.refresh}
        />
      ) : (
        <div className="panel">
          {!tasks.items && !tasks.error ? (
            <p className="inline-loading gallery-loading" role="status">
              <LoaderCircle className="spin" size={18} aria-hidden="true" />正在读取标注任务…
            </p>
          ) : (
            <StatePanel
              icon={FileImage}
              title={routeId ? '未找到对应的标注任务' : '还没有图片标注任务'}
              description="在任务列表中新建并运行图片标注任务后，可在此按任务阅览和筛选标注文件。"
            >
              <a className="button secondary" href="#/tasks">查看任务列表</a>
            </StatePanel>
          )}
        </div>
      )}
    </>
  )
}
