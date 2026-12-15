import { useState } from 'react'
import {
  ChevronLeft,
  ChevronRight,
  CircleCheck,
  FileImage,
  LayoutGrid,
  List,
  Pencil,
  LoaderCircle,
  RotateCcw,
  Search,
  Trash2,
  X,
} from 'lucide-react'
import { collectionPath, describeError, request } from './api'
import { basename, captionItemStatusLabels, Dialog, digits, formatDate, Notice, StatePanel } from './components'
import { CaptionLength, CaptionLengthFilter, CaptionTextCell } from './CaptionLength'
import CaptionThumbnail from './CaptionThumbnail'
import CaptionViewer from './CaptionViewer'
import { useCaptionItems } from './useCaptionItems'
import type { CaptionCollection, CaptionItem } from './tasks.types'

interface DeletionProps {
  item: CaptionItem
  taskRunning: boolean
  mutating: boolean
  onToggleDeleted: (item: CaptionItem) => void
}

interface CaptionFilesProps {
  collection: CaptionCollection
  refreshId: number
  onChanged: () => void
  onOpenViewer: () => void
  onEdit: () => void
  onDelete: () => void
}

type DeletedFilter = 'active' | 'deleted' | 'all'
type StatusFilter = CaptionItem['processing_status'] | 'all'

const pageSize = 36

const itemStatusLabels: Record<StatusFilter, string> = {
  all: '全部状态',
  ...captionItemStatusLabels,
}

function Pager({ page, total, onChange }: { page: number; total: number; onChange: (page: number) => void }) {
  const pages = Math.ceil(total / pageSize)
  if (pages <= 1) return null
  return (
    <nav className="pager" aria-label="标注项分页">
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

function DeletionButton({ item, taskRunning, mutating, onToggleDeleted }: DeletionProps) {
  const restoring = item.status === 'deleted'
  const Icon = restoring ? RotateCcw : Trash2
  const label = restoring ? '恢复' : '软删除'
  return (
    <button type="button" className={restoring ? 'icon-button' : 'icon-button danger-icon'}
      disabled={taskRunning || mutating} aria-label={`${label} ${item.rel_path}`}
      title={taskRunning ? '任务暂停或结束后可删除或恢复' : restoring ? '恢复标注' : '软删除，保留磁盘原文件'}
      onClick={() => onToggleDeleted(item)}>
      <Icon size={15} aria-hidden="true" />
    </button>
  )
}

function BatchDeleteDialog({ count, busy, onCancel, onConfirm }: {
  count: number
  busy: boolean
  onCancel: () => void
  onConfirm: () => void
}) {
  return (
    <Dialog title="批量软删除标注项" onClose={onCancel} busy={busy}>
      <div className="dialog-body delete-task-body">
        <p>软删除选中的 <strong>{digits.format(count)}</strong> 个标注项？</p>
        <p className="muted">
          原图和标注都会保留。导出训练集时会跳过这些标注，可在「已软删除」中恢复。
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

export default function CaptionFiles({ collection, refreshId, onChanged, onOpenViewer, onEdit, onDelete }: CaptionFilesProps) {
  const itemsPath = `${collectionPath(collection.id)}/caption-items`
  const [deletedFilter, setDeletedFilter] = useState<DeletedFilter>('active')
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all')
  const [searchInput, setSearchInput] = useState('')
  const [viewMode, setViewMode] = useState<'grid' | 'list'>('grid')
  const [actionError, setActionError] = useState('')
  const [feedback, setFeedback] = useState<{ message: string; undoIds: number[] } | null>(null)

  const [selectedIds, setSelectedIds] = useState(() => new Set<number>())
  const [mutatingIds, setMutatingIds] = useState(() => new Set<number>())
  const [batchBusy, setBatchBusy] = useState(false)
  const [confirmBatchDelete, setConfirmBatchDelete] = useState(false)
  const { page, setPage, data, error, refresh, viewer, setPreviewItemId, lengthFilter, hasTextFilter } = useCaptionItems({
    itemsPath, pageSize, refreshId: `${refreshId}:${collection.updated_at}:${collection.busy}:${collection.active_total}:${collection.deleted_total}`,
    processingStatus: statusFilter, deleted: deletedFilter, search: searchInput, onSaved: onChanged,
    onLoaded(items) {
      setSelectedIds((prev) => {
        if (prev.size === 0) return prev
        const visibleIds = new Set(items.map((item) => item.id))
        const next = new Set([...prev].filter((id) => visibleIds.has(id)))
        return next.size === prev.size ? prev : next
      })
    },
  })
  const previewItemId = viewer?.item.id

  function openViewer(item: CaptionItem) {
    onOpenViewer()
    setActionError('')
    setPreviewItemId(item.id)
  }

  const isRunning = collection.busy
  const items = data?.items || []
  const counts = data?.counts ?? collection

  const options = Object.keys(itemStatusLabels) as StatusFilter[]
  const allOnPageSelected = items.length > 0 && items.every((item) => selectedIds.has(item.id))
  const selectedItems = items.filter((item) => selectedIds.has(item.id))
  const selectedActiveIds = selectedItems.filter((item) => item.status === 'active').map((item) => item.id)
  const selectedDeletedIds = selectedItems.filter((item) => item.status === 'deleted').map((item) => item.id)

  function toggleSelect(itemId: number) {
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

  function changeDeletedFilter(next: DeletedFilter) {
    setDeletedFilter(next)
    setPage(0)
    setSelectedIds(new Set())
    setPreviewItemId(null)
  }

  function changeStatusFilter(next: StatusFilter) {
    setStatusFilter(next)
    setPage(0)
    setSelectedIds(new Set())
  }

  function advancePreviewAfterRemoval(removedId: number) {
    if (previewItemId !== removedId) return
    if (deletedFilter === 'all') return
    const idx = items.findIndex((it) => it.id === removedId)
    if (idx < 0) {
      setPreviewItemId(null)
      return
    }
    const nextItem = items[idx + 1] || items[idx - 1] || null
    setPreviewItemId((current) => current === removedId ? nextItem?.id ?? null : current)
  }

  async function toggleDeleted(item: CaptionItem) {
    if (isRunning || batchBusy || mutatingIds.has(item.id)) return
    const path = `${itemsPath}/${item.id}`
    const restoring = item.status === 'deleted'
    setActionError('')
    setMutatingIds((prev) => new Set(prev).add(item.id))
    try {
      if (restoring) await request(`${path}/restore`, { method: 'POST' })
      else await request(path, { method: 'DELETE' })
      advancePreviewAfterRemoval(item.id)
      setSelectedIds((prev) => {
        if (!prev.has(item.id)) return prev
        const next = new Set(prev)
        next.delete(item.id)
        return next
      })
      setFeedback({
        message: `已${restoring ? '恢复' : '软删除'}「${item.rel_path}」`,
        undoIds: restoring ? [] : [item.id],
      })
      refresh()
      onChanged()
    } catch (failure) {
      setActionError(describeError(failure, restoring ? '恢复标注项失败。' : '软删除标注项失败。'))
    } finally {
      setMutatingIds((prev) => {
        const next = new Set(prev)
        next.delete(item.id)
        return next
      })
    }
  }

  async function executeBatch(action: 'delete' | 'restore', targetIds: number[]) {
    if (isRunning || batchBusy || !targetIds.length) return
    const restoring = action === 'restore'
    setBatchBusy(true)
    setActionError('')
    try {
      const res = await request<{ affected: number }>(`${itemsPath}/batch-${action}`, {
        method: 'POST',
        body: { item_ids: targetIds },
      })
      setConfirmBatchDelete(false)
      setSelectedIds(new Set())
      if (previewItemId != null && targetIds.includes(previewItemId) && deletedFilter !== 'all') {
        setPreviewItemId(null)
      }
      setFeedback({
        message: `已${restoring ? '恢复' : '软删除'} ${digits.format(res.affected)} 个标注项`,
        undoIds: restoring ? [] : targetIds,
      })
      refresh()
      onChanged()
    } catch (failure) {
      setActionError(describeError(failure, restoring ? '批量恢复失败。' : '批量软删除失败。'))
    } finally {
      setBatchBusy(false)
    }
  }

  return (
    <section className="panel caption-files" aria-label="标注项列表">
      <header className="caption-file-heading">
        <div>
          <div className="caption-browser-title-row">
            <h2 title={collection.name}>{collection.name}</h2>
            {isRunning && <span className="status status-running"><i />任务进行中</span>}
            <button type="button" className="icon-button" aria-label="编辑标注集合" disabled={isRunning} onClick={onEdit}
              title={isRunning ? '任务结束后可编辑集合' : '编辑集合名称和描述'}><Pencil size={15} aria-hidden="true" /></button>
            <button type="button" className="icon-button danger-icon" aria-label="移入回收站" disabled={isRunning} onClick={onDelete}
              title={isRunning ? '任务结束后可移入回收站' : '将集合移入回收站'}><Trash2 size={15} aria-hidden="true" /></button>
          </div>
          <div className="caption-file-meta">
            {collection.description && <span title={collection.description}>{collection.description}</span>}
            <code title={collection.id}>{collection.id}</code>
          </div>
        </div>
        <label className="caption-search">
          <Search size={16} aria-hidden="true" />
          <input type="search" value={searchInput} onChange={(event) => setSearchInput(event.target.value)}
            placeholder="搜索文件名或标注内容" aria-label="搜索文件名或标注内容" />
        </label>
      </header>
      <div className="caption-browser-controls">
        <div className="filter-bar" role="group" aria-label="软删除状态筛选">
          <button
            type="button"
            className="filter"
            aria-pressed={deletedFilter === 'active'}
            onClick={() => changeDeletedFilter('active')}
          >
            正常 {digits.format(counts.active_total)}
          </button>
          <button
            type="button"
            className="filter"
            aria-pressed={deletedFilter === 'deleted'}
            onClick={() => changeDeletedFilter('deleted')}
          >
            已软删除 {digits.format(counts.deleted_total)}
          </button>
          <button
            type="button"
            className="filter"
            aria-pressed={deletedFilter === 'all'}
            onClick={() => changeDeletedFilter('all')}
          >
            全部 {digits.format(counts.active_total + counts.deleted_total)}
          </button>
        </div>

        <CaptionLengthFilter {...lengthFilter} onChange={range => {
          lengthFilter.onChange(range)
          setSelectedIds(new Set())
        }} />

        <div className="caption-browser-right-controls">
          <select
            className="caption-status-select"
            aria-label="按标注状态筛选"
            value={statusFilter}
            onChange={(event) => changeStatusFilter(event.target.value as StatusFilter)}
          >
            {options.map((value) => (
              <option key={value} value={value}>
                {itemStatusLabels[value]}{value !== 'all' && deletedFilter === 'active' && data && ` · ${digits.format(data.counts[value])}`}
              </option>
            ))}
          </select>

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

      {items.length > 0 && !error && (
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
                  onClick={() => executeBatch('restore', selectedDeletedIds)}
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
              {isRunning ? '任务暂停或结束后可删除或恢复' : `共 ${digits.format(data?.total ?? 0)} 项`}
            </span>
          )}
        </div>
      )}

      <div className="caption-browser-content">
        {actionError && <Notice>{actionError}</Notice>}

        {feedback && (
          <div className="task-retry-feedback caption-feedback-bar" role="status">
            <CircleCheck size={18} aria-hidden="true" />
            <span>{feedback.message}</span>
            <div className="caption-feedback-actions">
              {feedback.undoIds.length > 0 && !isRunning && (
                <button
                  type="button"
                  className="button secondary row-retry"
                  disabled={batchBusy}
                  onClick={() => executeBatch('restore', feedback.undoIds)}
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

        {error && (
          <div className="gallery-error">
            <Notice>{error}</Notice>
            <button className="button secondary" type="button" onClick={refresh}>重试</button>
          </div>
        )}

        {!data && !error && !lengthFilter.error && (
          <p className="inline-loading gallery-loading" role="status">
            <LoaderCircle className="spin" size={18} aria-hidden="true" />正在读取标注项…
          </p>
        )}

        {data && !error && (
          items.length === 0 ? (
            <StatePanel
              icon={FileImage}
              title={
                hasTextFilter || statusFilter !== 'all'
                  ? '当前筛选条件下没有标注项'
                  : deletedFilter === 'deleted'
                    ? '暂无已软删除的标注项'
                    : deletedFilter === 'active' && counts.deleted_total > 0
                      ? '当前没有正常标注项'
                      : '这个集合还没有标注项'
              }
              description={
                deletedFilter === 'active' && counts.deleted_total > 0 && !hasTextFilter && statusFilter === 'all'
                  ? '可在「已软删除」中恢复。'
                  : undefined
              }
            >
              {!counts.active_total && !counts.deleted_total && !hasTextFilter && statusFilter === 'all' && deletedFilter === 'active' && (
                <a className="button secondary" href="#/caption-tasks">前往标注任务</a>
              )}
            </StatePanel>
          ) : viewMode === 'grid' ? (
            <>
              <div className="caption-file-grid">
                {items.map((item) => {
                  const isDeleted = item.status === 'deleted'
                  const isSelected = selectedIds.has(item.id)
                  const busy = mutatingIds.has(item.id) || batchBusy
                  return (
                    <article
                      key={item.id}
                      className={`caption-file-card ${isDeleted ? 'is-soft-deleted' : ''} ${isSelected ? 'is-selected' : ''}`}
                    >
                      <button type="button" className="caption-file-open"
                        aria-label={`阅览标注项 ${item.rel_path}`} onClick={() => openViewer(item)}>
                        <span className="caption-file-media">
                          <CaptionThumbnail sha256={item.file_sha256} />
                          {isDeleted ? (
                            <span className="image-badge soft-deleted-badge">已软删除</span>
                          ) : item.processing_status !== 'succeeded' && (
                            <span className={`image-badge caption-status-badge-${item.processing_status}`}>
                              {itemStatusLabels[item.processing_status]}
                            </span>
                          )}
                        </span>
                        <span className="caption-file-body">
                          <strong title={item.rel_path}>{basename(item.rel_path)}</strong>
                          <CaptionLength text={item.caption} />
                          <span className={item.last_error ? 'caption-card-excerpt caption-error-text' : 'caption-card-excerpt'}>
                            {item.last_error || item.caption || '暂无标注内容'}
                          </span>
                        </span>
                      </button>
                      <label className="caption-card-check">
                        <input type="checkbox" aria-label={`选择 ${item.rel_path}`} checked={isSelected}
                          onChange={() => toggleSelect(item.id)} />
                      </label>
                      <DeletionButton item={item} taskRunning={isRunning} mutating={busy} onToggleDeleted={toggleDeleted} />
                    </article>
                  )
                })}
              </div>
              <Pager page={page} total={data.total} onChange={setPage} />
            </>
          ) : (
            <>
              <div className="table-scroll caption-list-scroll">
                <table className="task-table caption-detail-table">
                  <thead>
                    <tr>
                      <th className="caption-check-col"><span className="sr-only">选择</span></th>
                      <th>标注项</th>
                      <th>状态</th>
                      <th>标注内容 / 错误</th>
                      <th>更新时间</th>
                      <th style={{ textAlign: 'right' }}>操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {items.map((item) => {
                      const isDeleted = item.status === 'deleted'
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
                                className="caption-mini-thumb" aria-label={`阅览标注项 ${item.rel_path}`}
                                type="button"
                                onClick={() => openViewer(item)}
                              >
                                <CaptionThumbnail sha256={item.file_sha256} />
                              </button>
                              <code className="caption-rel-path" title={item.path}>{item.rel_path}</code>
                            </div>
                          </td>
                          <td>
                            <div className="caption-table-status">
                              <span className={`status status-${item.processing_status}`}>
                                <i />{itemStatusLabels[item.processing_status]}
                              </span>
                              {isDeleted && <span className="status status-failed"><i />已软删除</span>}
                            </div>
                          </td>
                          <CaptionTextCell item={item} />
                          <td>{formatDate(item.updated_at)}</td>
                          <td>
                            <div className="row-actions">
                              <button
                                className="button secondary row-retry"
                                type="button"
                                onClick={() => openViewer(item)}
                              >
                                详情
                              </button>
                              <DeletionButton item={item} taskRunning={isRunning} mutating={busy} onToggleDeleted={toggleDeleted} />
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

      {viewer && (
        <CaptionViewer
          {...viewer}
          actionError={actionError}
          taskRunning={isRunning}
          mutating={mutatingIds.has(viewer.item.id) || batchBusy}
          onPrev={() => { setActionError(''); viewer.onPrev() }}
          onNext={() => { setActionError(''); viewer.onNext() }}
          onToggleDeleted={toggleDeleted}
        />
      )}

      {confirmBatchDelete && (
        <BatchDeleteDialog
          count={selectedActiveIds.length}
          busy={batchBusy}
          onCancel={() => setConfirmBatchDelete(false)}
          onConfirm={() => executeBatch('delete', selectedActiveIds)}
        />
      )}
    </section>
  )
}
