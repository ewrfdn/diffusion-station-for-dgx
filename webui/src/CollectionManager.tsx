import { useState } from 'react'
import {
  CheckCircle2, Eye, FolderPlus, Folders, LoaderCircle, Pencil, RefreshCw, RotateCcw, Search, Trash2, X,
} from 'lucide-react'
import CollectionDialog, { type CollectionAction, useCollections } from './CollectionDialog'
import { digits, formatDate, Notice, StatePanel } from './components'
import { collectionRows, collectionUrl } from './datasetSources'
import type { CaptionCollection } from './tasks.types'
import './collection-manager.css'

interface CollectionTableProps {
  items: CaptionCollection[]
  onAction: (action: CollectionAction) => void
}

export function CollectionTable({ items, onAction }: CollectionTableProps) {
  return (
    <div className="table-scroll">
      <table className="task-table collection-table" aria-label="标注集合列表">
        <thead>
          <tr><th>集合名称 / ID</th><th>描述</th><th>标注数</th><th>创建时间</th><th>操作</th></tr>
        </thead>
        <tbody>
          {items.map(item => {
            const hint = item.busy ? '请先暂停或结束集合中的标注任务' : undefined
            return (
              <tr key={item.id}>
                <td>
                  <strong>{item.name}</strong>
                  <code>{item.id}</code>
                  {item.busy && <span className="status status-running" title={hint}><i />任务进行中</span>}
                </td>
                <td><p className="collection-description">{item.description || '—'}</p></td>
                <td>
                  <span className="sr-only">正常标注</span><strong>{digits.format(item.active_total)}</strong>
                  {item.deleted_total > 0 && <small>已删除 {digits.format(item.deleted_total)} 条</small>}
                </td>
                <td><time dateTime={item.created_at}>{formatDate(item.created_at)}</time></td>
                <td>
                  <div className="row-actions">
                    {item.status === 'deleted' ? (
                      <button type="button" className="button secondary row-retry" disabled={item.busy} title={hint}
                        aria-label={`恢复集合 ${item.name}`} onClick={() => onAction({ type: 'restore', collection: item })}>
                        <RotateCcw size={15} aria-hidden="true" />恢复
                      </button>
                    ) : (
                      <>
                        <a className="button subtle row-retry" href={collectionUrl(item.id)} aria-label={`阅览集合 ${item.name}`}>
                          <Eye size={15} aria-hidden="true" />阅览
                        </a>
                        <button type="button" className="button subtle row-retry" title={hint} disabled={item.busy}
                          aria-label={`编辑集合 ${item.name}`} onClick={() => onAction({ type: 'edit', collection: item })}>
                          <Pencil size={15} aria-hidden="true" />编辑
                        </button>
                        <button type="button" className="button subtle row-retry collection-delete" title={hint || '移入回收站'} disabled={item.busy}
                          aria-label={`删除集合 ${item.name}`} onClick={() => onAction({ type: 'delete', collection: item })}>
                          <Trash2 size={15} aria-hidden="true" />删除
                        </button>
                      </>
                    )}
                  </div>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

export default function CollectionManager() {
  const { items, error, refresh } = useCollections()
  const [trash, setTrash] = useState(false)
  const [query, setQuery] = useState('')
  const [action, setAction] = useState<CollectionAction | null>(null)
  const [feedback, setFeedback] = useState('')
  const rows = collectionRows(items ?? [], trash ? 'deleted' : 'active', query)
  const deleted = items?.filter(item => item.status === 'deleted').length ?? 0

  function showTrash(value: boolean) {
    setTrash(value)
    setQuery('')
    setFeedback('')
  }

  function saved(item: CaptionCollection) {
    if (!action) return
    refresh(item)
    setAction(null)
    if (action.type !== 'delete') showTrash(false)
    const name = `「${item.name}」`
    setFeedback({
      create: `已创建集合${name}`,
      edit: `已更新集合${name}`,
      delete: `已将集合${name}移入回收站，可随时恢复。`,
      restore: `已恢复集合${name}`,
    }[action.type])
  }

  return (
    <>
      <header className="page-heading collection-manager-heading">
        <h1>标注集合管理</h1>
        <div className="task-heading-actions">
          <button type="button" className="button secondary" aria-label="刷新标注集合" onClick={() => refresh()}>
            <RefreshCw size={16} aria-hidden="true" /><span>刷新</span>
          </button>
          <button type="button" className="button primary" onClick={() => setAction({ type: 'create' })}>
            <FolderPlus size={16} aria-hidden="true" />新建集合
          </button>
        </div>
      </header>
      {error && <Notice>{error}</Notice>}
      {feedback && (
        <div className="task-retry-feedback collection-feedback" role="status">
          <CheckCircle2 size={18} aria-hidden="true" /><span>{feedback}</span>
          <button type="button" className="icon-button" aria-label="关闭提示" onClick={() => setFeedback('')}><X size={16} /></button>
        </div>
      )}
      {items ? (
        <section className="panel collection-manager">
          <header className="panel-heading">
            <div className="filter-bar" role="group" aria-label="集合状态">
              <button type="button" className="filter" aria-pressed={!trash} onClick={() => showTrash(false)}>
                <Folders size={16} aria-hidden="true" />标注集合 {digits.format(items.length - deleted)}
              </button>
              <button type="button" className="filter" aria-pressed={trash} onClick={() => showTrash(true)}>
                <Trash2 size={15} aria-hidden="true" />回收站 {digits.format(deleted)}
              </button>
            </div>
            <label className="collection-manager-search">
              <Search size={16} aria-hidden="true" />
              <input type="search" aria-label="搜索标注集合" placeholder="搜索名称、描述或 ID" value={query}
                onChange={event => setQuery(event.target.value)} />
            </label>
          </header>
          {rows.length ? <CollectionTable items={rows} onAction={setAction} /> : query.trim() ? (
            <StatePanel icon={Search} title="没有匹配的集合">
              <button type="button" className="button secondary" onClick={() => setQuery('')}>清空搜索</button>
            </StatePanel>
          ) : trash ? (
            <StatePanel icon={Trash2} title="回收站为空" description="删除的集合会保留在这里，可随时恢复。" />
          ) : (
            <StatePanel icon={Folders} title="暂无标注集合" description="点击「新建集合」并填写名称即可创建。" />
          )}
        </section>
      ) : !error && <div className="inline-loading" role="status"><LoaderCircle className="spin" size={18} />正在读取集合…</div>}
      {action && <CollectionDialog action={action} onClose={() => setAction(null)} onSaved={saved} />}
    </>
  )
}
