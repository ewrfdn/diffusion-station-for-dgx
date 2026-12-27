import { t } from './i18n'
import PageHeading from './PageHeading'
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
      <table className="task-table collection-table" aria-label={t('标注集合列表')}>
        <thead>
          <tr><th>{t('集合名称 / ID')}</th><th>{t('描述')}</th><th>{t('标注数')}</th><th>{t('创建时间')}</th><th>{t('操作')}</th></tr>
        </thead>
        <tbody>
          {items.map(item => {
            const hint = item.busy ? t('请先暂停或结束集合中的标注任务') : undefined
            return (
              <tr key={item.id}>
                <td>
                  <strong>{item.name}</strong>
                  <code>{item.id}</code>
                  {item.busy && <span className="status status-running" title={hint}><i />{t('任务进行中')}</span>}
                </td>
                <td><p className="collection-description">{item.description || '—'}</p></td>
                <td>
                  <span className="sr-only">{t('正常标注')}</span><strong data-unit={t(' 条标注')}>{digits.format(item.active_total)}</strong>
                  {item.deleted_total > 0 && <small>{t('已删除 {0} 条', digits.format(item.deleted_total))}</small>}
                </td>
                <td><time dateTime={item.created_at}>{formatDate(item.created_at)}</time></td>
                <td>
                  <div className="row-actions">
                    {item.status === 'deleted' ? (
                      <button type="button" className="button secondary row-retry" disabled={item.busy} title={hint}
                        aria-label={t('恢复集合 {0}', item.name)} onClick={() => onAction({ type: 'restore', collection: item })}>
                        <RotateCcw size={15} aria-hidden="true" />{t('恢复')}
                      </button>
                    ) : (
                      <>
                        <a className="button subtle row-retry" href={collectionUrl(item.id)} aria-label={t('阅览集合 {0}', item.name)}>
                          <Eye size={15} aria-hidden="true" />{t('阅览')}
                        </a>
                        <button type="button" className="button subtle row-retry" title={hint} disabled={item.busy}
                          aria-label={t('编辑集合 {0}', item.name)} onClick={() => onAction({ type: 'edit', collection: item })}>
                          <Pencil size={15} aria-hidden="true" />{t('编辑')}
                        </button>
                        <button type="button" className="button subtle row-retry collection-delete" title={hint || t('移入回收站')} disabled={item.busy}
                          aria-label={t('删除集合 {0}', item.name)} onClick={() => onAction({ type: 'delete', collection: item })}>
                          <Trash2 size={15} aria-hidden="true" />{t('删除')}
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

  function saved(item: CaptionCollection, importMessage?: string) {
    if (!action) return
    refresh(item)
    setAction(null)
    if (action.type !== 'delete') showTrash(false)
    const name = t('「{0}」', item.name)
    setFeedback({
      create: importMessage ?? t('已创建集合{0}', name),
      edit: t('已更新集合{0}', name),
      delete: t('已将集合{0}移入回收站，可随时恢复。', name),
      restore: t('已恢复集合{0}', name),
    }[action.type])
  }

  return (
    <>
      <PageHeading className="collection-manager-heading">
        <h1>{t('标注集合管理')}</h1>
        <div className="task-heading-actions">
          <button type="button" className="button secondary" aria-label={t('刷新标注集合')} onClick={() => refresh()}>
            <RefreshCw size={16} aria-hidden="true" /><span>{t('刷新')}</span>
          </button>
          <button type="button" className="button primary" onClick={() => setAction({ type: 'create' })}>
            <FolderPlus size={16} aria-hidden="true" />{t('新建集合')}
          </button>
        </div>
      </PageHeading>
      {error && <Notice>{error}</Notice>}
      {feedback && (
        <div className="task-retry-feedback collection-feedback" role="status">
          <CheckCircle2 size={18} aria-hidden="true" /><span>{feedback}</span>
          <button type="button" className="icon-button" aria-label={t('关闭提示')} onClick={() => setFeedback('')}><X size={16} /></button>
        </div>
      )}
      {items ? (
        <section className="panel collection-manager">
          <header className="panel-heading">
            <div className="filter-bar" role="group" aria-label={t('集合状态')}>
              <button type="button" className="filter" aria-pressed={!trash} onClick={() => showTrash(false)}>
                <Folders size={16} aria-hidden="true" />{t('标注集合 {0}', digits.format(items.length - deleted))}
              </button>
              <button type="button" className="filter" aria-pressed={trash} onClick={() => showTrash(true)}>
                <Trash2 size={15} aria-hidden="true" />{t('回收站 {0}', digits.format(deleted))}
              </button>
            </div>
            <label className="collection-manager-search">
              <Search size={16} aria-hidden="true" />
              <input type="search" aria-label={t('搜索标注集合')} placeholder={t('搜索名称、描述或 ID')} value={query}
                onChange={event => setQuery(event.target.value)} />
            </label>
          </header>
          {rows.length ? <CollectionTable items={rows} onAction={setAction} /> : query.trim() ? (
            <StatePanel icon={Search} title={t('没有匹配的集合')}>
              <button type="button" className="button secondary" onClick={() => setQuery('')}>{t('清空搜索')}</button>
            </StatePanel>
          ) : trash ? (
            <StatePanel icon={Trash2} title={t('回收站为空')} description={t('删除的集合会保留在这里，可随时恢复。')} />
          ) : (
            <StatePanel icon={Folders} title={t('暂无标注集合')} description={t('点击「新建集合」并填写名称即可创建。')} />
          )}
        </section>
      ) : !error && <div className="inline-loading" role="status"><LoaderCircle className="spin" size={18} />{t('正在读取集合…')}</div>}
      {action && <CollectionDialog action={action} onClose={() => setAction(null)} onSaved={saved} />}
    </>
  )
}
