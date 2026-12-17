import { t } from './i18n'
import { useState } from 'react'
import { ChevronRight, Folders, PackageOpen, RotateCcw, Search, Trash2, X } from 'lucide-react'
import { canExportCollection, collectionRows, collectionUrl } from './datasetSources'
import { digits, formatDate, StatePanel } from './components'
import type { CaptionCollection } from './tasks.types'

interface CollectionProps {
  hidden: boolean
  collections: CaptionCollection[]
  currentId?: string
  selected: ReadonlySet<string>
  onSelect: (ids: Set<string>) => void
  onExport: () => void
}

function selectionHint(collection: CaptionCollection) {
  if (collection.busy) return t('任务结束后可导出')
  return canExportCollection(collection) ? t('选择此集合用于导出') : t('没有可导出的标注')
}

export default function CaptionCollections({ collections, currentId, selected, onSelect, onExport, hidden }: CollectionProps) {
  const [query, setQuery] = useState('')
  const visible = collectionRows(collections, 'active', query)
  const selectable = visible.filter(canExportCollection)
  const checked = selectable.filter((collection) => selected.has(collection.id)).length
  const allSelected = checked > 0 && checked === selectable.length

  function updateSelection(entries: CaptionCollection[], value: boolean) {
    const next = new Set(selected)
    for (const collection of entries) {
      if (value) next.add(collection.id)
      else next.delete(collection.id)
    }
    onSelect(next)
  }

  return (
    <section className="panel collection-list" aria-label={t('标注集合')} hidden={hidden}>
      <div className="collection-header">
        <h2><Folders size={18} aria-hidden="true" />{t('标注集合')}<span>{digits.format(collections.length)}</span></h2>
        <label className="caption-search">
          <Search size={16} aria-hidden="true" />
          <input type="search" value={query} onChange={(event) => setQuery(event.target.value)}
            placeholder={t('搜索集合')} aria-label={t('搜索标注集合')} />
        </label>
      </div>
      <div className="collection-select">
        <label>
          <input type="checkbox" aria-label={t('全选可导出的集合')}
            ref={(input) => { if (input) input.indeterminate = checked > 0 && !allSelected }}
            disabled={!selectable.length} checked={allSelected}
            onChange={() => updateSelection(selectable, !allSelected)} />
          {query.trim() ? t('全选搜索结果') : t('全选')}
        </label>
        {selected.size > 0 && (
          <button type="button" className="text-link" aria-label={t('清空集合选择')} onClick={() => onSelect(new Set())}>
            {t('已选 {0} 个', selected.size)}<X size={14} aria-hidden="true" />
          </button>
        )}
      </div>
      <div className="collection-rows">
        {visible.map((collection) => {
          const name = collection.name
          const available = canExportCollection(collection)
          const date = formatDate(collection.created_at)
          const count = collection.active_total
          return (
            <div key={collection.id} className={currentId === collection.id ? 'collection-row current' : 'collection-row'}>
              <label title={selectionHint(collection)}>
                <input type="checkbox" aria-label={t('选择集合 {0}', name)} checked={selected.has(collection.id)}
                  disabled={!available} onChange={(e) => updateSelection([collection], e.target.checked)} />
              </label>
              <a href={collectionUrl(collection.id)} aria-current={currentId === collection.id ? 'page' : undefined}
                title={`${collection.description || name}\n${date} · ${collection.id}`}>
                <span>
                  <strong>{name}</strong>
                  <span className="collection-meta">
                    {collection.busy && <span className="collection-running">{t('处理中')}</span>}
                    <span>{t('{0} 张', digits.format(count))}</span>
                    <time dateTime={collection.created_at}>{date}</time>
                  </span>
                </span>
                <ChevronRight size={16} aria-hidden="true" />
              </a>
            </div>
          )
        })}
        {!visible.length && <p className="collection-empty">{t('没有匹配的集合')}</p>}
      </div>
      <div className="collection-export">
        <button type="button" className="button primary" disabled={!selected.size} onClick={onExport}
          title={!selected.size ? t('请先勾选要打包的集合') : undefined}>
          <PackageOpen size={18} aria-hidden="true" />
          {selected.size > 1 ? t('合并导出（{0}）', selected.size) : selected.size === 1 ? t('导出集合（1）') : t('导出所选集合')}
        </button>
      </div>
    </section>
  )
}

export function CollectionTrash({ items, onRestore }: {
  items: CaptionCollection[]
  onRestore: (item: CaptionCollection) => void
}) {
  const deleted = items.filter(item => item.status === 'deleted')
  return (
    <section className="panel collection-trash" aria-label={t('集合回收站')}>
      {deleted.length ? deleted.map(collection => (
        <div key={collection.id}>
          <div>
            <strong>{collection.name}</strong>
            <p className="muted">{t('{0} 条标注 · {1}', digits.format(collection.active_total + collection.deleted_total), formatDate(collection.updated_at))}</p>
            {collection.description && <p>{collection.description}</p>}
          </div>
          <button type="button" className="button secondary" disabled={collection.busy} onClick={() => onRestore(collection)}
            title={collection.busy ? t('任务结束后可恢复') : undefined} aria-label={t('恢复集合 {0}', collection.name)}>
            <RotateCcw size={15} aria-hidden="true" />{t('恢复')}
          </button>
        </div>
      )) : <StatePanel icon={Trash2} title={t('回收站为空')} />}
    </section>
  )
}
