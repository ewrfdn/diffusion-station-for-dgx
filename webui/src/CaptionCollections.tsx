import { useState } from 'react'
import { ChevronRight, Folders, PackageOpen, Search, X } from 'lucide-react'
import { canExportCollection } from './datasetSources'
import { basename, digits, formatDate } from './components'
import type { CaptionTask } from './tasks.types'

interface CollectionProps {
  hidden: boolean
  collections: CaptionTask[]
  currentId?: string
  selected: ReadonlySet<string>
  onSelect: (ids: Set<string>) => void
  onExport: () => void
}

function selectionHint(task: CaptionTask) {
  if (canExportCollection(task)) return '选择此集合用于导出'
  return task.status === 'failed' ? '没有可导出的标注' : '任务结束后可导出'
}

export default function CaptionCollections({ collections, currentId, selected, onSelect, onExport, hidden }: CollectionProps) {
  const [query, setQuery] = useState('')
  const search = query.trim().toLowerCase()
  const visible = collections.filter((task) => !search || [
    task.input_dir, task.id, task.params.snapshot?.template_name,
  ].some((value) => value?.toLowerCase().includes(search)))
  const selectable = visible.filter(canExportCollection)
  const checked = selectable.filter((task) => selected.has(task.id)).length
  const allSelected = checked > 0 && checked === selectable.length

  function updateSelection(tasks: CaptionTask[], value: boolean) {
    const next = new Set(selected)
    for (const task of tasks) {
      if (value) next.add(task.id)
      else next.delete(task.id)
    }
    onSelect(next)
  }

  return (
    <section className="panel collection-list" aria-label="标注集合" hidden={hidden}>
      <div className="collection-header">
        <h2><Folders size={18} aria-hidden="true" />标注集合<span>{digits.format(collections.length)}</span></h2>
        <label className="caption-search">
          <Search size={16} aria-hidden="true" />
          <input type="search" value={query} onChange={(event) => setQuery(event.target.value)}
            placeholder="搜索集合" aria-label="搜索标注集合" />
        </label>
      </div>
      <div className="collection-select">
        <label>
          <input type="checkbox" aria-label="全选可导出的集合"
            ref={(input) => { if (input) input.indeterminate = checked > 0 && !allSelected }}
            disabled={!selectable.length} checked={allSelected}
            onChange={() => updateSelection(selectable, !allSelected)} />
          {search ? '全选搜索结果' : '全选'}
        </label>
        {selected.size > 0 && (
          <button type="button" className="text-link" aria-label="清空集合选择" onClick={() => onSelect(new Set())}>
            已选 {selected.size} 个<X size={14} aria-hidden="true" />
          </button>
        )}
      </div>
      <div className="collection-rows">
        {visible.map((task) => {
          const name = basename(task.input_dir)
          const available = canExportCollection(task)
          const date = formatDate(task.created_at)
          const count = task.summary?.images_total
          return (
            <div key={task.id} className={currentId === task.id ? 'collection-row current' : 'collection-row'}>
              <label title={selectionHint(task)}>
                <input type="checkbox" aria-label={`选择集合 ${name}`} checked={selected.has(task.id)}
                  disabled={!available} onChange={(e) => updateSelection([task], e.target.checked)} />
              </label>
              <a href={`#/captions/${encodeURIComponent(task.id)}`} aria-current={currentId === task.id ? 'page' : undefined}
                title={`${task.input_dir}\n${date} · ${task.id}`}>
                <span>
                  <strong>{name}</strong>
                  <span className="collection-meta">
                    {task.status !== 'succeeded' && (
                      <span className={task.status === 'failed' ? 'collection-failed' : 'collection-running'}>
                        {task.status === 'failed' ? (available ? '部分失败' : '失败') : task.status === 'running' ? '处理中' : '等待中'}
                      </span>
                    )}
                    {count != null && <span>{digits.format(count)} 张</span>}
                    <time dateTime={task.created_at}>{date}</time>
                  </span>
                </span>
                <ChevronRight size={16} aria-hidden="true" />
              </a>
            </div>
          )
        })}
        {!visible.length && <p className="collection-empty">没有匹配的集合</p>}
      </div>
      <div className="collection-export">
        <button type="button" className="button primary" disabled={!selected.size} onClick={onExport}
          title={!selected.size ? '请先勾选要打包的集合' : undefined}>
          <PackageOpen size={18} aria-hidden="true" />
          {selected.size > 1 ? `合并导出（${selected.size}）` : selected.size === 1 ? '导出集合（1）' : '导出所选集合'}
        </button>
      </div>
    </section>
  )
}
