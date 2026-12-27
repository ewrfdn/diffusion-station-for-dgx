import { t } from './i18n'
import PageHeading from './PageHeading'
import { useState } from 'react'
import { ArrowLeft, ArrowRight, FileImage, FolderPlus, LoaderCircle, PackageCheck, RefreshCw, Trash2, X } from 'lucide-react'
import { digits, formatBytes, Notice, StatePanel } from './components'
import CaptionCollections, { CollectionTrash } from './CaptionCollections'
import CaptionFiles from './CaptionFiles'
import CollectionDialog, { type CollectionAction, useCollections } from './CollectionDialog'
import DatasetExportDialog from './DatasetExportDialog'
import { canExportCollection, collectionUrl } from './datasetSources'
import type { CaptionCollection, TasksState } from './tasks.types'
import type { ExportedDataset } from './training/types'
import { useSinglePane } from './useSinglePane'
import './caption-gallery.css'

export default function CaptionGallery({ tasks, routeId }: { tasks: TasksState; routeId: string | null }) {
  const compact = useSinglePane()
  const [viewingId, setViewingId] = useState<string | null>(null)
  const [refreshId, setRefreshId] = useState(0)
  const [selected, setSelected] = useState(() => new Set<string>())
  const [exportIds, setExportIds] = useState<string[] | null>(null)
  const [result, setResult] = useState<ExportedDataset | null>(null)
  const [importFeedback, setImportFeedback] = useState('')
  const [action, setAction] = useState<CollectionAction | null>(null)
  const [trash, setTrash] = useState(false)
  const { items, refresh, error } = useCollections()
  const collections = (items ?? []).filter(item => item.status === 'active')
  const selectedItems = collections.filter(item => selected.has(item.id) && canExportCollection(item))
  const legacyTask = tasks.items?.find(item => item.task_type === 'image_caption' && item.id === routeId)
  const activeId = legacyTask?.task_type === 'image_caption' ? legacyTask.collection_id : routeId ?? viewingId
  const current = activeId ? collections.find(item => item.id === activeId) : compact ? undefined : collections[0]
  const deleted = activeId && items?.find(item => item.status === 'deleted' && item.id === activeId)
  const detailOnly = compact && !!activeId

  if (viewingId && (routeId || !current)) setViewingId(null)
  if (items && selectedItems.length !== selected.size) setSelected(new Set(selectedItems.map(item => item.id)))

  function saved(collection: CaptionCollection, importMessage = '') {
    refresh(collection)
    setImportFeedback(importMessage)
    setAction(null)
    setTrash(false)
    setViewingId(null)
    window.location.hash = collection.status === 'deleted' ? '#/captions' : collectionUrl(collection.id)
  }

  return (
    <>
      <PageHeading className="caption-gallery-heading">
        {trash ? (
          <button type="button" className="collection-back" onClick={() => setTrash(false)}><ArrowLeft size={18} />{t('集合回收站')}</button>
        ) : detailOnly ? (
          <a href="#/captions" className="collection-back" onClick={() => setViewingId(null)}><ArrowLeft size={18} />{t('标注集合')}</a>
        ) : <h1>{t('标注阅览')}</h1>}
        <div className="task-heading-actions">
          <button className="button secondary" type="button" onClick={() => { refresh(); setRefreshId(id => id + 1) }} aria-label={t('刷新标注集合')}>
            <RefreshCw size={16} aria-hidden="true" /><span>{t('刷新')}</span>
          </button>
          {!trash && (
            <>
              <button type="button" className="button secondary" onClick={() => setTrash(true)} aria-label={t('集合回收站')} title={t('集合回收站')}>
                <Trash2 size={16} aria-hidden="true" /><span>{t('回收站')}</span>
              </button>
              <button type="button" className="button primary" onClick={() => setAction({ type: 'create' })}>
                <FolderPlus size={16} aria-hidden="true" />{t('新建集合')}
              </button>
            </>
          )}
        </div>
      </PageHeading>
      {error && <Notice>{error}</Notice>}
      {importFeedback && !trash && (
        <div className="task-retry-feedback caption-feedback-bar" role="status">
          <PackageCheck size={18} aria-hidden="true" />
          <span>{importFeedback}</span>
          <button type="button" className="icon-button" aria-label={t('关闭提示')} onClick={() => setImportFeedback('')}><X size={16} /></button>
        </div>
      )}
      {result && !trash && (
        <div className="task-retry-feedback caption-feedback-bar" role="status">
          <PackageCheck size={18} aria-hidden="true" />
          <span>
            {t('已导出 ')}<strong>{result.display_name}</strong>{t(' · {0} 张 · {1} 个分片 · {2}{3}', digits.format(result.sample_count), result.shard_count, formatBytes(result.total_bytes), ' · ')}<code>{result.mount_dir}</code>
          </span>
          <div className="caption-feedback-actions">
            <a className="text-link" href="#/training-data">{t('查看训练数据集')}<ArrowRight size={14} aria-hidden="true" /></a>
            <button type="button" className="icon-button" aria-label={t('关闭提示')} onClick={() => setResult(null)}><X size={16} /></button>
          </div>
        </div>
      )}
      {!items && !error && (
        <p className="inline-loading gallery-loading" role="status">
          <LoaderCircle className="spin" size={18} aria-hidden="true" />{t('正在读取标注集合…')}
        </p>
      )}
      {items && (trash ? (
        <CollectionTrash items={items} onRestore={collection => setAction({ type: 'restore', collection })} />
      ) : !collections.length && !activeId ? (
        <div className="panel">
          <StatePanel icon={FileImage} title={t('还没有标注集合')} description={t('先新建集合，再创建标注任务将结果存入集合。')} />
        </div>
      ) : (
        <div className={compact ? 'caption-workbench single-pane' : 'caption-workbench'}>
          <CaptionCollections collections={collections} selected={selected} currentId={current?.id}
            onSelect={setSelected} onExport={() => setExportIds(selectedItems.map(item => item.id))}
            hidden={detailOnly} />
          {current ? (
            <CaptionFiles key={current.id} collection={current} refreshId={refreshId}
              onChanged={() => {
                refresh()
                tasks.refresh()
              }}
              onOpenViewer={() => { if (!routeId) setViewingId(current.id) }}
              onEdit={() => setAction({ type: 'edit', collection: current })}
              onDelete={() => setAction({ type: 'delete', collection: current })} />
          ) : routeId && (
            <div className="panel">
              <StatePanel icon={FileImage} title={deleted ? t('该集合已移入回收站') : t('未找到对应的标注集合')}>
                {deleted ? (
                  <button className="button secondary" type="button" disabled={deleted.busy}
                    onClick={() => setAction({ type: 'restore', collection: deleted })}>{t('恢复集合')}</button>
                ) : <a className="button secondary" href="#/captions">{t('返回标注集合')}</a>}
              </StatePanel>
            </div>
          )}
        </div>
      ))}
      {action && <CollectionDialog action={action} onClose={() => setAction(null)} onSaved={saved} />}
      {exportIds && (
        <DatasetExportDialog
          collections={collections}
          initialCollectionIds={exportIds}
          onClose={() => setExportIds(null)}
          onExported={(exported) => {
            setExportIds(null)
            setResult(exported)
            setSelected(new Set())
            window.scrollTo(0, 0)
          }}
        />
      )}
    </>
  )
}
