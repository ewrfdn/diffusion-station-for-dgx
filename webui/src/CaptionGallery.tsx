import { useEffect, useState } from 'react'
import { ArrowLeft, ArrowRight, FileImage, LoaderCircle, PackageCheck, RefreshCw, X } from 'lucide-react'
import { basename, digits, formatBytes, Notice, StatePanel } from './components'
import CaptionCollections from './CaptionCollections'
import CaptionFiles from './CaptionFiles'
import DatasetExportDialog from './DatasetExportDialog'
import { canExportCollection } from './datasetSources'
import type { CaptionTask, TasksState } from './tasks.types'
import type { ExportedDataset } from './training/types'
import './caption-gallery.css'

const singlePane = window.matchMedia('(max-width: 1080px)')

export default function CaptionGallery({ tasks, routeId }: { tasks: TasksState; routeId: string | null }) {
  const [compact, setCompact] = useState(singlePane.matches)
  const [viewingId, setViewingId] = useState<string | null>(null)
  const [refreshId, setRefreshId] = useState(0)
  const [selected, setSelected] = useState(() => new Set<string>())
  const [exportIds, setExportIds] = useState<string[] | null>(null)
  const [result, setResult] = useState<ExportedDataset | null>(null)
  const collections = (tasks.items ?? []).filter(
    (task): task is CaptionTask => task.task_type === 'image_caption' && !task.deletion_pending,
  )
  const available = collections.filter(canExportCollection)
  // Pin an implicitly opened collection while the viewer is active. Resizing the
  // window or receiving a new task must not unmount a draft in the editor.
  const activeId = routeId ?? viewingId
  const current = activeId ? collections.find((task) => task.id === activeId) : compact ? undefined : collections[0]
  const detailOnly = compact && !!activeId
  const selectedTasks = available.filter((task) => selected.has(task.id))

  if (viewingId && (routeId || !current)) setViewingId(null)
  // Polling can remove a collection or move it back to a running state.
  if (tasks.items && selectedTasks.length !== selected.size) {
    setSelected(new Set(selectedTasks.map((task) => task.id)))
  }

  useEffect(() => {
    const resize = () => setCompact(singlePane.matches)
    singlePane.addEventListener('change', resize)
    return () => singlePane.removeEventListener('change', resize)
  }, [])

  function refresh() {
    tasks.refresh()
    setRefreshId((value) => value + 1)
  }

  return (
    <>
      <header className="page-heading">
        {detailOnly ? (
          <a href="#/captions" className="collection-back" onClick={() => setViewingId(null)}><ArrowLeft size={18} />标注集合</a>
        ) : <h1>标注阅览</h1>}
        <button className="button secondary" type="button" onClick={refresh} aria-label="刷新标注文件">
          <RefreshCw size={16} aria-hidden="true" />刷新
        </button>
      </header>
      {tasks.error && <Notice>{tasks.error}</Notice>}
      {result && (
        <div className="task-retry-feedback caption-feedback-bar" role="status">
          <PackageCheck size={18} aria-hidden="true" />
          <span>
            已导出 <strong>{result.display_name}</strong> · {digits.format(result.sample_count)} 张 · {result.shard_count} 个分片 · {formatBytes(result.total_bytes)}
            {' · '}<code>{result.mount_dir}</code>
          </span>
          <div className="caption-feedback-actions">
            <a className="text-link" href="#/training">前往训练中心<ArrowRight size={14} aria-hidden="true" /></a>
            <button type="button" className="icon-button" aria-label="关闭提示" onClick={() => setResult(null)}><X size={16} /></button>
          </div>
        </div>
      )}
      {!tasks.items && !tasks.error && (
        <p className="inline-loading gallery-loading" role="status">
          <LoaderCircle className="spin" size={18} aria-hidden="true" />正在读取标注集合…
        </p>
      )}
      {tasks.items && (!collections.length ? (
        <div className="panel">
          <StatePanel icon={FileImage} title="还没有图片标注任务">
            <a className="button secondary" href="#/caption-tasks">查看标注任务</a>
          </StatePanel>
        </div>
      ) : (
        <div className={compact ? 'caption-workbench single-pane' : 'caption-workbench'}>
          <CaptionCollections collections={collections} selected={selected} currentId={current?.id}
            onSelect={setSelected} onExport={() => setExportIds(selectedTasks.map((task) => task.id))}
            hidden={detailOnly} />
          {current ? (
            <CaptionFiles key={current.id} task={current} onTaskChanged={tasks.refresh} refreshId={refreshId}
              onOpenViewer={() => { if (!routeId) setViewingId(current.id) }} />
          ) : routeId && (
            <div className="panel">
              <StatePanel icon={FileImage} title="未找到对应的标注集合">
                <a className="button secondary" href="#/captions">返回标注集合</a>
              </StatePanel>
            </div>
          )}
        </div>
      ))}
      {exportIds && (
        <DatasetExportDialog
          captionTasks={available}
          initialTaskIds={exportIds}
          initialDisplayName={exportIds.length === 1 && selectedTasks[0]
            ? `${basename(selectedTasks[0].input_dir).slice(0, 112)}_dataset`
            : `合并标注_${exportIds.length}个集合`}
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
