import { t } from './i18n'
import PageHeading from './PageHeading'
import { useEffect, useState, type SubmitEvent } from 'react'
import {
  ArrowLeft, CheckCircle2, ChevronLeft, ChevronRight, FileImage, Files, FolderOpen, Folders,
  Images, Layers, LoaderCircle, RefreshCw, ScanSearch, Search, Trash2,
} from 'lucide-react'
import { describeError, imageUrl, request, taskPath } from './api'
import { basename, Dialog, digits, formatDate, Notice, StatePanel } from './components'
import type { ExtractionTask, TasksState } from './tasks.types'
import ImageDeleteDialog, { type ImageDeletion, type ImageDeletionTarget } from './ImageDeleteDialog'
import Thumbnail from './Thumbnail'
import { useSinglePane } from './useSinglePane'
import ViewerImage from './ViewerImage'
import './caption-gallery.css'
import './gallery.css'

interface ImageRecord {
  id?: number | null
  path: string
  url: string
  video: string
  phash: string
  file_sha256: string | null
  tags: string[]
  distance?: number
}

interface ImageList {
  items: ImageRecord[]
  total: number
}

type ImageResponse = { page: number; attempt: number } & (
  | { data: ImageList }
  | { error: string }
)

interface DuplicateImageGroup {
  representative: ImageRecord
  duplicates: ImageRecord[]
}

interface DuplicateReport {
  report_token: string
  threshold: number
  total: number
  duplicate_count: number
  groups: DuplicateImageGroup[]
}

interface DedupResult {
  query: { threshold: number }
  data?: DuplicateReport
  error?: string
}

interface PagerProps {
  page: number
  count: number
  pageSize: number
  onChange: (page: number) => void
  label: string
}

type OpenImage = (image: ImageRecord) => void

interface GalleryViewProps {
  id: string
  onOpen: OpenImage
  retainedOnly: boolean
}

interface DedupPreviewProps extends GalleryViewProps {
  initialThreshold: number
  onApply: (threshold: number) => void
  onClose: () => void
  onDelete: (target: ImageDeletionTarget) => void
}

const imagePageSize = 60
const groupPageSize = 8
const selectionLimit = 500

function Pager({ page, count, pageSize, onChange, label }: PagerProps) {
  const pages = Math.ceil(count / pageSize)
  if (pages <= 1) return null

  return (
    <nav className="pager" aria-label={label}>
      <button className="button secondary" type="button" disabled={page <= 0} onClick={() => onChange(page - 1)}><ChevronLeft size={16} aria-hidden="true" />{t('上一页')}</button>
      <span>{t('第 {0} / {1} 页', page + 1, pages)}</span>
      <button className="button secondary" type="button" disabled={page + 1 >= pages} onClick={() => onChange(page + 1)}>{t('下一页')}<ChevronRight size={16} aria-hidden="true" /></button>
    </nav>
  )
}

export function ImageCard({ image, onOpen, representative = false }: { image: ImageRecord; onOpen: OpenImage; representative?: boolean }) {
  const filename = basename(image.path)
  return (
    <button className="image-card" type="button" aria-label={t('预览 {0} 的 {1}', image.video, filename)} onClick={() => onOpen(image)}>
      <span className="image-thumb">
        <Thumbnail id={image.id} type="frame" />
        {representative && <span className="image-badge representative">{t('保留图')}</span>}
        {image.distance != null && <span className="image-badge">{t('距离 {0}', image.distance)}</span>}
      </span>
      <span className="image-caption">
        <strong title={filename}>{filename}</strong>
        <span title={image.video}>{image.video}</span>
      </span>
    </button>
  )
}

export function ImagePreview({ image, onClose, onDelete, navigation }: {
  image: ImageRecord
  onClose: () => void
  onDelete: () => void
  navigation?: { index: number; total: number; go: (index: number) => void }
}) {
  const previous = navigation && navigation.index > 0
  const next = navigation && navigation.index + 1 < navigation.total
  useEffect(() => {
    if (!navigation) return
    function move(event: KeyboardEvent) {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || !navigation) return
      if (previous && event.key === 'ArrowLeft') navigation.go(navigation.index - 1)
      if (next && event.key === 'ArrowRight') navigation.go(navigation.index + 1)
    }
    window.addEventListener('keydown', move)
    return () => window.removeEventListener('keydown', move)
  }, [navigation, previous, next])

  return (
    <Dialog title={<span>{basename(image.path)}</span>} titleIcon={FileImage} onClose={onClose} className="caption-preview-dialog">
      <div className="viewer-content" key={image.path}>
        <ViewerImage src={image.id == null ? image.url : imageUrl(image.id, 'frame', 'original')} alt={image.path} />
        <section className="viewer-panel">
          <h3>{t('图片信息')}</h3>
          <dl className="details-list">
            <dt>{t('来源视频')}</dt><dd>{image.video}</dd>
            <dt>{t('文件路径')}</dt><dd><code>{image.path}</code></dd>
            <dt>pHash</dt><dd><code>{image.phash}</code></dd>
            <dt>{t('文件 SHA256')}</dt><dd><code>{image.file_sha256 || '—'}</code></dd>
            <dt>{t('标签')}</dt><dd>{image.tags.length ? image.tags.join(t('、')) : t('暂无标签')}</dd>
            {image.distance != null && <><dt>{t('汉明距离')}</dt><dd>{image.distance}</dd></>}
          </dl>
        </section>
      </div>
      <footer className="viewer-toolbar">
        <div className="viewer-pager">
          {navigation && (
            <>
              <button type="button" className="button secondary" aria-label={t('上一张')} disabled={!previous} onClick={() => navigation.go(navigation.index - 1)}>
                <ChevronLeft size={17} /><span>{t('上一张')}</span>
              </button>
              <span aria-live="polite">{navigation.index + 1} / {navigation.total}</span>
              <button type="button" className="button secondary" aria-label={t('下一张')} disabled={!next} onClick={() => navigation.go(navigation.index + 1)}>
                <span>{t('下一张')}</span><ChevronRight size={17} />
              </button>
            </>
          )}
        </div>
        <button className="button danger-button" type="button" onClick={onDelete}><Trash2 size={16} />{t('删除图片')}</button>
      </footer>
    </Dialog>
  )
}

function ImageGrid({ id, page, onPage, onDelete, selected, onSelect, confirming }: {
  id: string
  page: number
  onPage: (page: number) => void
  onDelete: (paths: string[]) => void
  selected: ReadonlySet<string>
  onSelect: (next: Set<string>) => void
  confirming: boolean
}) {
  const [attempt, setAttempt] = useState(0)
  const [response, setResponse] = useState<ImageResponse | null>(null)
  const [viewerIndex, setViewerIndex] = useState<number | null>(null)
  const current = response?.page === page && response.attempt === attempt ? response : null

  useEffect(() => {
    const controller = new AbortController()
    request<ImageList>(`${taskPath(id)}/images?offset=${page * imagePageSize}&limit=${imagePageSize}`, { signal: controller.signal })
      .then((data) => {
        if (controller.signal.aborted) return
        const last = Math.max(0, Math.ceil(data.total / imagePageSize) - 1)
        if (page > last) {
          setViewerIndex(null)
          onPage(last)
        } else {
          setResponse({ page, attempt, data })
        }
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setResponse({ page, attempt, error: describeError(failure, t('无法读取图片，请重试。')) })
      })
    return () => controller.abort()
  }, [id, page, attempt, onPage])

  if (!current) return <p className="inline-loading gallery-loading" role="status"><LoaderCircle className="spin" size={18} aria-hidden="true" />{t('正在读取图片…')}</p>
  if ('error' in current) {
    return <div className="gallery-error"><Notice>{current.error}</Notice><button className="button secondary" type="button" onClick={() => setAttempt(attempt + 1)}>{t('重试')}</button></div>
  }
  const { items, total } = current.data
  if (!items.length) return <StatePanel icon={Images} title={t('该任务暂无图片')} />

  const checked = items.filter(item => selected.has(item.path)).length
  const all = checked === items.length
  const pageExceedsLimit = selected.size + items.length - checked > selectionLimit
  const preview = viewerIndex === null ? null : items[viewerIndex % imagePageSize]
  function select(images: ImageRecord[], value: boolean) {
    const next = new Set(selected)
    for (const image of images) {
      if (value) next.add(image.path)
      else next.delete(image.path)
    }
    onSelect(next)
  }

  function view(index: number) {
    setViewerIndex(index)
    onPage(Math.floor(index / imagePageSize))
  }

  return (
    <>
      <div className="caption-batch-bar">
        <label className="checkbox-label caption-select-all">
          <input type="checkbox" checked={all} disabled={pageExceedsLimit} ref={el => { if (el) el.indeterminate = checked > 0 && !all }}
            onChange={event => select(items, event.target.checked)} />
          {t('全选本页（{0}）', items.length)}
        </label>
        {pageExceedsLimit && <span className="muted">{t('单次最多选择 {0} 张', selectionLimit)}</span>}
        <div className="caption-batch-actions">
          {selected.size ? (
            <button className="button subtle row-retry" type="button" onClick={() => onSelect(new Set())}>{t('取消选择')}</button>
          ) : <span className="muted">{t('共 {0} 张', digits.format(total))}</span>}
          <button className={`button row-retry ${selected.size ? 'danger-button' : 'secondary'}`} type="button"
            disabled={!selected.size} onClick={() => onDelete([...selected])}>
            <Trash2 size={15} />{t('删除所选{0}', selected.size ? t('（{0}）', digits.format(selected.size)) : '')}
          </button>
        </div>
      </div>
      <div className="caption-browser-content">
        <div className="image-grid">
          {items.map((image, index) => (
            <div key={image.path} className={selected.has(image.path) ? 'caption-file-card is-selected' : 'caption-file-card'}>
              <ImageCard image={image} onOpen={() => view(page * imagePageSize + index)} />
              <label className="caption-card-check">
                <input type="checkbox" aria-label={t('选择 {0}', image.path)} checked={selected.has(image.path)}
                  disabled={selected.size >= selectionLimit && !selected.has(image.path)}
                  onChange={event => select([image], event.target.checked)} />
              </label>
              <button type="button" className="icon-button danger-icon" title={t('删除图片')} aria-label={t('删除 {0}', image.path)}
                onClick={() => onDelete([image.path])}><Trash2 size={16} /></button>
            </div>
          ))}
        </div>
        <Pager page={page} pageSize={imagePageSize} count={total} onChange={onPage} label={t('图片分页')} />
      </div>
      {preview && viewerIndex !== null && (
        <ImagePreview image={preview} onClose={() => setViewerIndex(null)} onDelete={() => onDelete([preview.path])}
          navigation={confirming ? undefined : { index: viewerIndex, total, go: view }} />
      )}
    </>
  )
}

function DuplicateGroup({ group, onOpen }: { group: DuplicateImageGroup; onOpen: OpenImage }) {
  const [visible, setVisible] = useState(11)
  return (
    <section className="duplicate-group">
      <div className="duplicate-heading">
        <h3 title={group.representative.path}><Layers size={17} aria-hidden="true" />{basename(group.representative.path)}</h3>
        <span>{t('{0} 张重复图', digits.format(group.duplicates.length))}</span>
      </div>
      <div className="image-grid">
        <ImageCard image={group.representative} representative onOpen={onOpen} />
        {group.duplicates.slice(0, visible).map((image) => <ImageCard key={image.path} image={image} onOpen={onOpen} />)}
      </div>
      {visible < group.duplicates.length && <button className="button secondary" type="button" onClick={() => setVisible(visible + 12)}>{t('显示本组更多图片')}</button>}
    </section>
  )
}

function DedupPreview({ id, onOpen, onClose, onDelete, initialThreshold, retainedOnly, onApply }: DedupPreviewProps) {
  const [threshold, setThreshold] = useState(String(initialThreshold))
  const [query, setQuery] = useState({ threshold: initialThreshold })
  const [result, setResult] = useState<DedupResult | null>(null)
  const [page, setPage] = useState(0)
  const numericThreshold = Number(threshold)
  const valid = threshold !== '' && Number.isInteger(numericThreshold) && numericThreshold >= 0 && numericThreshold <= 64
  const busy = result?.query !== query
  const data = result?.data
  const canDelete = !busy && !result?.error && valid && data?.threshold === numericThreshold
    && data.duplicate_count > 0 && !!data.report_token

  useEffect(() => {
    const controller = new AbortController()
    request<DuplicateReport>(`${taskPath(id)}/duplicates`, { method: 'POST', body: { threshold: query.threshold }, signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setResult({ query, data })
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setResult((previous) => ({ query, data: previous?.data, error: describeError(failure, t('去重分析失败，请重试。')) }))
      })
    return () => controller.abort()
  }, [id, query])

  function applyThreshold(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!valid) return
    setPage(0)
    onApply(numericThreshold)
    setQuery({ threshold: numericThreshold })
  }

  function deleteDuplicates() {
    if (!data || !canDelete) return
    onDelete({
      paths: data.groups.flatMap(group => group.duplicates.map(image => image.path)),
      duplicates: { threshold: data.threshold, report_token: data.report_token },
    })
  }

  return (
    <div className="dedup-view">
      <div className="dedup-intro">
        <h2>{t('pHash 去重预览')}</h2>
        <button className="button secondary" type="button" onClick={onClose}>{retainedOnly ? t('返回保留图片') : t('返回全部图片')}</button>
      </div>
      <form className="threshold-form" onSubmit={applyThreshold}>
        <div className="threshold-slider">
          <label htmlFor="threshold-slider">{t('汉明距离阈值')}</label>
          <div className="range-line"><span>0</span><input id="threshold-slider" type="range" min="0" max="64" value={valid ? numericThreshold : 0} onChange={(event) => setThreshold(event.target.value)} /><span>64</span></div>
        </div>
        <input className="threshold-number" type="number" min="0" max="64" step="1" aria-label={t('阈值数值')} value={threshold} onChange={(event) => setThreshold(event.target.value)} required />
        <button className="button primary" type="submit" disabled={!valid || (busy && numericThreshold === query.threshold)}>
          {busy && <LoaderCircle size={17} className="spin" aria-hidden="true" />}{t('应用阈值')}
        </button>
      </form>
      {busy && <p className="inline-loading compact" role="status"><LoaderCircle className="spin" size={17} aria-hidden="true" />{t('正在计算阈值 {0} 的结果…', query.threshold)}</p>}
      {!busy && result?.error && <Notice>{result.error}</Notice>}
      {data && (
        <div className="dedup-results" aria-busy={busy}>
          <div className="result-strip" aria-live="polite">
            <span>{t('当前结果阈值 ')}<strong>{data.threshold}</strong></span>
            <span>{retainedOnly ? t('参与预览') : t('全部图片')} <strong>{digits.format(data.total)}</strong></span>
            <span>{t('重复图片 ')}<strong>{digits.format(data.duplicate_count)}</strong></span>
            <span>{t('相似分组 ')}<strong>{digits.format(data.groups.length)}</strong></span>
            <button className="button danger-button row-retry" type="button" disabled={!canDelete}
              onClick={deleteDuplicates} title={numericThreshold !== data.threshold ? t('请先应用新阈值') : undefined}>
              <Trash2 size={15} aria-hidden="true" />{t('删除全部重复图（{0}）', digits.format(data.duplicate_count))}
            </button>
          </div>
          {data.groups.length === 0 ? <StatePanel icon={ScanSearch} title={t('当前阈值没有匹配的重复图')} /> : (
            <>
              {data.groups.slice(page * groupPageSize, (page + 1) * groupPageSize).map((group) => (
                <DuplicateGroup key={`${data.threshold}:${group.representative.path}`} group={group} onOpen={onOpen} />
              ))}
              <Pager page={page} pageSize={groupPageSize} count={data.groups.length} onChange={setPage} label={t('相似分组分页')} />
            </>
          )}
        </div>
      )}
    </div>
  )
}

function TaskImages({ task, refresh }: { task: ExtractionTask; refresh: () => void }) {
  const [preview, setPreview] = useState<ImageRecord | null>(null)
  const [dedupThreshold, setDedupThreshold] = useState<number | null>(null)
  const [page, setPage] = useState(0)
  const [selected, setSelected] = useState(() => new Set<string>())
  const [pending, setPending] = useState<ImageDeletionTarget | null>(null)
  const [revision, setRevision] = useState(0)
  const [feedback, setFeedback] = useState('')
  const summary = task.summary
  const retainedOnly = summary?.dedup_threshold != null

  useEffect(() => {
    if (!feedback) return
    const timer = window.setTimeout(() => setFeedback(''), 5000)
    return () => window.clearTimeout(timer)
  }, [feedback])

  function deleted(result: ImageDeletion) {
    const next = new Set(selected)
    for (const path of pending?.paths ?? []) next.delete(path)
    setSelected(next)
    setPending(null)
    setPreview(null)
    setPage(Math.min(page, Math.max(0, Math.ceil(result.remaining / imagePageSize) - 1)))
    setRevision(value => value + 1)
    setFeedback(t('已删除 {0} 张{1}', digits.format(result.images), pending?.duplicates ? t('重复图') : t('图片')))
    refresh()
  }

  return (
    <section className="panel gallery-panel" aria-label={t('任务图片')}>
      <header className="gallery-toolbar">
        <div className="gallery-location">
          <span className="task-type-icon"><FolderOpen size={21} aria-hidden="true" /></span>
          <div>
            <h2 title={task.input_dir}>{basename(task.input_dir)}</h2>
            <code title={task.result_dir || task.output_dir}>{task.result_dir || task.output_dir}</code>
          </div>
        </div>
        {dedupThreshold === null && (
          <button className="button secondary" type="button" onClick={() => setDedupThreshold(summary?.dedup_threshold ?? 3)}>
            <ScanSearch size={17} />{t('pHash 去重')}
          </button>
        )}
      </header>
      {retainedOnly && (
        <div className="gallery-dedup-summary">
          {summary.images_extracted != null && <span>{t('抽帧 ')}<strong>{digits.format(summary.images_extracted)}</strong></span>}
          {summary.duplicates_removed != null && <span>{t('自动去重 ')}<strong>{digits.format(summary.duplicates_removed)}</strong></span>}
          {!!summary.images_deleted && <span>{t('手动删除 ')}<strong>{digits.format(summary.images_deleted)}</strong></span>}
          <span>{t('去重阈值 ')}<strong>{summary.dedup_threshold}</strong></span>
        </div>
      )}
      {feedback && <div role="status" className="gallery-feedback"><CheckCircle2 size={16} />{feedback}</div>}
      {dedupThreshold !== null ? (
        <DedupPreview key={revision} id={task.id} onOpen={setPreview} onClose={() => setDedupThreshold(null)}
          initialThreshold={dedupThreshold} onApply={setDedupThreshold} retainedOnly={retainedOnly} onDelete={setPending} />
      ) : (
        <ImageGrid key={revision} id={task.id} page={page} onPage={setPage} selected={selected}
          onSelect={setSelected} onDelete={paths => setPending({ paths })} confirming={!!pending} />
      )}
      {preview && <ImagePreview image={preview} onClose={() => setPreview(null)} onDelete={() => setPending({ paths: [preview.path] })} />}
      {pending && (
        <ImageDeleteDialog id={task.id} target={pending} onClose={() => setPending(null)} onDeleted={deleted}
          onReanalyze={pending.duplicates ? () => {
            setPending(null)
            setRevision(value => value + 1)
            refresh()
          } : undefined} />
      )}
    </section>
  )
}

function ExtractionList({ tasks, currentId, hidden }: {
  tasks: ExtractionTask[]
  currentId?: string
  hidden: boolean
}) {
  const [query, setQuery] = useState('')
  const search = query.trim().toLowerCase()
  const visible = tasks.filter(task => !search || [task.id, task.input_dir, task.result_dir]
    .some(text => text?.toLowerCase().includes(search)))

  return (
    <section className="panel collection-list extraction-list" aria-label={t('抽帧集合')} hidden={hidden}>
      <div className="collection-header">
        <h2><Folders size={18} aria-hidden="true" />{t('抽帧集合')}<span>{digits.format(tasks.length)}</span></h2>
        <label className="caption-search">
          <Search size={16} aria-hidden="true" />
          <input type="search" value={query} onChange={event => setQuery(event.target.value)}
            placeholder={t('搜索集合')} aria-label={t('搜索抽帧集合')} />
        </label>
      </div>
      <div className="collection-rows">
        {visible.map(task => (
          <div key={task.id} className={task.id === currentId ? 'collection-row current' : 'collection-row'}>
            <a href={`#/gallery/${encodeURIComponent(task.id)}`} aria-current={task.id === currentId ? 'page' : undefined}
              title={`${task.input_dir}\n${formatDate(task.created_at)} · ${task.id}`}>
              <span>
                <strong>{basename(task.input_dir)}</strong>
                <span className="collection-meta">
                  {task.summary?.images_total != null && <span>{t('{0} 张', digits.format(task.summary.images_total))}</span>}
                  <time dateTime={task.created_at}>{formatDate(task.created_at)}</time>
                </span>
              </span>
              <ChevronRight size={16} aria-hidden="true" />
            </a>
          </div>
        ))}
        {!visible.length && <p className="collection-empty">{t('没有匹配的集合')}</p>}
      </div>
    </section>
  )
}

export default function Gallery({ tasks, routeId }: { tasks: TasksState; routeId: string | null }) {
  const compact = useSinglePane()
  const [refreshId, setRefreshId] = useState(0)
  const [pinned, setPinned] = useState<string | null>(null)
  const completed = (tasks.items ?? []).filter((task): task is ExtractionTask =>
    task.task_type === 'video_extract' && task.status === 'succeeded' && !task.deletion_pending)
  const activeId = routeId ?? pinned
  const current = activeId ? completed.find(task => task.id === activeId) : compact ? undefined : completed[0]
  const detailOnly = compact && !!activeId

  // Don't switch collections under a pending selection when polling discovers a new task.
  if (pinned && (routeId || !current)) setPinned(null)

  return (
    <>
      <PageHeading>
        {detailOnly ? (
          <a href="#/gallery" className="collection-back" onClick={() => setPinned(null)}><ArrowLeft size={18} />{t('抽帧集合')}</a>
        ) : <h1>{t('图片阅览')}</h1>}
        <button className="button secondary" type="button" aria-label={t('刷新图片')} onClick={() => {
          tasks.refresh()
          setRefreshId(value => value + 1)
        }}><RefreshCw size={16} />{t('刷新')}</button>
      </PageHeading>
      {tasks.error && <Notice>{tasks.error}</Notice>}
      {!tasks.items && !tasks.error && (
        <p className="inline-loading gallery-loading" role="status"><LoaderCircle className="spin" size={18} />{t('正在读取抽帧集合…')}</p>
      )}
      {tasks.items && (!completed.length ? (
        <div className="panel">
          <StatePanel icon={Files} title={t('还没有完成的抽帧任务')}>
            <a className="button secondary" href="#/tasks">{t('查看抽帧任务')}</a>
          </StatePanel>
        </div>
      ) : (
        <div className={compact ? 'caption-workbench single-pane' : 'caption-workbench'}>
          <ExtractionList tasks={completed} currentId={current?.id} hidden={detailOnly} />
          {current ? (
            <div className="gallery-detail" onClick={() => { if (!routeId && !pinned) setPinned(current.id) }}>
              <TaskImages key={`${current.id}:${refreshId}`} task={current} refresh={tasks.refresh} />
            </div>
          ) : routeId && (
            <div className="panel">
              <StatePanel icon={Files} title={t('未找到对应的抽帧集合')}>
                <a className="button secondary" href="#/gallery">{t('返回抽帧集合')}</a>
              </StatePanel>
            </div>
          )}
        </div>
      ))}
    </>
  )
}
