import { useEffect, useState, type SubmitEvent } from 'react'
import { ChevronLeft, ChevronRight, Files, FolderOpen, Images, Layers, LoaderCircle, ScanSearch } from 'lucide-react'
import { describeError, request, taskPath } from './api'
import { basename, Dialog, digits, formatDate, Notice, StatePanel } from './components'
import type { Task, TasksState } from './tasks.types'

interface ImageRecord {
  path: string
  url: string
  video: string
  phash: string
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

interface ImageGridProps extends GalleryViewProps {
  page: number
  onPage: (page: number) => void
}

interface DedupPreviewProps extends GalleryViewProps {
  initialThreshold: number
  onClose: () => void
}

const imagePageSize = 60
const groupPageSize = 8

function Pager({ page, count, pageSize, onChange, label }: PagerProps) {
  const pages = Math.ceil(count / pageSize)
  if (pages <= 1) return null

  return (
    <nav className="pager" aria-label={label}>
      <button className="button secondary" type="button" disabled={page <= 0} onClick={() => onChange(page - 1)}><ChevronLeft size={16} aria-hidden="true" />上一页</button>
      <span>第 {page + 1} / {pages} 页</span>
      <button className="button secondary" type="button" disabled={page + 1 >= pages} onClick={() => onChange(page + 1)}>下一页<ChevronRight size={16} aria-hidden="true" /></button>
    </nav>
  )
}

function ImageCard({ image, onOpen, representative = false }: { image: ImageRecord; onOpen: OpenImage; representative?: boolean }) {
  const filename = basename(image.path)
  return (
    <button className="image-card" type="button" aria-label={`预览 ${image.video} 的 ${filename}`} onClick={() => onOpen(image)}>
      <span className="image-thumb">
        <img src={image.url} alt="" loading="lazy" decoding="async" />
        {representative && <span className="image-badge representative">保留图</span>}
        {image.distance != null && <span className="image-badge">距离 {image.distance}</span>}
      </span>
      <span className="image-caption">
        <strong title={filename}>{filename}</strong>
        <span title={image.video}>{image.video}</span>
      </span>
    </button>
  )
}

function ImagePreview({ image, onClose }: { image: ImageRecord; onClose: () => void }) {
  return (
    <Dialog title={basename(image.path)} onClose={onClose} className="preview-dialog">
      <div className="preview-photo"><img src={image.url} alt={`${image.video} · ${basename(image.path)}`} /></div>
      <div className="dialog-body">
        <dl className="details-list">
          <dt>来源视频</dt><dd>{image.video}</dd>
          <dt>文件路径</dt><dd><code>{image.path}</code></dd>
          <dt>pHash</dt><dd><code>{image.phash}</code></dd>
          <dt>标签</dt><dd>{image.tags.length ? image.tags.join('、') : '暂无标签'}</dd>
          {image.distance != null && <><dt>汉明距离</dt><dd>{image.distance}</dd></>}
        </dl>
      </div>
    </Dialog>
  )
}

function ImageGrid({ id, onOpen, page, onPage, retainedOnly }: ImageGridProps) {
  const [attempt, setAttempt] = useState(0)
  const [response, setResponse] = useState<ImageResponse | null>(null)
  const current = response?.page === page && response.attempt === attempt ? response : null

  useEffect(() => {
    const controller = new AbortController()
    request<ImageList>(`${taskPath(id)}/images?offset=${page * imagePageSize}&limit=${imagePageSize}`, { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setResponse({ page, attempt, data })
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setResponse({ page, attempt, error: describeError(failure, '无法读取图片，请重试。') })
      })
    return () => controller.abort()
  }, [id, page, attempt])

  if (!current) return <p className="inline-loading gallery-loading" role="status"><LoaderCircle className="spin" size={18} aria-hidden="true" />正在读取图片…</p>
  if ('error' in current) {
    return <div className="gallery-error"><Notice>{current.error}</Notice><button className="button secondary" type="button" onClick={() => setAttempt(attempt + 1)}>重试</button></div>
  }
  const { items, total } = current.data
  if (!items.length) return <StatePanel icon={Images} title="该任务没有导出的图片" />

  return (
    <div className="gallery-content">
      <div className="panel-heading gallery-subheading"><h2>{retainedOnly ? '保留图片' : '全部图片'}</h2><span>{digits.format(total)} 张</span></div>
      <div className="image-grid">{items.map((image) => <ImageCard key={image.path} image={image} onOpen={onOpen} />)}</div>
      <Pager page={page} pageSize={imagePageSize} count={total} onChange={onPage} label="图片分页" />
    </div>
  )
}

function DuplicateGroup({ group, onOpen }: { group: DuplicateImageGroup; onOpen: OpenImage }) {
  const [visible, setVisible] = useState(11)
  return (
    <section className="duplicate-group">
      <div className="duplicate-heading">
        <h3 title={group.representative.path}><Layers size={17} aria-hidden="true" />{basename(group.representative.path)}</h3>
        <span>{digits.format(group.duplicates.length)} 张重复图</span>
      </div>
      <div className="image-grid">
        <ImageCard image={group.representative} representative onOpen={onOpen} />
        {group.duplicates.slice(0, visible).map((image) => <ImageCard key={image.path} image={image} onOpen={onOpen} />)}
      </div>
      {visible < group.duplicates.length && <button className="button secondary" type="button" onClick={() => setVisible(visible + 12)}>显示本组更多图片</button>}
    </section>
  )
}

function DedupPreview({ id, onOpen, onClose, initialThreshold, retainedOnly }: DedupPreviewProps) {
  const [threshold, setThreshold] = useState(String(initialThreshold))
  const [query, setQuery] = useState({ threshold: initialThreshold })
  const [result, setResult] = useState<DedupResult | null>(null)
  const [page, setPage] = useState(0)
  const numericThreshold = Number(threshold)
  const valid = threshold !== '' && Number.isInteger(numericThreshold) && numericThreshold >= 0 && numericThreshold <= 64
  const busy = result?.query !== query
  const data = result?.data

  useEffect(() => {
    const controller = new AbortController()
    request<DuplicateReport>(`${taskPath(id)}/duplicates`, { method: 'POST', body: { threshold: query.threshold }, signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setResult({ query, data })
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setResult((previous) => ({ query, data: previous?.data, error: describeError(failure, '去重分析失败，请重试。') }))
      })
    return () => controller.abort()
  }, [id, query])

  function applyThreshold(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!valid) return
    setPage(0)
    setQuery({ threshold: numericThreshold })
  }

  return (
    <div className="dedup-view">
      <div className="dedup-intro">
        <h2>pHash 去重预览</h2>
        <button className="button secondary" type="button" onClick={onClose}>{retainedOnly ? '返回保留图片' : '返回全部图片'}</button>
      </div>
      <form className="threshold-form" onSubmit={applyThreshold}>
        <div className="threshold-slider">
          <label htmlFor="threshold-slider">汉明距离阈值</label>
          <div className="range-line"><span>0</span><input id="threshold-slider" type="range" min="0" max="64" value={valid ? numericThreshold : 0} onChange={(event) => setThreshold(event.target.value)} /><span>64</span></div>
        </div>
        <input className="threshold-number" type="number" min="0" max="64" step="1" aria-label="阈值数值" value={threshold} onChange={(event) => setThreshold(event.target.value)} required />
        <button className="button primary" type="submit" disabled={!valid || (busy && numericThreshold === query.threshold)}>
          {busy && <LoaderCircle size={17} className="spin" aria-hidden="true" />}应用阈值
        </button>
      </form>
      {busy && <p className="inline-loading compact" role="status"><LoaderCircle className="spin" size={17} aria-hidden="true" />正在计算阈值 {query.threshold} 的结果…</p>}
      {!busy && result?.error && <Notice>{result.error}</Notice>}
      {data && (
        <div className="dedup-results" aria-busy={busy}>
          <div className="result-strip" aria-live="polite">
            <span>当前结果阈值 <strong>{data.threshold}</strong></span>
            <span>{retainedOnly ? '参与预览' : '全部图片'} <strong>{digits.format(data.total)}</strong></span>
            <span>重复图片 <strong>{digits.format(data.duplicate_count)}</strong></span>
            <span>相似分组 <strong>{digits.format(data.groups.length)}</strong></span>
          </div>
          {data.groups.length === 0 ? <StatePanel icon={ScanSearch} title="当前阈值没有匹配的重复图" /> : (
            <>
              {data.groups.slice(page * groupPageSize, (page + 1) * groupPageSize).map((group) => (
                <DuplicateGroup key={`${data.threshold}:${group.representative.path}`} group={group} onOpen={onOpen} />
              ))}
              <Pager page={page} pageSize={groupPageSize} count={data.groups.length} onChange={setPage} label="相似分组分页" />
            </>
          )}
        </div>
      )}
    </div>
  )
}

function TaskImages({ task }: { task: Task }) {
  const [preview, setPreview] = useState<ImageRecord | null>(null)
  const [debug, setDebug] = useState(false)
  const [page, setPage] = useState(0)
  const summary = task.summary
  const retainedOnly = summary?.dedup_threshold != null
  return (
    <section className="panel gallery-panel" aria-label="任务图片">
      <div className="gallery-toolbar">
        <div className="gallery-location">
          <span className="task-type-icon"><FolderOpen size={21} aria-hidden="true" /></span>
          <div><strong>{basename(task.input_dir)}</strong><code title={task.result_dir || task.output_dir}>{task.result_dir || task.output_dir}</code></div>
        </div>
        {!debug && <button className="button secondary" type="button" onClick={() => setDebug(true)}><ScanSearch size={18} aria-hidden="true" />pHash 去重</button>}
      </div>
      {retainedOnly && (
        <div className="gallery-dedup-summary">
          {summary.images_extracted != null && <span>抽帧 <strong>{digits.format(summary.images_extracted)}</strong> 张</span>}
          {summary.duplicates_removed != null && <span>已删除 <strong>{digits.format(summary.duplicates_removed)}</strong> 张重复图</span>}
          <span>自动去重阈值 <strong>{summary.dedup_threshold}</strong></span>
        </div>
      )}
      {debug ? (
        <DedupPreview id={task.id} onOpen={setPreview} onClose={() => setDebug(false)} initialThreshold={summary?.dedup_threshold ?? 3} retainedOnly={retainedOnly} />
      ) : (
        <ImageGrid id={task.id} onOpen={setPreview} page={page} onPage={setPage} retainedOnly={retainedOnly} />
      )}
      {preview && <ImagePreview image={preview} onClose={() => setPreview(null)} />}
    </section>
  )
}

export default function Gallery({ tasks, routeId }: { tasks: TasksState; routeId: string | null }) {
  const completed = (tasks.items || []).filter((task) => task.task_type === 'video_extract' && task.status === 'succeeded' && !task.deletion_pending)
  const current = routeId ? completed.find((task) => task.id === routeId) : completed[0]

  return (
    <>
      <header className="page-heading">
        <h1>图片阅览</h1>
        {completed.length > 0 && (
          <label className="gallery-select"><span>抽帧任务</span>
            <select value={current?.id || ''} onChange={(event) => { window.location.hash = `/gallery/${event.target.value}` }}>
              {!current && <option value="" disabled>选择完成的任务</option>}
              {completed.map((task) => <option value={task.id} key={task.id}>{basename(task.input_dir)} · {formatDate(task.created_at)} · {task.id.slice(0, 8)}</option>)}
            </select>
          </label>
        )}
      </header>
      {tasks.error && <Notice>{tasks.error}</Notice>}
      {current ? <TaskImages key={current.id} task={current} /> : (
        <div className="panel">
          {!tasks.items && !tasks.error ? <p className="inline-loading gallery-loading" role="status"><LoaderCircle className="spin" size={18} aria-hidden="true" />正在读取任务…</p> : (
            <StatePanel icon={Files} title={routeId ? '该任务暂无可阅览的结果' : '还没有完成的抽帧任务'}>
              <a className="button secondary" href="#/tasks">查看抽帧任务</a>
            </StatePanel>
          )}
        </div>
      )}
    </>
  )
}
