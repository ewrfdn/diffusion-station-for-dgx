import { useEffect, useRef, useState, type SubmitEvent } from 'react'
import { ArrowRight, CircleCheck, Clock3, Film, FolderOpen, Image, Info, LoaderCircle, Plus, RefreshCw, Sparkles, Trash2, TriangleAlert } from 'lucide-react'
import { ApiError, describeError, request, taskPath } from './api'
import { basename, Dialog, digits, formatDate, Notice, StatePanel, Status } from './components'
import DirectoryPicker, { type DirectoryListing } from './DirectoryPicker'
import CaptionDetails from './CaptionDetails'
import { TaskArt } from './MetricArt'
import type { CaptionReference, Task, TasksState } from './tasks.types'
import type { Model, PromptTemplate, Provider } from './llm.types'

type ReferenceDraft = CaptionReference & { id: number }
type ModelOption = Model & { providerName: string }
type PickerTarget = { type: 'input' } | { type: 'output' } | { type: 'reference'; refId: number; current: string }

interface RetryResult {
  id: string
  name: string
  error?: string
}

interface TaskDetailsProps {
  onTaskChanged: () => void
  task: Task
  onClose: () => void
  onRetry: () => void
  onDelete: () => void
  retrying: boolean
  feedback: RetryResult | null
}

interface DeleteTaskProps {
  task: Task
  remove: TasksState['remove']
  onClose: () => void
  onDeleted: () => void
}

const active = (task: Task) => !task.deletion_pending && (task.status === 'pending' || task.status === 'running')
const isExtraction = (task: Task) => task.task_type === 'video_extract'
const isCaption = (task: Task) => task.task_type === 'image_caption'
const canRetry = (task: Task) => (isExtraction(task) || isCaption(task)) && task.status === 'failed' && !task.deletion_pending

function referencePreviewUrl(source: string) {
  const trimmed = source.trim()
  if (!trimmed) return null
  if (/^https?:\/\//i.test(trimmed)) return trimmed
  return `/api/files/preview?path=${encodeURIComponent(trimmed)}`
}

export function useTasks(): TasksState {
  const [items, setItems] = useState<Task[] | null>(null)
  const [error, setError] = useState('')
  const [refreshId, setRefreshId] = useState(0)
  const [retrying, setRetrying] = useState(() => new Set<string>())
  const retryRequests = useRef(new Set<string>())
  const polling = useRef<AbortController>(null)

  useEffect(() => {
    const controller = new AbortController()
    polling.current = controller
    let timer: number | undefined

    async function load() {
      let nextPoll = 12000
      try {
        const result = await request<{ items: Task[] }>('/tasks', { signal: controller.signal })
        if (controller.signal.aborted) return
        setItems(result.items)
        setError('')
        if (result.items.some(active)) nextPoll = 2500
      } catch (failure) {
        if (controller.signal.aborted) return
        setError(describeError(failure, '无法读取任务，请重试。'))
      }
      timer = window.setTimeout(load, nextPoll)
    }

    load()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [refreshId])

  function refresh() {
    polling.current?.abort()
    setRefreshId((previous) => previous + 1)
  }

  function add(task: Task) {
    setItems((previous) => [task, ...(previous || []).filter((item) => item.id !== task.id)])
    refresh()
  }

  async function retry(id: string) {
    const requests = retryRequests.current
    if (requests.has(id)) return null
    requests.add(id)
    setRetrying(new Set(requests))
    try {
      const task = await request<Task>(`${taskPath(id)}/retry`, { method: 'POST' })
      setItems((previous) => previous?.map((item) => item.id === id ? task : item) ?? [task])
      return task
    } finally {
      refresh()
      requests.delete(id)
      setRetrying(new Set(requests))
    }
  }

  async function remove(id: string) {
    try {
      await request(taskPath(id), { method: 'DELETE' })
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 404)) throw error
    } finally {
      refresh()
    }
    setItems((previous) => previous?.filter((item) => item.id !== id) ?? null)
  }

  return { items, error, refresh, add, retry, retrying, remove }
}

function ReferenceThumbnail({ source }: { source: string }) {
  const [failedUrl, setFailedUrl] = useState<string | null>(null)
  const url = referencePreviewUrl(source)
  if (!url || failedUrl === url) {
    return (
      <span className="ref-thumb-placeholder" aria-hidden="true">
        <Image size={18} />
      </span>
    )
  }
  return (
    <img
      className="ref-thumb-img"
      src={url}
      alt="参考图预览"
      onError={() => setFailedUrl(url)}
    />
  )
}

const taskLabels = { video_extract: '抽帧任务', image_caption: '标注任务' }

function CreateTask({ taskType, onClose, onCreated }: {
  taskType: Task['task_type']
  onClose: () => void
  onCreated: (task: Task) => void
}) {
  const [input, setInput] = useState('')
  const [selectedOutput, setSelectedOutput] = useState('')
  const [defaultOutput, setDefaultOutput] = useState<string | null>(null)
  const [interval, setIntervalValue] = useState('30')

  // Caption task form state
  const [templates, setTemplates] = useState<PromptTemplate[] | null>(null)
  const [models, setModels] = useState<ModelOption[] | null>(null)
  const [metaError, setMetaError] = useState('')
  const [templateId, setTemplateId] = useState('')
  const [modelId, setModelId] = useState('')
  const [concurrency, setConcurrency] = useState('4')
  const [overwrite, setOverwrite] = useState(false)
  const [references, setReferences] = useState<ReferenceDraft[]>([])
  const nextRefId = useRef(1)

  const [picker, setPicker] = useState<PickerTarget | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const output = selectedOutput || defaultOutput || ''
  const frameInterval = Number(interval)
  const hasInterval = Number.isInteger(frameInterval) && frameInterval >= 1 && frameInterval <= 1000000
  const concurrencyNum = Number(concurrency)
  const hasConcurrency = Number.isInteger(concurrencyNum) && concurrencyNum >= 1 && concurrencyNum <= 16
  const validReferences = references.every((ref) => ref.source.trim().length > 0)

  useEffect(() => {
    if (taskType !== 'video_extract') return
    const controller = new AbortController()
    request<DirectoryListing>('/directories?kind=output', { signal: controller.signal })
      .then(({ directories }) => {
        if (!controller.signal.aborted) setDefaultOutput(directories[0]?.path || '')
      })
      .catch(() => {
        if (!controller.signal.aborted) setDefaultOutput('')
      })
    return () => controller.abort()
  }, [taskType])

  useEffect(() => {
    if (taskType !== 'image_caption' || (templates !== null && models !== null)) return
    const controller = new AbortController()
    const options = { signal: controller.signal }
    Promise.all([request<PromptTemplate[]>('/prompt-templates', options), request<Provider[]>('/llm/providers', options)])
      .then(([tplList, providerList]) => {
        if (controller.signal.aborted) return
        setTemplates(tplList)
        const activeModels = providerList
          .filter((provider) => provider.status === 'enabled')
          .flatMap((provider) => provider.models
            .filter((model) => model.status !== 'disabled')
            .map((model) => ({ ...model, providerName: provider.name })))
        setModels(activeModels)
        setMetaError('')
        if (tplList.length > 0) {
          setTemplateId((prev) => prev || String(tplList[0].id))
        }
        const defaultModel = activeModels.find((model) => model.status === 'default') || activeModels[0]
        if (defaultModel) {
          setModelId((prev) => prev || String(defaultModel.id))
        }
      })
      .catch((failure) => {
        if (!controller.signal.aborted) {
          setMetaError(describeError(failure, '读取提示词模板或模型配置失败。'))
        }
      })
    return () => controller.abort()
  }, [taskType, templates, models])

  function addReference() {
    if (references.length >= 20) return
    const id = nextRefId.current++
    setReferences((current) => [...current, { id, description: '', source: '' }])
  }

  function updateReference(id: number, field: keyof CaptionReference, value: string) {
    setReferences((current) => current.map((item) => item.id === id ? { ...item, [field]: value } : item))
  }

  function removeReference(id: number) {
    setReferences((current) => current.filter((item) => item.id !== id))
  }

  const canSubmit = taskType === 'video_extract'
    ? Boolean(input && output && hasInterval)
    : Boolean(input && templateId && modelId && hasConcurrency && validReferences)

  async function createTask(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || !canSubmit) return
    setError('')
    setBusy(true)
    try {
      const body = taskType === 'video_extract'
        ? { input_dir: input, output_dir: output, task_type: 'video_extract', params: { frame_interval: frameInterval } }
        : {
          task_type: 'image_caption',
          input_dir: input,
          params: {
            template_id: Number(templateId),
            model_id: Number(modelId),
            concurrency: concurrencyNum,
            overwrite,
            references: references.map(({ description, source }) => ({ description, source })),
          },
        }
      const task = await request<Task>('/tasks', { method: 'POST', body })
      onCreated(task)
    } catch (failure) {
      setError(describeError(failure, '创建失败，请重试。'))
      setBusy(false)
    }
  }

  function choose(path: string) {
    if (!picker) return
    if (picker.type === 'input') setInput(path)
    else if (picker.type === 'output') setSelectedOutput(path)
    else if (picker.type === 'reference') updateReference(picker.refId, 'source', path)
    setPicker(null)
  }

  return (
    <>
      <Dialog
        title={`新建${taskLabels[taskType]}`}
        className={taskType === 'image_caption' ? 'caption-create-dialog' : ''}
        onClose={onClose}
        busy={busy}
      >
        <form onSubmit={createTask}>
          <div className="dialog-body task-form">
            {error && <Notice>{error}</Notice>}
            {taskType === 'image_caption' && metaError && <Notice>{metaError}</Notice>}

            <div className="field">
              <label htmlFor="input-directory">{taskType === 'video_extract' ? '输入目录' : '标注目录'}</label>
              <div className="path-field">
                <input
                  id="input-directory"
                  readOnly
                  value={input}
                  placeholder={taskType === 'video_extract' ? '选择视频目录（含子目录）' : '选择图片目录（含子目录）'}
                  aria-describedby={taskType === 'image_caption' ? 'input-directory-help' : undefined}
                />
                <button type="button" className="button secondary" disabled={busy} onClick={() => setPicker({ type: 'input' })}>
                  <FolderOpen size={17} aria-hidden="true" />浏览<span className="sr-only">目录</span>
                </button>
              </div>
              {taskType === 'image_caption' && (
                <span className="field-help" id="input-directory-help">支持 JPG、PNG、WebP，标注写入同名 JSON 的 caption 字段。</span>
              )}
            </div>

            {taskType === 'video_extract' ? (
              <>
                <div className="field">
                  <label htmlFor="output-directory">输出目录</label>
                  <div className="path-field">
                    <input id="output-directory" readOnly value={output} placeholder={defaultOutput === null ? '正在读取默认目录…' : '选择输出目录'} aria-describedby="output-directory-help" />
                    <button type="button" className="button secondary" disabled={busy} onClick={() => setPicker({ type: 'output' })}>
                      <FolderOpen size={17} aria-hidden="true" />浏览<span className="sr-only">输出目录</span>
                    </button>
                  </div>
                  <span className="field-help" id="output-directory-help">每个任务单独创建子目录。</span>
                </div>
                <div className="field">
                  <label htmlFor="frame-interval">抽帧间隔</label>
                  <span className="unit-input">
                    <input id="frame-interval" type="number" min="1" max="1000000" step="1" required value={interval} onChange={(event) => setIntervalValue(event.target.value)} />
                    <span>帧</span>
                  </span>
                </div>
              </>
            ) : (
              <>
                <div className="caption-form-grid">
                  <div className="field">
                    <label htmlFor="caption-template">提示词模板</label>
                    {templates === null ? (
                      <input id="caption-template" readOnly value="正在读取模板…" />
                    ) : templates.length > 0 ? (
                      <select id="caption-template" value={templateId} onChange={(event) => setTemplateId(event.target.value)} disabled={busy}>
                        {templates.map((tpl) => (
                          <option key={tpl.id} value={String(tpl.id)}>
                            {tpl.name} · {tpl.role === 'user' ? '用户' : '系统'}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <div className="field-empty-hint">
                        还没有提示词模板，请先前往 <a className="text-link" href="#/prompts" onClick={onClose}>提示词模板</a> 新建。
                      </div>
                    )}
                  </div>

                  <div className="field">
                    <label htmlFor="caption-model">标注模型</label>
                    {models === null ? (
                      <input id="caption-model" readOnly value="正在读取模型…" />
                    ) : models.length > 0 ? (
                      <select id="caption-model" value={modelId} onChange={(event) => setModelId(event.target.value)} disabled={busy}>
                        {models.map((model) => (
                          <option key={model.id} value={String(model.id)}>
                            {model.name} · {model.providerName}{model.status === 'default' ? '（默认）' : ''}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <div className="field-empty-hint">
                        还没有可用模型，请先前往 <a className="text-link" href="#/models" onClick={onClose}>模型管理</a> 配置。
                      </div>
                    )}
                  </div>
                </div>

                <div className="caption-form-grid">
                  <div className="field">
                    <label htmlFor="caption-concurrency">并发请求数</label>
                    <span className="unit-input">
                      <input
                        id="caption-concurrency"
                        type="number"
                        min="1"
                        max="16"
                        step="1"
                        required
                        value={concurrency}
                        disabled={busy}
                        onChange={(event) => setConcurrency(event.target.value)}
                      />
                      <span>个</span>
                    </span>
                  </div>

                  <div className="field caption-checkbox-field">
                    <label className="checkbox-label">
                      <input
                        type="checkbox"
                        checked={overwrite}
                        disabled={busy}
                        onChange={(event) => setOverwrite(event.target.checked)}
                      />
                      <span>覆盖已有的 caption</span>
                    </label>
                  </div>
                </div>

                <section className="ref-editor-section" aria-label="人物参考图">
                  <header className="provider-heading">
                    <div>
                      <h3>人物参考图（可选）</h3>
                    </div>
                    <button className="button secondary" type="button" disabled={busy || references.length >= 20} onClick={addReference}>
                      <Plus size={16} aria-hidden="true" />添加参考图
                    </button>
                  </header>

                  {references.map((ref, idx) => (
                    <div className="ref-editor-row" key={ref.id}>
                      <div className="ref-thumb-box">
                        <ReferenceThumbnail source={ref.source} />
                      </div>
                      <div className="ref-editor-fields">
                        <div className="path-field">
                          <input
                            value={ref.source}
                            disabled={busy}
                            placeholder="图片链接或本地路径"
                            aria-label={`参考图 ${idx + 1} 路径或链接`}
                            onChange={(event) => updateReference(ref.id, 'source', event.target.value)}
                            required
                            maxLength={2048}
                          />
                          <button
                            type="button"
                            className="button secondary"
                            disabled={busy}
                            onClick={() => setPicker({ type: 'reference', refId: ref.id, current: ref.source })}
                          >
                            <FolderOpen size={16} aria-hidden="true" />本地图片
                          </button>
                        </div>
                        <input
                          value={ref.description}
                          disabled={busy}
                          placeholder="参考图说明（可选）"
                          aria-label={`参考图 ${idx + 1} 说明`}
                          onChange={(event) => updateReference(ref.id, 'description', event.target.value)}
                          maxLength={500}
                        />
                      </div>
                      <button
                        className="icon-button"
                        type="button"
                        disabled={busy}
                        aria-label={`移除参考图 ${idx + 1}`}
                        title="移除参考图"
                        onClick={() => removeReference(ref.id)}
                      >
                        <Trash2 size={17} aria-hidden="true" />
                      </button>
                    </div>
                  ))}
                </section>
              </>
            )}
          </div>
          <div className="dialog-actions">
            <button className="button secondary" type="button" onClick={onClose} disabled={busy}>取消</button>
            <button className="button primary" type="submit" disabled={busy || !canSubmit}>
              {busy && <LoaderCircle size={17} className="spin" aria-hidden="true" />}{busy ? '正在创建…' : '创建任务'}
            </button>
          </div>
        </form>
      </Dialog>
      {picker && (
        <DirectoryPicker
          kind={picker.type === 'output' ? 'output' : 'input'}
          mode={picker.type === 'reference' ? 'file' : 'directory'}
          initialPath={picker.type === 'input' ? input : picker.type === 'output' ? output : (picker.current && !/^https?:\/\//i.test(picker.current) ? picker.current : '')}
          onChoose={choose}
          onClose={() => setPicker(null)}
        />
      )}
    </>
  )
}

function RetryButton({ busy, className, onClick }: { busy: boolean; className: string; onClick: () => void }) {
  const Icon = busy ? LoaderCircle : RefreshCw
  return (
    <button className={`button ${className}`} type="button" onClick={onClick} disabled={busy}>
      <Icon size={16} className={busy ? 'spin' : undefined} aria-hidden="true" />{busy ? '正在提交…' : '重试'}
    </button>
  )
}

function RetryFeedback({ feedback }: { feedback: RetryResult }) {
  if (feedback.error) return <Notice>任务「{feedback.name}」重试失败。{feedback.error}</Notice>
  return (
    <div className="task-retry-feedback" role="status">
      <CircleCheck size={18} aria-hidden="true" /><span>任务「{feedback.name}」已重新排队。</span>
    </div>
  )
}

function TaskDetails({ task, onClose, onRetry, onDelete, retrying, feedback, onTaskChanged }: TaskDetailsProps) {
  const notice = feedback && <RetryFeedback feedback={feedback} />
  const actions = (
    <div className="dialog-actions">
      <button className="button secondary" type="button" onClick={onClose}>关闭</button>
      {canRetry(task) && <RetryButton busy={retrying} className="primary" onClick={onRetry} />}
      <button className="button danger-button" type="button" disabled={task.status === 'running' || retrying} onClick={onDelete}>
        <Trash2 size={16} aria-hidden="true" />删除任务
      </button>
    </div>
  )

  if (isCaption(task)) {
    return <CaptionDetails task={task} onClose={onClose} notice={notice} actions={actions} onTaskChanged={onTaskChanged} />
  }

  const summary = task.summary
  const automaticallyDeduplicated = task.status === 'succeeded' && summary?.dedup_threshold != null
  return (
    <Dialog title="任务详情" onClose={onClose}>
      <div className="dialog-body task-details">
        {notice}
        {summary?.error && <Notice>{summary.error}</Notice>}
        <dl className="details-list">
          <dt>状态</dt><dd><Status status={task.deletion_pending ? 'deletion_pending' : task.status} /></dd>
          <dt>任务 ID</dt><dd><code>{task.id}</code></dd>
          <dt>输入目录</dt><dd><code>{task.input_dir}</code></dd>
          <dt>输出目录</dt><dd><code>{task.output_dir}</code></dd>
          {task.result_dir && <><dt>结果目录</dt><dd><code>{task.result_dir}</code></dd></>}
          <dt>创建人</dt><dd>{task.created_by}</dd>
          {isExtraction(task) && <><dt>抽帧间隔</dt><dd>{digits.format(task.params.frame_interval)} 帧</dd></>}
          <dt>创建时间</dt><dd>{formatDate(task.created_at)}</dd>
          <dt>开始时间</dt><dd>{formatDate(task.started_at)}</dd>
          <dt>结束时间</dt><dd>{formatDate(task.finished_at)}</dd>
          {summary?.videos_total != null && <><dt>已处理视频</dt><dd>{summary.videos_processed} / {summary.videos_total}</dd></>}
          {automaticallyDeduplicated && summary.images_extracted != null && <><dt>抽帧总数</dt><dd>{digits.format(summary.images_extracted)} 张</dd></>}
          {automaticallyDeduplicated && summary.duplicates_removed != null && <><dt>删除重复图</dt><dd>{digits.format(summary.duplicates_removed)} 张</dd></>}
          {!!summary?.images_deleted && <><dt>手动删除</dt><dd>{digits.format(summary.images_deleted)} 张</dd></>}
          {summary?.images_total != null && <><dt>{automaticallyDeduplicated ? '保留图片' : '图片数量'}</dt><dd>{digits.format(summary.images_total)} 张</dd></>}
          {automaticallyDeduplicated && <><dt>自动去重阈值</dt><dd>{summary.dedup_threshold}</dd></>}
        </dl>
        {summary?.errors && summary.errors.length > 0 && (
          <div className="task-errors">
            <h3>处理记录</h3>
            <ul>
              {summary.errors.map((error, index) => (
                <li key={index}>
                  {typeof error === 'string' ? error : <>{error.video && <strong>{error.video} · </strong>}{error.error || error.message || JSON.stringify(error)}</>}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
      {actions}
    </Dialog>
  )
}

function DeleteTask({ task, remove, onClose, onDeleted }: DeleteTaskProps) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const name = basename(task.input_dir)

  async function confirm() {
    setBusy(true)
    setError('')
    try {
      await remove(task.id)
      onDeleted()
    } catch (failure) {
      setError(describeError(failure, '删除失败，请重试。'))
      setBusy(false)
    }
  }

  return (
    <Dialog title="删除任务" onClose={onClose} busy={busy}>
      <div className="dialog-body delete-task-body">
        {isExtraction(task) ? (
          <>
            <p>删除任务「{name}」会永久移除任务记录和该任务的输出文件夹。</p>
            <p className="muted">{task.result_dir || <><code>{task.output_dir}</code> 下的 <code>{task.id}</code> 子目录</>}</p>
          </>
        ) : isCaption(task) ? (
          <>
            <p>删除标注任务「{name}」会永久移除任务记录、参考图快照和模型调用记录。</p>
            <p className="muted">不会改动已写入磁盘的同名 json 标注文件和参考图原文件。</p>
          </>
        ) : <p>删除任务「{name}」会永久移除这条任务记录。</p>}
        {error && <Notice>{error}</Notice>}
      </div>
      <div className="dialog-actions">
        <button className="button secondary" type="button" disabled={busy} onClick={onClose}>取消</button>
        <button className="button danger-button" type="button" disabled={busy || task.status === 'running'} onClick={confirm}>
          {busy ? '正在删除…' : '确认删除'}
        </button>
      </div>
    </Dialog>
  )
}

function TaskProgressCell({ task }: { task: Task }) {
  if (isExtraction(task)) {
    return `${digits.format(task.params.frame_interval)} 帧`
  }
  if (!isCaption(task)) return '—'
  const summary = task.summary
  const total = summary?.images_total ?? 0
  const done = (summary?.succeeded ?? 0) + (summary?.skipped ?? 0) + (summary?.failed ?? 0)
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0
  return (
    <div className="task-progress-cell">
      <div className="task-progress-top">
        <span>{total > 0 ? `${digits.format(done)} / ${digits.format(total)}` : `并发 ${task.params?.concurrency ?? 4}`}</span>
        {total > 0 && <span className="muted">并发 {task.params?.concurrency ?? 4}</span>}
      </div>
      {total > 0 && (
        <div className="progress-bar" aria-hidden="true">
          <span style={{ width: `${pct}%` }} />
        </div>
      )}
    </div>
  )
}

function TaskResultCell({ task }: { task: Task }) {
  if (isExtraction(task)) {
    return task.status === 'succeeded' && task.summary?.images_total != null
      ? `${digits.format(task.summary.images_total)} 张`
      : '—'
  }
  if (!isCaption(task)) return '—'
  const summary = task.summary
  if (!summary || summary.images_total == null) return '—'
  const hitRate = (summary.input_tokens ?? 0) > 0 ? `${Math.round((summary.cache_hit_rate ?? 0) * 100)}%` : null
  return (
    <div className="task-result-cell">
      <span>
        {digits.format(summary.succeeded ?? 0)} 成功
        {summary.skipped ? ` · ${digits.format(summary.skipped)} 跳过` : ''}
        {summary.failed ? ` · ${digits.format(summary.failed)} 失败` : ''}
        {summary.deleted ? ` · ${digits.format(summary.deleted)} 已软删` : ''}
      </span>
      {hitRate && <span className="cache-badge">缓存 {hitRate}</span>}
    </div>
  )
}

const filters = [
  { id: 'all', label: '全部任务', icon: Film },
  { id: 'active', label: '进行中', icon: Clock3 },
  { id: 'succeeded', label: '已完成', icon: CircleCheck },
  { id: 'failed', label: '失败', icon: TriangleAlert },
] as const
type Filter = typeof filters[number]['id']

export default function Tasks({ tasks, taskType }: { tasks: TasksState; taskType: Task['task_type'] }) {
  const isFrameTask = taskType === 'video_extract'
  const label = taskLabels[taskType]
  const [filter, setFilter] = useState<Filter>('all')
  const [create, setCreate] = useState(false)
  const [details, setDetails] = useState<string | null>(null)
  const [retryFeedback, setRetryFeedback] = useState<RetryResult | null>(null)
  const [toDelete, setToDelete] = useState<Task | null>(null)
  const [deletedName, setDeletedName] = useState('')
  const items = tasks.items?.filter((task) => task.task_type === taskType) ?? []
  const filtered = {
    all: items,
    active: items.filter(active),
    succeeded: items.filter((task) => task.status === 'succeeded'),
    failed: items.filter((task) => task.status === 'failed'),
  }
  const visible = filtered[filter]
  const currentTask = items.find((task) => task.id === details)
  const deleteTask = items.find((task) => task.id === toDelete?.id) ?? toDelete

  async function retryTask(task: Task) {
    setRetryFeedback(null)
    const feedback = { id: task.id, name: basename(task.input_dir) }
    try {
      const retried = await tasks.retry(task.id)
      if (!retried) return
      setFilter((previous) => previous === 'failed' ? 'all' : previous)
      setRetryFeedback(feedback)
    } catch (error) {
      setRetryFeedback({ ...feedback, error: describeError(error, '无法连接服务，请刷新任务列表后重试。') })
    }
  }

  return (
    <>
      <header className="page-heading">
        <h1>{label}</h1>
        <div className="task-heading-actions">
          <button className="button secondary" type="button" onClick={tasks.refresh} aria-label="刷新任务" title="刷新任务">
            <RefreshCw size={16} aria-hidden="true" /><span>刷新</span>
          </button>
          <button className="button primary" type="button" onClick={() => setCreate(true)}><Plus size={17} aria-hidden="true" />新建{label}</button>
        </div>
      </header>
      <div className="metrics-grid" role="group" aria-label="任务状态筛选">
        {filters.map(({ id, label, icon }) => (
          <button type="button" key={id} className={`metric metric-${id}`} aria-pressed={filter === id}
            aria-label={id === 'all' ? '全部' : label} aria-describedby={`task-count-${id}`} onClick={() => setFilter(id)}>
            <TaskArt icon={id === 'all' && !isFrameTask ? Sparkles : icon} />
            <span>{label}</span>
            <strong id={`task-count-${id}`}>{tasks.items ? digits.format(filtered[id].length) : '—'}</strong>
          </button>
        ))}
      </div>
      {tasks.error && <Notice>{tasks.error}</Notice>}
      {retryFeedback && <RetryFeedback feedback={retryFeedback} />}
      {deletedName && <p className="task-retry-feedback" role="status"><CircleCheck size={18} aria-hidden="true" />任务「{deletedName}」已删除。</p>}
      <section className="panel task-panel" aria-label="任务记录">
        <div className="table-scroll">
          <table className="task-table">
            <thead><tr><th scope="col">任务</th><th scope="col">状态</th><th scope="col">{isFrameTask ? '抽帧间隔' : '标注进度'}</th><th scope="col">创建时间</th><th scope="col">{isFrameTask ? '保留图片' : '结果 / 缓存'}</th><th scope="col">操作</th></tr></thead>
            <tbody>
              {visible.map((task) => (
                <tr key={task.id} data-status={task.status}>
                  <th scope="row">
                    <button className="task-name" type="button" onClick={() => setDetails(task.id)}>
                      <span className="task-type-icon">
                        {isCaption(task) ? <Sparkles size={18} aria-hidden="true" /> : <Film size={18} aria-hidden="true" />}
                      </span>
                      <span className="task-name-text">
                        <strong title={task.input_dir}>
                          {basename(task.input_dir)}
                        </strong>
                        <span title={task.input_dir}>{isCaption(task) && task.params?.snapshot?.template_name ? `${task.params.snapshot.template_name} · ` : ''}{task.input_dir}</span>
                      </span>
                    </button>
                  </th>
                  <td><Status status={task.deletion_pending ? 'deletion_pending' : task.status} /></td>
                  <td><TaskProgressCell task={task} /></td>
                  <td><time dateTime={task.created_at}>{formatDate(task.created_at)}</time></td>
                  <td><TaskResultCell task={task} /></td>
                  <td>
                    <div className="row-actions">
                      {isExtraction(task) && task.status === 'succeeded' && !task.deletion_pending && <a className="text-link" href={`#/gallery/${task.id}`}>阅览<ArrowRight size={15} aria-hidden="true" /></a>}
                      {isCaption(task) && !task.deletion_pending && <a className="text-link" href={`#/captions/${encodeURIComponent(task.id)}`}>阅览<ArrowRight size={15} aria-hidden="true" /></a>}
                      {canRetry(task) && <RetryButton busy={tasks.retrying.has(task.id)} className="subtle row-retry" onClick={() => retryTask(task)} />}
                      <button className="icon-button" type="button" onClick={() => setDetails(task.id)} aria-label={`查看 ${basename(task.input_dir)} 的任务详情`} title="任务详情"><Info size={17} aria-hidden="true" /></button>
                      <button className="icon-button" type="button" onClick={() => setToDelete(task)}
                        disabled={task.status === 'running' || tasks.retrying.has(task.id)} aria-label={`删除任务 ${basename(task.input_dir)}`}
                        title={task.status === 'running' ? '处理结束后可删除' : '删除任务'}><Trash2 size={17} aria-hidden="true" /></button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {visible.length === 0 && (tasks.items ? (
          <StatePanel icon={filter === 'all' ? (isFrameTask ? Film : Sparkles) : Image} title={filter === 'all' ? `暂无${label}` : '没有符合条件的任务'} />
        ) : !tasks.error && <p className="inline-loading" role="status"><LoaderCircle className="spin" size={18} aria-hidden="true" />正在读取任务…</p>)}
      </section>
      {create && <CreateTask taskType={taskType} onClose={() => setCreate(false)} onCreated={(task) => { tasks.add(task); setFilter('all'); setCreate(false) }} />}
      {currentTask && (
        <TaskDetails
          task={currentTask}
          onTaskChanged={tasks.refresh}
          onClose={() => setDetails(null)}
          onRetry={() => retryTask(currentTask)}
          onDelete={() => setToDelete(currentTask)}
          retrying={tasks.retrying.has(currentTask.id)}
          feedback={retryFeedback?.id === currentTask.id ? retryFeedback : null}
        />
      )}
      {deleteTask && <DeleteTask task={deleteTask} remove={tasks.remove} onClose={() => setToDelete(null)} onDeleted={() => {
        setDetails(null)
        setToDelete(null)
        setRetryFeedback((current) => current?.id === deleteTask.id ? null : current)
        setDeletedName(basename(deleteTask.input_dir))
      }} />}
    </>
  )
}
