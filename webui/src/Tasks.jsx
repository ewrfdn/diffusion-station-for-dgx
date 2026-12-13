import { useEffect, useRef, useState } from 'react'
import { ArrowRight, CircleCheck, Clock3, Film, FolderOpen, Image, Info, LoaderCircle, Plus, RefreshCw, Sparkles, Trash2, TriangleAlert } from 'lucide-react'
import { describeError, request, taskPath } from './api.js'
import { basename, Dialog, digits, formatDate, Notice, StatePanel, Status } from './components.jsx'
import DirectoryPicker from './DirectoryPicker.jsx'
import CaptionDetails from './CaptionDetails.jsx'

const active = (task) => !task.deletion_pending && (task.status === 'pending' || task.status === 'running')
const isExtraction = (task) => task.task_type === 'video_extract'
const isCaption = (task) => task.task_type === 'image_caption'
const canRetry = (task) => (isExtraction(task) || isCaption(task)) && task.status === 'failed' && !task.deletion_pending

function referencePreviewUrl(source) {
  const trimmed = source.trim()
  if (!trimmed) return null
  if (/^https?:\/\//i.test(trimmed)) return trimmed
  return `/api/files/preview?path=${encodeURIComponent(trimmed)}`
}

export function useTasks() {
  const [items, setItems] = useState(null)
  const [error, setError] = useState('')
  const [refreshId, setRefreshId] = useState(0)
  const [retrying, setRetrying] = useState(() => new Set())
  const retryRequests = useRef(new Set())
  const polling = useRef(null)

  useEffect(() => {
    const controller = new AbortController()
    polling.current = controller
    let timer

    async function load() {
      let nextPoll = 12000
      try {
        const result = await request('/tasks', { signal: controller.signal })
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

  function add(task) {
    setItems((previous) => [task, ...(previous || []).filter((item) => item.id !== task.id)])
    refresh()
  }

  async function retry(id) {
    const requests = retryRequests.current
    if (requests.has(id)) return null
    requests.add(id)
    setRetrying(new Set(requests))
    try {
      const task = await request(`${taskPath(id)}/retry`, { method: 'POST' })
      setItems((previous) => previous?.map((item) => item.id === id ? task : item) ?? [task])
      return task
    } finally {
      refresh()
      requests.delete(id)
      setRetrying(new Set(requests))
    }
  }

  async function remove(id) {
    try {
      await request(taskPath(id), { method: 'DELETE' })
    } catch (error) {
      if (error.status !== 404) throw error
    } finally {
      refresh()
    }
    setItems((previous) => previous?.filter((item) => item.id !== id) ?? null)
  }

  return { items, error, refresh, add, retry, retrying, remove }
}

function ReferenceThumbnail({ source }) {
  const [failedUrl, setFailedUrl] = useState(null)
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

function CreateTask({ onClose, onCreated }) {
  const [taskType, setTaskType] = useState('video_extract')
  const [input, setInput] = useState('')
  const [selectedOutput, setSelectedOutput] = useState('')
  const [defaultOutput, setDefaultOutput] = useState(null)
  const [interval, setIntervalValue] = useState('30')

  // Caption task form state
  const [templates, setTemplates] = useState(null)
  const [models, setModels] = useState(null)
  const [metaError, setMetaError] = useState('')
  const [templateId, setTemplateId] = useState('')
  const [modelId, setModelId] = useState('')
  const [concurrency, setConcurrency] = useState('4')
  const [overwrite, setOverwrite] = useState(false)
  const [references, setReferences] = useState([])
  const nextRefId = useRef(1)

  const [picker, setPicker] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const output = selectedOutput || defaultOutput || ''
  const frameInterval = Number(interval)
  const hasInterval = Number.isInteger(frameInterval) && frameInterval >= 1 && frameInterval <= 1000000
  const concurrencyNum = Number(concurrency)
  const hasConcurrency = Number.isInteger(concurrencyNum) && concurrencyNum >= 1 && concurrencyNum <= 16
  const validReferences = references.every((ref) => ref.source.trim().length > 0)

  useEffect(() => {
    const controller = new AbortController()
    request('/directories?kind=output', { signal: controller.signal })
      .then(({ directories }) => {
        if (!controller.signal.aborted) setDefaultOutput(directories[0]?.path || '')
      })
      .catch(() => {
        if (!controller.signal.aborted) setDefaultOutput('')
      })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (taskType !== 'image_caption' || (templates !== null && models !== null)) return
    const controller = new AbortController()
    const options = { signal: controller.signal }
    Promise.all([request('/prompt-templates', options), request('/llm/providers', options)])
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

  function updateReference(id, field, value) {
    setReferences((current) => current.map((item) => item.id === id ? { ...item, [field]: value } : item))
  }

  function removeReference(id) {
    setReferences((current) => current.filter((item) => item.id !== id))
  }

  const canSubmit = taskType === 'video_extract'
    ? Boolean(input && output && hasInterval)
    : Boolean(input && templateId && modelId && hasConcurrency && validReferences)

  async function createTask(event) {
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
      const task = await request('/tasks', { method: 'POST', body })
      onCreated(task)
    } catch (failure) {
      setError(describeError(failure, '创建失败，请重试。'))
      setBusy(false)
    }
  }

  function choose(path) {
    if (picker.type === 'input') setInput(path)
    else if (picker.type === 'output') setSelectedOutput(path)
    else if (picker.type === 'reference') updateReference(picker.refId, 'source', path)
    setPicker(null)
  }

  return (
    <>
      <Dialog
        title={taskType === 'video_extract' ? '新建抽帧任务' : '新建图片标注任务'}
        className={taskType === 'image_caption' ? 'caption-create-dialog' : ''}
        onClose={onClose}
        busy={busy}
      >
        <form onSubmit={createTask}>
          <div className="dialog-body task-form">
            <div className="task-type-switch" role="group" aria-label="任务类型">
              <button
                type="button"
                className={`task-type-tab ${taskType === 'video_extract' ? 'active' : ''}`}
                disabled={busy}
                onClick={() => { setTaskType('video_extract'); setError('') }}
              >
                <Film size={16} aria-hidden="true" />视频抽帧
              </button>
              <button
                type="button"
                className={`task-type-tab ${taskType === 'image_caption' ? 'active' : ''}`}
                disabled={busy}
                onClick={() => { setTaskType('image_caption'); setError('') }}
              >
                <Sparkles size={16} aria-hidden="true" />图片标注
              </button>
            </div>

            {error && <Notice>{error}</Notice>}
            {taskType === 'image_caption' && metaError && <Notice>{metaError}</Notice>}

            <div className="field">
              <label htmlFor="input-directory">{taskType === 'video_extract' ? '输入目录' : '标注目录'}</label>
              <div className="path-field">
                <input
                  id="input-directory"
                  readOnly
                  value={input}
                  placeholder={taskType === 'video_extract' ? '选择服务器上的视频目录' : '选择服务器上的图片目录'}
                  aria-describedby="input-directory-help"
                />
                <button type="button" className="button secondary" disabled={busy} onClick={() => setPicker({ type: 'input' })}>
                  <FolderOpen size={17} aria-hidden="true" />浏览<span className="sr-only">目录</span>
                </button>
              </div>
              <span className="field-help" id="input-directory-help">
                {taskType === 'video_extract'
                  ? '可浏览磁盘或输入服务器绝对路径，包含子目录中的视频。'
                  : '递归扫描目录下的 .jpg/.jpeg/.png/.webp 图片，将标注写入同名 .json 的 caption 字段。'}
              </span>
            </div>

            {taskType === 'video_extract' ? (
              <>
                <div className="field">
                  <label htmlFor="output-directory">输出目录</label>
                  <div className="path-field">
                    <input id="output-directory" readOnly value={output} placeholder={defaultOutput === null ? '正在读取默认目录…' : '点击浏览选择输出目录'} aria-describedby="output-directory-help" />
                    <button type="button" className="button secondary" disabled={busy} onClick={() => setPicker({ type: 'output' })}>
                      <FolderOpen size={17} aria-hidden="true" />浏览<span className="sr-only">输出目录</span>
                    </button>
                  </div>
                  <span className="field-help" id="output-directory-help">点击浏览可更改位置。系统会在其中为任务创建独立文件夹。</span>
                </div>
                <div className="field">
                  <label htmlFor="frame-interval">抽帧间隔</label>
                  <span className="unit-input">
                    <input id="frame-interval" type="number" min="1" max="1000000" step="1" aria-describedby="frame-interval-help" required value={interval} onChange={(event) => setIntervalValue(event.target.value)} />
                    <span>帧</span>
                  </span>
                  <span className="field-help" id="frame-interval-help">每隔指定帧数导出一张图片，从第 0 帧开始。</span>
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
                            {tpl.name} · {tpl.role === 'user' ? 'User 提示词' : '系统提示词'}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <div className="field-empty-hint">
                        还没有提示词模板，请先前往 <a className="text-link" href="#/prompts" onClick={onClose}>提示词模板</a> 新建。
                      </div>
                    )}
                    <span className="field-help">
                      {(templates?.find((tpl) => String(tpl.id) === String(templateId))?.role === 'user')
                        ? '该模板将放入 User 消息随图片发送（不传 system 字段），并在创建任务时固化快照。'
                        : '该模板将作为系统提示词注入，并在创建任务时固化快照。'}
                    </span>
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
                    <span className="field-help">默认选中当前默认标注模型。</span>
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
                    <span className="field-help">首张图片会先串行发送预热缓存，之后按此并发数请求（1–16）。</span>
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
                    <span className="field-help">未勾选时，同名 json 中已有 caption 字段的图片会自动跳过。</span>
                  </div>
                </div>

                <section className="ref-editor-section" aria-label="人物参考图">
                  <header className="provider-heading">
                    <div>
                      <h3>人物参考图（可选）</h3>
                      <p className="field-help">作为首个固定用户消息发送以复用缓存。支持多个人物合图，可在图上自带人物标注。</p>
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
                            placeholder={`参考图 ${idx + 1}：输入 http/https 链接，或点击浏览选择本地图片`}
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
                          placeholder="参考图说明（可选，例如：左：八奈见杏菜，右：烧盐柠檬）"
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

function RetryButton({ busy, className, onClick }) {
  const Icon = busy ? LoaderCircle : RefreshCw
  return (
    <button className={`button ${className}`} type="button" onClick={onClick} disabled={busy}>
      <Icon size={16} className={busy ? 'spin' : undefined} aria-hidden="true" />{busy ? '正在提交…' : '重试'}
    </button>
  )
}

function RetryFeedback({ feedback }) {
  if (feedback.error) return <Notice>任务「{feedback.name}」重试失败。{feedback.error}</Notice>
  return (
    <div className="task-retry-feedback" role="status">
      <CircleCheck size={18} aria-hidden="true" /><span>任务「{feedback.name}」已重新排队。</span>
    </div>
  )
}

function TaskDetails({ task, onClose, onRetry, onDelete, retrying, feedback }) {
  if (isCaption(task)) {
    return (
      <CaptionDetails
        task={task}
        onClose={onClose}
        onRetry={onRetry}
        onDelete={onDelete}
        retrying={retrying}
        canRetry={canRetry(task)}
        feedback={feedback}
        RetryButton={RetryButton}
        RetryFeedback={RetryFeedback}
      />
    )
  }

  const summary = task.summary
  const automaticallyDeduplicated = task.status === 'succeeded' && summary?.dedup_threshold != null
  return (
    <Dialog title="任务详情" onClose={onClose}>
      <div className="dialog-body task-details">
        {feedback && <RetryFeedback feedback={feedback} />}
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
          {summary?.images_total != null && <><dt>{automaticallyDeduplicated ? '保留图片' : '图片数量'}</dt><dd>{digits.format(summary.images_total)} 张</dd></>}
          {automaticallyDeduplicated && <><dt>自动去重阈值</dt><dd>{summary.dedup_threshold}</dd></>}
        </dl>
        {summary?.errors?.length > 0 && (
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
      <div className="dialog-actions">
        <button className="button secondary" type="button" onClick={onClose}>关闭详情</button>
        {canRetry(task) && <RetryButton busy={retrying} className="primary" onClick={onRetry} />}
        <button className="button danger-button" type="button" disabled={task.status === 'running' || retrying} onClick={onDelete}>
          <Trash2 size={16} aria-hidden="true" />删除任务
        </button>
      </div>
    </Dialog>
  )
}

function DeleteTask({ task, remove, onClose, onDeleted }) {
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

function TaskProgressCell({ task }) {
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

function TaskResultCell({ task }) {
  if (isExtraction(task)) {
    return task.status === 'succeeded' && task.summary?.images_total != null
      ? `${digits.format(task.summary.images_total)} 张`
      : '—'
  }
  if (!isCaption(task)) return '—'
  const summary = task.summary
  if (!summary || summary.images_total == null) return '—'
  const hitRate = summary.input_tokens > 0 ? `${Math.round((summary.cache_hit_rate ?? 0) * 100)}%` : null
  return (
    <div className="task-result-cell">
      <span>
        {digits.format(summary.succeeded ?? 0)} 成功
        {(summary.skipped ?? 0) > 0 ? ` · ${digits.format(summary.skipped)} 跳过` : ''}
        {(summary.failed ?? 0) > 0 ? ` · ${digits.format(summary.failed)} 失败` : ''}
        {(summary.deleted ?? 0) > 0 ? ` · ${digits.format(summary.deleted)} 已软删` : ''}
      </span>
      {hitRate && <span className="cache-badge">缓存 {hitRate}</span>}
    </div>
  )
}

const filters = [
  { value: 'all', label: '全部' },
  { value: 'active', label: '进行中' },
  { value: 'succeeded', label: '已完成' },
  { value: 'failed', label: '失败' },
]

export default function Tasks({ tasks }) {
  const [filter, setFilter] = useState('all')
  const [create, setCreate] = useState(false)
  const [details, setDetails] = useState(null)
  const [retryFeedback, setRetryFeedback] = useState(null)
  const [toDelete, setToDelete] = useState(null)
  const [deletedName, setDeletedName] = useState('')
  const items = tasks.items || []
  const visible = filter === 'all' ? items : items.filter((task) => filter === 'active' ? active(task) : task.status === filter)
  const currentTask = items.find((task) => task.id === details)
  const deleteTask = items.find((task) => task.id === toDelete?.id) ?? toDelete
  const stats = [
    { label: '全部任务', value: items.length, icon: Film, color: 'fern' },
    { label: '进行中', value: items.filter(active).length, icon: Clock3, color: 'amber' },
    { label: '已完成', value: items.filter((task) => task.status === 'succeeded').length, icon: CircleCheck, color: 'green' },
    { label: '失败', value: items.filter((task) => task.status === 'failed').length, icon: TriangleAlert, color: 'rose' },
  ]

  async function retryTask(task) {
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
        <div><h1>任务列表</h1><p>管理本地视频抽帧任务、图片自动标注任务和处理结果。</p></div>
        <button className="button primary" type="button" onClick={() => setCreate(true)}><Plus size={19} aria-hidden="true" />新建任务</button>
      </header>
      <div className="stats-grid">
        {stats.map(({ label, value, icon: Icon, color }) => (
          <div className="stat" key={label}>
            <span className={`stat-icon ${color}`}><Icon size={19} strokeWidth={1.8} aria-hidden="true" /></span>
            <div><span>{label}</span><strong>{tasks.items ? digits.format(value) : '—'}</strong></div>
          </div>
        ))}
      </div>
      {tasks.error && <Notice>{tasks.error}</Notice>}
      {retryFeedback && <RetryFeedback feedback={retryFeedback} />}
      {deletedName && <p className="task-retry-feedback" role="status"><CircleCheck size={18} aria-hidden="true" />任务「{deletedName}」已删除。</p>}
      <section className="panel task-panel" aria-label="任务记录">
        <div className="panel-heading">
          <div className="filter-bar" role="group" aria-label="任务状态筛选">
            {filters.map(({ value, label }) => (
              <button key={value} type="button" className="filter" aria-pressed={filter === value} onClick={() => setFilter(value)}>{label}</button>
            ))}
          </div>
          <button className="icon-button" type="button" onClick={tasks.refresh} aria-label="刷新任务" title="刷新任务"><RefreshCw size={17} aria-hidden="true" /></button>
        </div>
        <div className="table-scroll">
          <table className="task-table">
            <thead><tr><th scope="col">任务</th><th scope="col">状态</th><th scope="col">参数 / 进度</th><th scope="col">创建时间</th><th scope="col">结果 / 缓存</th><th scope="col"><span className="sr-only">操作</span></th></tr></thead>
            <tbody>
              {visible.map((task) => (
                <tr key={task.id}>
                  <th scope="row">
                    <button className="task-name" type="button" onClick={() => setDetails(task.id)}>
                      <span className={`task-type-icon ${isCaption(task) ? 'caption-icon' : ''}`}>
                        {isCaption(task) ? <Sparkles size={18} aria-hidden="true" /> : <Film size={18} aria-hidden="true" />}
                      </span>
                      <span className="task-name-text">
                        <strong title={task.input_dir}>
                          {basename(task.input_dir)}
                          <span className="task-kind-pill">{isCaption(task) ? '图片标注' : '视频抽帧'}</span>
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
                      {isCaption(task) && <button className="text-link button-reset" type="button" onClick={() => setDetails(task.id)}>详情<ArrowRight size={15} aria-hidden="true" /></button>}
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
          <StatePanel icon={filter === 'all' ? Film : Image} title={filter === 'all' ? '还没有任务' : '没有符合条件的任务'} description={filter === 'all' ? '新建任务后，可在这里查看状态和处理结果。' : undefined} />
        ) : !tasks.error && <p className="inline-loading" role="status"><LoaderCircle className="spin" size={18} aria-hidden="true" />正在读取任务…</p>)}
      </section>
      {create && <CreateTask onClose={() => setCreate(false)} onCreated={(task) => { tasks.add(task); setFilter('all'); setCreate(false) }} />}
      {currentTask && (
        <TaskDetails
          task={currentTask}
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
