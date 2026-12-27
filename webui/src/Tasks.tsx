import { serviceError, t } from './i18n'
import PageHeading from './PageHeading'
import { useEffect, useRef, useState, type SubmitEvent } from 'react'
import { ArrowRight, CircleCheck, Clock3, Film, FolderOpen, Image, Info, LoaderCircle, Pause, Play, Plus, RefreshCw, RotateCcw, Sparkles, Trash2, TriangleAlert } from 'lucide-react'
import { ApiError, describeError, request, taskPath, upload } from './api'
import { basename, captionProgress, Dialog, digits, formatDate, Notice, StatePanel, Status, taskDisplayName } from './components'
import DirectoryPicker, { type DirectoryListing } from './DirectoryPicker'
import ExtractionTaskPicker from './ExtractionTaskPicker'
import CaptionDetails from './CaptionDetails'
import CaptionSourceField, { archiveError, type CaptionSourceMode } from './CaptionSourceField'
import CollectionDialog, { useCollections } from './CollectionDialog'
import { collectionUrl } from './datasetSources'
import TagInput, { parseTags } from './TagInput'
import { TaskArt } from './MetricArt'
import { isActive, isProcessing, taskActions } from './taskActions'
import type { CaptionCollection, CaptionReference, CaptionRunOptions, CaptionTask, Task, TaskAction, TasksState } from './tasks.types'
import type { Model, PromptTemplate, Provider } from './llm.types'

type ReferenceDraft = CaptionReference & { id: number }
type ModelOption = Model & { providerName: string }
type PickerTarget = { type: 'input' } | { type: 'extraction' } | { type: 'output' } | { type: 'reference'; refId: number; current: string }

type CaptionRunAction = Exclude<TaskAction, 'pause'>

interface ActionResult {
  id: string
  name: string
  action: TaskAction
  error?: string
}

interface TaskControlsProps {
  task: Task
  busy: boolean
  onAction: (task: Task, action: TaskAction) => void
}

interface TaskDetailsProps extends TaskControlsProps {
  collection?: CaptionCollection
  onTaskChanged: () => void
  onClose: () => void
  onDelete: () => void
  feedback: ActionResult | null
}

interface DeleteTaskProps {
  task: Task
  remove: TasksState['remove']
  onClose: () => void
  onDeleted: () => void
}

const isExtraction = (task: Task) => task.task_type === 'video_extract'
const isCaption = (task: Task) => task.task_type === 'image_caption'

function referencePreviewUrl(source: string) {
  const trimmed = source.trim()
  if (!trimmed) return null
  if (/^https?:\/\//i.test(trimmed)) return trimmed
  return `/api/files/preview?path=${encodeURIComponent(trimmed)}`
}

export function useTasks(enabled = true): TasksState {
  const [items, setItems] = useState<Task[] | null>(null)
  const [error, setError] = useState('')
  const [refreshId, setRefreshId] = useState(0)
  const [updating, setUpdating] = useState(() => new Set<string>())
  const actionRequests = useRef(new Set<string>())
  const polling = useRef<AbortController>(null)

  useEffect(() => {
    if (!enabled) return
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
        if (result.items.some(isActive)) nextPoll = 2500
      } catch (failure) {
        if (controller.signal.aborted) return
        setError(describeError(failure, t('无法读取任务，请重试。')))
      }
      timer = window.setTimeout(load, nextPoll)
    }

    load()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [enabled, refreshId])

  function refresh() {
    polling.current?.abort()
    setRefreshId((previous) => previous + 1)
  }

  function add(task: Task) {
    setItems((previous) => [task, ...(previous || []).filter((item) => item.id !== task.id)])
    refresh()
  }

  async function runAction(id: string, action: TaskAction, options?: CaptionRunOptions) {
    const requests = actionRequests.current
    if (requests.has(id)) return null
    requests.add(id)
    setUpdating(new Set(requests))
    try {
      const task = await request<Task>(`${taskPath(id)}/${action}`, {
        method: 'POST', body: options,
      })
      setItems((previous) => previous?.map((item) => item.id === id ? task : item) ?? [task])
      return task
    } finally {
      refresh()
      requests.delete(id)
      setUpdating(new Set(requests))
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

  return { items, error, refresh, add, runAction, updating, remove }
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
      alt={t('参考图预览')}
      onError={() => setFailedUrl(url)}
    />
  )
}

const taskLabels = { get video_extract() { return t('抽帧任务') }, get image_caption() { return t('标注任务') } }

function validConcurrency(value: number) {
  return Number.isSafeInteger(value) && value >= 1
}

function ConcurrencyField({ value, disabled, onChange, previous }: {
  value: string
  disabled: boolean
  onChange: (value: string) => void
  previous?: number
}) {
  return (
    <div className="field">
      <label htmlFor="caption-concurrency">{t('并发请求数')}</label>
      <span className="unit-input">
        <input id="caption-concurrency" type="number" min="1" step="1" required
          value={value} disabled={disabled} onChange={(event) => onChange(event.target.value)}
          aria-describedby="concurrency-help" />
        <span>{t('个')}</span>
      </span>
      <span className="field-help" id="concurrency-help">
        {previous === undefined ? t('请输入正整数，建议按模型服务的承载能力设置。') : t('上次并发为 {0}，可直接修改或沿用该值。', previous)}
      </span>
    </div>
  )
}

function useCaptionModel(enabled: boolean, previous?: number) {
  const [models, setModels] = useState<ModelOption[] | null>(null)
  const [selected, setSelected] = useState<number>()
  const [error, setError] = useState('')

  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    request<Provider[]>('/llm/providers', { signal: controller.signal })
      .then((providers) => {
        if (controller.signal.aborted) return
        setModels(providers
          .filter((provider) => provider.status === 'enabled')
          .flatMap((provider) => provider.models
            .filter((model) => model.status !== 'disabled')
            .map((model) => ({ ...model, providerName: provider.name }))))
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setError(describeError(failure, t('读取标注模型失败，请关闭后重试。')))
      })
    return () => controller.abort()
  }, [enabled])

  const preferred = selected ?? previous
  const model = preferred === undefined
    ? models?.find((item) => item.status === 'default') ?? models?.[0]
    : models?.find((item) => item.id === preferred)
  return { models, id: model?.id, previous, setSelected, error }
}

function CaptionModelField({ selection, disabled, onClose }: {
  selection: ReturnType<typeof useCaptionModel>
  disabled: boolean
  onClose: () => void
}) {
  const { models, id, previous, setSelected, error } = selection
  return (
    <div className="field">
      <label htmlFor="caption-model">{t('标注模型')}</label>
      {error ? <Notice>{error}</Notice> : models === null ? (
        <input id="caption-model" readOnly value={t('正在读取模型…')} />
      ) : models.length > 0 ? (
        <>
          <select id="caption-model" required value={id ?? ''} disabled={disabled}
            onChange={(event) => setSelected(Number(event.target.value))}>
            {id === undefined && <option value="" disabled>{t('上次使用的模型不可用，请选择其他模型')}</option>}
            {models.map((model) => (
              <option key={model.id} value={model.id}>
                {model.name} · {model.providerName}{model.id === previous ? t('（上次使用）') : model.status === 'default' ? t('（默认）') : ''}
              </option>
            ))}
          </select>
          {previous !== undefined && id !== undefined && id !== previous && (
            <span className="field-help">{t('后续请求将使用所选模型，历史调用记录保留原模型信息。')}</span>
          )}
        </>
      ) : (
        <div className="field-empty-hint">
          {t('还没有可用模型，请先前往 ')}<a className="text-link" href="#/models" onClick={onClose}>{t('管理员')} → {t('大模型配置')}</a>
        </div>
      )}
    </div>
  )
}

function useCaptionTemplates(enabled: boolean) {
  const [templates, setTemplates] = useState<PromptTemplate[] | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    request<PromptTemplate[]>('/prompt-templates?template_type=caption', { signal: controller.signal })
      .then(items => {
        if (!controller.signal.aborted) setTemplates(items)
      })
      .catch(failure => {
        if (!controller.signal.aborted) setError(describeError(failure, t('读取提示词模板失败。')))
      })
    return () => controller.abort()
  }, [enabled])
  return { templates, error }
}

function TemplateOptions({ templates }: { templates: PromptTemplate[] }) {
  return templates.map(tpl => (
    <option key={tpl.id} value={tpl.id}>
      {tpl.name} · {tpl.role === 'user' ? t('用户') : t('系统')}
    </option>
  ))
}

const remarkLimit = 20

export function captionRemarkState(raw: string) {
  const text = raw.trim()
  const length = Array.from(text).length
  return { text, length, valid: length > 0 && length <= remarkLimit }
}

export function CreateTask({ taskType, tasks, collections, onClose, onCreated }: {
  taskType: Task['task_type']
  tasks: TasksState
  collections: ReturnType<typeof useCollections>
  onClose: () => void
  onCreated: (task: Task) => void
}) {
  const [source, setSource] = useState<{ path: string; id?: string; name?: string }>({ path: '' })
  const input = source.path
  const [sourceMode, setSourceMode] = useState<CaptionSourceMode>('directory')
  const [archive, setArchive] = useState<File | null>(null)
  const isArchive = taskType === 'image_caption' && sourceMode === 'archive'
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const uploadController = useRef<AbortController | null>(null)
  const uploading = uploadProgress !== null && uploadProgress < 100
  useEffect(() => () => uploadController.current?.abort(), [])
  const [selectedOutput, setSelectedOutput] = useState('')
  const [defaultOutput, setDefaultOutput] = useState<string | null>(null)
  const [interval, setIntervalValue] = useState('30')
  const [tagInput, setTagInput] = useState('')
  const { tags, error: tagError } = parseTags(tagInput)
  const [creatingCollection, setCreatingCollection] = useState(false)
  const [collectionId, setCollectionId] = useState('')
  const [importFeedback, setImportFeedback] = useState('')
  const activeCollections = collections.items?.filter(collection => collection.status === 'active')
  const collection = activeCollections?.find(item => item.id === collectionId)

  // Caption task form state
  const [remarkInput, setRemarkInput] = useState('')
  const remark = captionRemarkState(remarkInput)
  const invalidRemark = !!remarkInput && !remark.valid
  const { templates, error: metaError } = useCaptionTemplates(taskType === 'image_caption')
  const model = useCaptionModel(taskType === 'image_caption')
  const [selectedTemplate, setTemplateId] = useState('')
  const templateId = selectedTemplate || String(templates?.[0]?.id ?? '')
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
  const hasConcurrency = validConcurrency(concurrencyNum)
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

  const hasSource = isArchive ? archive && !archiveError(archive) : input
  const canSubmit = !tagError && (taskType === 'video_extract'
    ? Boolean(input && output && hasInterval)
    : Boolean(collection && hasSource && remark.valid && templateId && model.id && hasConcurrency && validReferences))

  async function createTask(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || !canSubmit) return
    setError('')
    setBusy(true)
    try {
      if (taskType === 'video_extract') {
        const body = { input_dir: input, output_dir: output, task_type: taskType, params: { frame_interval: frameInterval, tags } }
        onCreated(await request<Task>('/tasks', { method: 'POST', body }))
        return
      }
      const params = {
        tags,
        remark: remark.text,
        template_id: Number(templateId),
        model_id: model.id,
        concurrency: concurrencyNum,
        overwrite,
        references: references.map(({ description, source }) => ({ description, source })),
      }
      if (isArchive && archive) {
        const form = new FormData()
        form.set('collection_id', collectionId)
        form.set('params', JSON.stringify(params))
        form.set('archive', archive)
        const controller = new AbortController()
        uploadController.current = controller
        setUploadProgress(0)
        onCreated(await upload<Task>('/tasks/caption-archive', form, controller.signal, setUploadProgress))
      } else {
        const body = { task_type: taskType, input_dir: input, source_task_id: source.id, collection_id: collectionId, params }
        onCreated(await request<Task>('/tasks', { method: 'POST', body }))
      }
    } catch (failure) {
      if (!uploadController.current?.signal.aborted) setError(describeError(failure, t('创建失败，请重试。')))
      setUploadProgress(null)
      setBusy(false)
    } finally {
      uploadController.current = null
    }
  }

  function choose(path: string) {
    if (!picker) return
    if (picker.type === 'input') {
      setSource({ path })
      setError('')
    } else if (picker.type === 'output') setSelectedOutput(path)
    else if (picker.type === 'reference') updateReference(picker.refId, 'source', path)
    setPicker(null)
  }

  return (
    <>
      <Dialog
        title={taskType === 'video_extract' ? t('新建抽帧任务') : t('新建标注任务')}
        className={taskType === 'image_caption' ? 'caption-create-dialog' : ''}
        onClose={onClose}
        busy={busy}
      >
        <form onSubmit={createTask}>
          <div className="dialog-body task-form">
            {error && !isArchive && <Notice>{error}</Notice>}
            {taskType === 'image_caption' && metaError && <Notice>{metaError}</Notice>}
            {taskType === 'image_caption' && (
              <div className="field">
                <label htmlFor="caption-collection">{t('标注集合 ')}<span className="field-help">{t('必选')}</span></label>
                <div className="path-field">
                  <select id="caption-collection" required value={collection?.id ?? ''} disabled={busy || !activeCollections?.length}
                    onChange={event => { setCollectionId(event.target.value); setImportFeedback('') }}>
                    <option value="" disabled>{!activeCollections ? t('正在读取集合…') : activeCollections.length ? t('请选择标注集合') : t('请先新建标注集合')}</option>
                    {activeCollections?.map(item => (
                      <option key={item.id} value={item.id}>{t('{0} · {1} 张', item.name, digits.format(item.active_total))}</option>
                    ))}
                  </select>
                  <button type="button" className="button secondary" disabled={busy} onClick={() => setCreatingCollection(true)}>
                    <Plus size={16} aria-hidden="true" />{t('新建集合')}
                  </button>
                </div>
                {collections.error && <Notice>{collections.error}</Notice>}
                {importFeedback && <span className="field-help" role="status">{importFeedback}</span>}
                {collection?.description && <span className="field-help collection-description">{collection.description}</span>}
              </div>
            )}

            {taskType === 'video_extract' ? (
              <>
                <div className="field">
                  <label htmlFor="input-directory">{t('输入目录')}</label>
                  <div className="path-field">
                    <input id="input-directory" readOnly value={input} title={input} placeholder={t('选择视频目录（含子目录）')} />
                    <button type="button" className="button secondary" disabled={busy} onClick={() => setPicker({ type: 'input' })}>
                      <FolderOpen size={17} aria-hidden="true" />{t('浏览')}<span className="sr-only">{t('目录')}</span>
                    </button>
                  </div>
                </div>
                <div className="field">
                  <label htmlFor="output-directory">{t('输出目录')}</label>
                  <div className="path-field">
                    <input id="output-directory" readOnly value={output} placeholder={defaultOutput === null ? t('正在读取默认目录…') : t('选择输出目录')} aria-describedby="output-directory-help" />
                    <button type="button" className="button secondary" disabled={busy} onClick={() => setPicker({ type: 'output' })}>
                      <FolderOpen size={17} aria-hidden="true" />{t('浏览')}<span className="sr-only">{t('输出目录')}</span>
                    </button>
                  </div>
                  <span className="field-help" id="output-directory-help">{t('每个任务单独创建子目录。')}</span>
                </div>
                <TagInput value={tagInput} onChange={setTagInput} disabled={busy} />
                <div className="field">
                  <label htmlFor="frame-interval">{t('抽帧间隔')}</label>
                  <span className="unit-input">
                    <input id="frame-interval" type="number" min="1" max="1000000" step="1" required value={interval} onChange={(event) => setIntervalValue(event.target.value)} />
                    <span>{t('帧')}</span>
                  </span>
                </div>
              </>
            ) : (
              <>
                <CaptionSourceField mode={sourceMode} source={source} archive={archive} busy={busy}
                  onMode={mode => { setSourceMode(mode); setError('') }}
                  onArchive={file => { setArchive(file); setError('') }}
                  onJob={() => { tasks.refresh(); setPicker({ type: 'extraction' }) }}
                  onDirectory={() => setPicker({ type: 'input' })} />
                <div className="caption-form-grid">
                  <div className="field caption-remark">
                    <div className="caption-remark-heading">
                      <label htmlFor="caption-remark">{t('任务备注 ')}<span className="field-help">{t('必填')}</span></label>
                      <span id="caption-remark-count" className={invalidRemark ? 'caption-error-text' : 'field-help'}>
                        {invalidRemark && (remark.length ? t('最多 20 字，') : t('不能只填空格，'))}{remark.length} / {remarkLimit}
                      </span>
                    </div>
                    <input id="caption-remark" type="text" required disabled={busy} value={remarkInput}
                      placeholder={t('例如：角色特写 · 第一批')}
                      aria-invalid={invalidRemark} aria-describedby="caption-remark-count"
                      onChange={event => setRemarkInput(event.target.value)} />
                  </div>
                  <TagInput value={tagInput} onChange={setTagInput} disabled={busy} />
                </div>
                <div className="caption-form-grid">
                  <div className="field">
                    <label htmlFor="caption-template">{t('提示词模板')}</label>
                    {templates === null ? (
                      <input id="caption-template" readOnly value={t('正在读取模板…')} />
                    ) : templates.length > 0 ? (
                      <select id="caption-template" value={templateId} onChange={(event) => setTemplateId(event.target.value)} disabled={busy}>
                        <TemplateOptions templates={templates} />
                      </select>
                    ) : (
                      <div className="field-empty-hint">
                        {t('还没有提示词模板，请先前往 ')}<a className="text-link" href="#/prompts/caption" onClick={onClose}>{t('系统配置')} → {t('提示词模板')}</a>{t(' 新建。')}
                      </div>
                    )}
                  </div>

                  <CaptionModelField selection={model} disabled={busy} onClose={onClose} />
                </div>

                <div className="caption-form-grid">
                  <ConcurrencyField value={concurrency} disabled={busy} onChange={setConcurrency} />

                  <div className="field caption-checkbox-field">
                    <label className="checkbox-label">
                      <input
                        type="checkbox"
                        checked={overwrite}
                        disabled={busy}
                        onChange={(event) => setOverwrite(event.target.checked)}
                      />
                      <span>{t('覆盖已有标注')}</span>
                    </label>
                  </div>
                </div>

                <section className="ref-editor-section" aria-label={t('人物参考图')}>
                  <header className="provider-heading">
                    <div>
                      <h3>{t('人物参考图（可选）')}</h3>
                    </div>
                    <button className="button secondary" type="button" disabled={busy || references.length >= 20} onClick={addReference}>
                      <Plus size={16} aria-hidden="true" />{t('添加参考图')}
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
                            placeholder={t('图片链接或本地路径')}
                            aria-label={t('参考图 {0} 路径或链接', idx + 1)}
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
                            <FolderOpen size={16} aria-hidden="true" />{t('本地图片')}
                          </button>
                        </div>
                        <input
                          value={ref.description}
                          disabled={busy}
                          placeholder={t('参考图说明（可选）')}
                          aria-label={t('参考图 {0} 说明', idx + 1)}
                          onChange={(event) => updateReference(ref.id, 'description', event.target.value)}
                          maxLength={500}
                        />
                      </div>
                      <button
                        className="icon-button"
                        type="button"
                        disabled={busy}
                        aria-label={t('移除参考图 {0}', idx + 1)}
                        title={t('移除参考图')}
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
            {error && isArchive && <Notice>{error}</Notice>}
            {uploading ? (
              <button className="button secondary" type="button" onClick={() => uploadController.current?.abort()}>
                {t('取消上传')}
              </button>
            ) : (
              <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
            )}
            <button className="button primary" type="submit" disabled={busy || !canSubmit} aria-live="polite">
              {busy && <LoaderCircle size={17} className="spin" aria-hidden="true" />}
              {uploading ? t('正在上传 {0}%', uploadProgress) : uploadProgress === 100 ? t('正在解压…') : busy ? t('正在创建…') : t('创建任务')}
            </button>
          </div>
        </form>
      </Dialog>
      {creatingCollection && (
        <CollectionDialog action={{ type: 'create' }} onClose={() => setCreatingCollection(false)}
          onSaved={(item, importMessage = '') => {
            collections.refresh(item)
            setCollectionId(item.id)
            setImportFeedback(importMessage)
            setCreatingCollection(false)
          }} />
      )}
      {picker?.type === 'extraction' ? (
        <ExtractionTaskPicker tasks={tasks.items} error={tasks.error} selectedId={source.id}
          onChoose={task => {
            setSource({ id: task.id, name: basename(task.input_dir), path: task.result_dir })
            setError('')
            setPicker(null)
          }}
          onClose={() => setPicker(null)} />
      ) : picker && (
        <DirectoryPicker
          title={picker.type === 'input' && taskType === 'image_caption' ? t('选择标注目录') : undefined}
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

const actionLabels = {
  pause: { get label() { return t('暂停') }, icon: Pause },
  resume: { get label() { return t('继续') }, icon: Play },
  retry: { get label() { return t('重试') }, icon: RefreshCw },
  relabel: { get label() { return t('重新标注') }, icon: RotateCcw },
}

function TaskControls({ task, busy, onAction, compact }: TaskControlsProps & { compact?: boolean }) {
  return taskActions(task).map((action) => {
    const { label, icon: Icon } = actionLabels[action]
    const primary = action === 'resume' || action === 'pause' || isExtraction(task)
    const style = compact
      ? action === 'resume' ? 'primary row-retry' : 'subtle row-retry'
      : primary ? 'primary' : 'secondary'
    return (
      <button key={action} className={`button ${style}`} type="button" disabled={busy}
        title={action === 'pause' ? t('停止发送新请求，等待已发出的请求完成') : undefined}
        onClick={() => onAction(task, action)}>
        <Icon size={16} aria-hidden="true" />{label}
      </button>
    )
  })
}

function runDescription(task: CaptionTask, action: 'resume' | 'retry') {
  const remaining = (task.summary?.pending ?? 0) + (task.summary?.running ?? 0)
  const failed = task.summary?.failed ?? 0
  if (!remaining && !failed) return t('将继续检查标注目录，保留已完成的结果。')
  if (!remaining) return t('只剩 {0} 张失败的图片，本次将重试这些图片。', digits.format(failed))
  const pendingText = t('{0} 张未完成的图片', digits.format(remaining))
  if (!failed) return t('将处理 {0}。', pendingText)
  return action === 'retry'
    ? t('将重试 {0} 张失败的图片，并处理 {1}。', digits.format(failed), pendingText)
    : t('将处理 {0}。另有 {1} 张失败的图片，选择「重试」可一并处理。', pendingText, digits.format(failed))
}

export function captionRunOptions(
  action: CaptionRunAction, concurrency: number, modelId: number | undefined, overwrite: boolean, templateId?: number,
): CaptionRunOptions {
  const options = { concurrency, model_id: modelId }
  if (action !== 'relabel') return options
  return { ...options, overwrite, ...(templateId === undefined ? {} : { template_id: templateId }) }
}

export function CaptionRunDialog({ task, action, busy, error, onSubmit, onClose }: {
  task: CaptionTask
  action: CaptionRunAction
  busy: boolean
  error?: string
  onSubmit: (options: CaptionRunOptions) => void
  onClose: () => void
}) {
  const [value, setValue] = useState(String(task.params.concurrency ?? 4))
  const [overwrite, setOverwrite] = useState(false)
  const model = useCaptionModel(true, task.params.model_id)
  const { templates, error: templateError } = useCaptionTemplates(action === 'relabel')
  const [templateId, setTemplateId] = useState('')
  const concurrency = Number(value)
  const options = captionRunOptions(action, concurrency, model.id, overwrite, templateId ? Number(templateId) : undefined)
  const allowed = taskActions(task).includes(action)
  const canSubmit = !busy && allowed && validConcurrency(concurrency) && model.id !== undefined
  const label = actionLabels[action].label

  return (
    <Dialog title={action === 'relabel' ? label : t('{0}标注任务', label)} onClose={onClose} busy={busy}>
      <form onSubmit={(event) => {
        event.preventDefault()
        if (canSubmit) onSubmit(options)
      }}>
        <div className="dialog-body task-run-body">
          <p>{t('任务「{0}」', taskDisplayName(task))}{action !== 'relabel' && task.params.snapshot?.template_name && <span className="muted"> · {task.params.snapshot.template_name}</span>}</p>
          <p className="muted">{action === 'relabel'
            ? t('沿用参考图快照，跳过已软删除的图片。尚未扫描过的任务会先扫描标注目录。')
            : runDescription(task, action)}</p>
          <CaptionModelField selection={model} disabled={busy || !allowed} onClose={onClose} />
          {action === 'relabel' && (
            <>
              <div className="field">
                <label htmlFor="relabel-template">{t('提示词模板')}</label>
                <select id="relabel-template" value={templateId} disabled={busy || !allowed || !templates?.length}
                  onChange={event => setTemplateId(event.target.value)}>
                  <option value="">{t('沿用任务快照 · {0}', task.params.snapshot?.template_name || `#${task.params.template_id}`)}</option>
                  {!!templates?.length && (
                    <optgroup label={t('使用模板最新版本')}>
                      <TemplateOptions templates={templates} />
                    </optgroup>
                  )}
                </select>
                {templateError ? <Notice>{templateError}</Notice> : !templates ? (
                  <span className="field-help">{t('正在读取模板…')}</span>
                ) : templateId && (
                  <span className="field-help">{t('将使用所选模板的最新内容，更新任务的提示词快照和 JSON Schema。')}</span>
                )}
              </div>
              <div className="field">
                <label className="checkbox-label">
                  <input type="checkbox" checked={overwrite} disabled={busy || !allowed}
                    aria-describedby="relabel-overwrite-help" onChange={event => setOverwrite(event.target.checked)} />
                  <span>{t('覆盖已有标注')}</span>
                </label>
                <p id="relabel-overwrite-help" className={overwrite ? 'caption-hint' : 'field-help'} aria-live="polite">
                  {overwrite
                    ? t('将重新标注所有未删除的图片。新结果会覆盖集合中的已有标注，包括手动编辑的内容。')
                    : t('仅处理标注缺失或为空白的图片，保留已有标注和手动编辑的内容。')}
                </p>
              </div>
            </>
          )}
          <ConcurrencyField value={value} previous={task.params.concurrency ?? 4} disabled={busy || !allowed} onChange={setValue} />
          {(error || !allowed) && <Notice>{error || t('任务状态已变化，请关闭后重新选择操作。')}</Notice>}
        </div>
        <div className="dialog-actions">
          <button className="button secondary" type="button" disabled={busy} onClick={onClose}>{t('取消')}</button>
          <button className={`button ${options.overwrite ? 'danger-button' : 'primary'}`} type="submit" disabled={!canSubmit}>
            {busy ? t('正在提交…') : action === 'relabel' ? t('确认重新标注') : label}
          </button>
        </div>
      </form>
    </Dialog>
  )
}

function TaskFeedback({ feedback }: { feedback: ActionResult }) {
  if (feedback.error) return <Notice>{t('任务「{0}」{1}失败。{2}', feedback.name, actionLabels[feedback.action].label, feedback.error)}</Notice>
  return (
    <div className="task-retry-feedback" role="status">
      <CircleCheck size={18} aria-hidden="true" />
      <span>{t('任务「{0}」{1}', feedback.name, feedback.action === 'pause' ? t('已收到暂停请求，已发出的请求会处理完毕。') : t('已重新排队。'))}</span>
    </div>
  )
}

function TaskDetails({ task, collection, onClose, onAction, onDelete, busy, feedback, onTaskChanged }: TaskDetailsProps) {
  const notice = feedback && <TaskFeedback feedback={feedback} />
  const actions = (
    <div className="dialog-actions">
      <button className="button secondary" type="button" onClick={onClose}>{t('关闭')}</button>
      <TaskControls task={task} busy={busy} onAction={onAction} />
      <button className="button danger-button" type="button" disabled={isProcessing(task) || busy} onClick={onDelete}>
        <Trash2 size={16} aria-hidden="true" />{t('删除任务')}
      </button>
    </div>
  )

  if (isCaption(task)) {
    return <CaptionDetails task={task} collection={collection} onClose={onClose} notice={notice} actions={actions} onTaskChanged={onTaskChanged} />
  }

  const summary = task.summary
  const automaticallyDeduplicated = task.status === 'succeeded' && summary?.dedup_threshold != null
  return (
    <Dialog title={t('任务详情')} onClose={onClose}>
      <div className="dialog-body task-details">
        {notice}
        {summary?.error && <Notice>{serviceError(summary.error)}</Notice>}
        <dl className="details-list">
          <dt>{t('状态')}</dt><dd><Status status={task.deletion_pending ? 'deletion_pending' : task.status} /></dd>
          <dt>{t('任务 ID')}</dt><dd><code>{task.id}</code></dd>
          <dt>{t('输入目录')}</dt><dd><code>{task.input_dir}</code></dd>
          <dt>{t('输出目录')}</dt><dd><code>{task.output_dir}</code></dd>
          {task.result_dir && <><dt>{t('结果目录')}</dt><dd><code>{task.result_dir}</code></dd></>}
          <dt>{t('标签')}</dt><dd>{task.params.tags?.join(t('、')) || '—'}</dd>
          <dt>{t('创建人')}</dt><dd>{task.created_by}</dd>
          {isExtraction(task) && <><dt>{t('抽帧间隔')}</dt><dd>{t('{0} 帧', digits.format(task.params.frame_interval))}</dd></>}
          <dt>{t('创建时间')}</dt><dd>{formatDate(task.created_at)}</dd>
          <dt>{t('开始时间')}</dt><dd>{formatDate(task.started_at)}</dd>
          <dt>{t('结束时间')}</dt><dd>{formatDate(task.finished_at)}</dd>
          {summary?.videos_total != null && <><dt>{t('已处理视频')}</dt><dd>{summary.videos_processed} / {summary.videos_total}</dd></>}
          {automaticallyDeduplicated && summary.images_extracted != null && <><dt>{t('抽帧总数')}</dt><dd>{t('{0} 张', digits.format(summary.images_extracted))}</dd></>}
          {automaticallyDeduplicated && summary.duplicates_removed != null && <><dt>{t('删除重复图')}</dt><dd>{t('{0} 张', digits.format(summary.duplicates_removed))}</dd></>}
          {!!summary?.images_deleted && <><dt>{t('手动删除')}</dt><dd>{t('{0} 张', digits.format(summary.images_deleted))}</dd></>}
          {summary?.images_total != null && <><dt>{automaticallyDeduplicated ? t('保留图片') : t('图片数量')}</dt><dd>{t('{0} 张', digits.format(summary.images_total))}</dd></>}
          {automaticallyDeduplicated && <><dt>{t('自动去重阈值')}</dt><dd>{summary.dedup_threshold}</dd></>}
        </dl>
        {summary?.errors && summary.errors.length > 0 && (
          <div className="task-errors">
            <h3>{t('处理记录')}</h3>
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
  const name = taskDisplayName(task)

  async function confirm() {
    setBusy(true)
    setError('')
    try {
      await remove(task.id)
      onDeleted()
    } catch (failure) {
      setError(describeError(failure, t('删除失败，请重试。')))
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('删除任务')} onClose={onClose} busy={busy}>
      <div className="dialog-body delete-task-body">
        {isExtraction(task) ? (
          <>
            <p>{t('删除任务「{0}」会永久移除任务记录和该任务的输出文件夹。若图片仍被标注引用（含回收站），该任务无法删除。', name)}</p>
            <p className="muted">{task.result_dir || <><code>{task.output_dir}</code>{t(' 下的 ')}<code>{task.id}</code>{t(' 子目录')}</>}</p>
          </>
        ) : isCaption(task) ? (
          <>
            <p>{t('删除标注任务「{0}」会永久移除任务记录、参考图快照和模型调用记录。', name)}</p>
            {task.params.remark && <code>{task.input_dir}</code>}
            <p className="muted">{t('集合、标注内容、原图和参考图原文件都会保留。')}</p>
          </>
        ) : <p>{t('删除任务「{0}」会永久移除这条任务记录。', name)}</p>}
        {error && <Notice>{error}</Notice>}
      </div>
      <div className="dialog-actions">
        <button className="button secondary" type="button" disabled={busy} onClick={onClose}>{t('取消')}</button>
        <button className="button danger-button" type="button" disabled={busy || isProcessing(task)} onClick={confirm}>
          {busy ? t('正在删除…') : t('确认删除')}
        </button>
      </div>
    </Dialog>
  )
}

function TaskProgressCell({ task }: { task: Task }) {
  if (isExtraction(task)) {
    return t('{0} 帧', digits.format(task.params.frame_interval))
  }
  if (!isCaption(task)) return '—'
  const { total, done, percent } = captionProgress(task.summary)
  return (
    <div className="task-progress-cell">
      <div className="task-progress-top">
        <span>{total > 0 ? `${digits.format(done)} / ${digits.format(total)}` : t('并发 {0}', task.params?.concurrency ?? 4)}</span>
        {total > 0 && <span className="muted">{t('并发 {0}', task.params?.concurrency ?? 4)}</span>}
      </div>
      {total > 0 && (
        <div className="progress-bar" aria-hidden="true">
          <span style={{ width: `${percent}%` }} />
        </div>
      )}
    </div>
  )
}

function TaskResultCell({ task }: { task: Task }) {
  if (isExtraction(task)) {
    return task.status === 'succeeded' && task.summary?.images_total != null
      ? t('{0} 张', digits.format(task.summary.images_total))
      : '—'
  }
  if (!isCaption(task)) return '—'
  const summary = task.summary
  if (!summary || (summary.images_total == null && !summary.unmatched)) return '—'
  const hitRate = (summary.input_tokens ?? 0) > 0 ? `${Math.round((summary.cache_hit_rate ?? 0) * 100)}%` : null
  return (
    <div className="task-result-cell">
      <span>
        {t('{0} 成功{1}{2}{3}', digits.format(summary.succeeded ?? 0), summary.reused ? t('（其中沿用 {0}）', digits.format(summary.reused)) : '', summary.failed ? t(' · {0} 失败', digits.format(summary.failed)) : '', summary.deleted ? t(' · {0} 已软删', digits.format(summary.deleted)) : '')}
      </span>
      {!!summary.unmatched && <span className="scan-warning">{t('未匹配或冲突 {0} 张', digits.format(summary.unmatched))}</span>}
      {hitRate && <span className="cache-badge">{t('缓存 {0}', hitRate)}</span>}
    </div>
  )
}

const filters = [
  { id: 'all', get label() { return t('全部任务') }, icon: Film },
  { id: 'active', get label() { return t('进行中') }, icon: Clock3 },
  { id: 'paused', get label() { return t('已暂停') }, icon: Pause },
  { id: 'succeeded', get label() { return t('已完成') }, icon: CircleCheck },
  { id: 'failed', get label() { return t('失败') }, icon: TriangleAlert },
] as const
type Filter = typeof filters[number]['id']

export default function Tasks({ tasks, taskType }: { tasks: TasksState; taskType: Task['task_type'] }) {
  const isFrameTask = taskType === 'video_extract'
  const collections = useCollections(!isFrameTask)
  const byId = new Map(collections.items?.map(collection => [collection.id, collection]))
  const label = taskLabels[taskType]
  const [filter, setFilter] = useState<Filter>('all')
  const [create, setCreate] = useState(false)
  const [details, setDetails] = useState<string | null>(null)
  const [runDialog, setRunDialog] = useState<{ id: string; action: CaptionRunAction } | null>(null)
  const [feedback, setFeedback] = useState<ActionResult | null>(null)
  const [toDelete, setToDelete] = useState<Task | null>(null)
  const [deletedName, setDeletedName] = useState('')
  const items = tasks.items?.filter((task) => task.task_type === taskType) ?? []
  const filtered = {
    all: items,
    active: items.filter(isActive),
    paused: items.filter((task) => task.status === 'paused'),
    succeeded: items.filter((task) => task.status === 'succeeded'),
    failed: items.filter((task) => task.status === 'failed'),
  }
  const visible = filtered[filter]
  const currentTask = items.find((task) => task.id === details)
  const runTask = items.find((task) => task.id === runDialog?.id)
  const deleteTask = items.find((task) => task.id === toDelete?.id) ?? toDelete

  function chooseAction(task: Task, action: TaskAction) {
    setFeedback(null)
    if (isCaption(task) && action !== 'pause') {
      setRunDialog({ id: task.id, action })
    } else {
      void submitAction(task, action)
    }
  }

  async function submitAction(task: Task, action: TaskAction, options?: CaptionRunOptions) {
    const result = { id: task.id, name: taskDisplayName(task), action }
    try {
      const updated = await tasks.runAction(task.id, action, options)
      if (!updated) return
      setRunDialog((current) => current?.id === task.id ? null : current)
      setFilter('all')
      setFeedback(result)
    } catch (error) {
      setFeedback({ ...result, error: describeError(error, t('无法连接服务，请刷新任务列表后重试。')) })
    }
  }

  return (
    <>
      <PageHeading>
        <h1>{label}</h1>
        <div className="task-heading-actions">
          <button className="button secondary" type="button" onClick={() => {
            tasks.refresh()
            if (!isFrameTask) collections.refresh()
          }} aria-label={t('刷新任务')} title={t('刷新任务')}>
            <RefreshCw size={16} aria-hidden="true" /><span>{t('刷新')}</span>
          </button>
          <button className="button primary" type="button" onClick={() => setCreate(true)}><Plus size={17} aria-hidden="true" />{isFrameTask ? t('新建抽帧任务') : t('新建标注任务')}</button>
        </div>
      </PageHeading>
      <div className={isFrameTask ? 'metrics-grid' : 'metrics-grid caption-metrics'} role="group" aria-label={t('任务状态筛选')}>
        {filters.filter(({ id }) => !isFrameTask || id !== 'paused').map(({ id, label, icon }) => (
          <button type="button" key={id} className={`metric metric-${id}`} aria-pressed={filter === id}
            aria-label={id === 'all' ? t('全部') : label} aria-describedby={`task-count-${id}`} onClick={() => setFilter(id)}>
            <TaskArt icon={id === 'all' && !isFrameTask ? Sparkles : icon} />
            <span>{label}</span>
            <strong id={`task-count-${id}`}>{tasks.items ? digits.format(filtered[id].length) : '—'}</strong>
          </button>
        ))}
      </div>
      {tasks.error && <Notice>{tasks.error}</Notice>}
      {feedback && !runDialog && <TaskFeedback feedback={feedback} />}
      {deletedName && <p className="task-retry-feedback" role="status"><CircleCheck size={18} aria-hidden="true" />{t('任务「{0}」已删除。', deletedName)}</p>}
      <section className="panel task-panel" aria-label={t('任务记录')}>
        <div className="table-scroll">
          <table className="task-table">
            <thead><tr><th scope="col">{isFrameTask ? t('任务') : t('任务备注 / 标注目录')}</th><th scope="col">{t('状态')}</th><th scope="col">{isFrameTask ? t('抽帧间隔') : t('标注进度')}</th><th scope="col">{t('创建时间')}</th><th scope="col">{isFrameTask ? t('保留图片') : t('结果 / 缓存')}</th><th scope="col">{t('操作')}</th></tr></thead>
            <tbody>
              {visible.map((task) => (
                <tr key={task.id} data-status={task.status}>
                  <th scope="row">
                    <button className="task-name" type="button" onClick={() => setDetails(task.id)}>
                      <span className="task-type-icon">
                        {isCaption(task) ? <Sparkles size={18} aria-hidden="true" /> : <Film size={18} aria-hidden="true" />}
                      </span>
                      <span className="task-name-text">
                        <strong className={isCaption(task) && task.params.remark ? 'task-remark' : undefined} title={taskDisplayName(task)}>
                          {taskDisplayName(task)}
                        </strong>
                        {isCaption(task) && byId.has(task.collection_id) && (
                          <span title={task.collection_id}>{byId.get(task.collection_id)?.name}</span>
                        )}
                        <span title={task.input_dir}>
                          {isCaption(task) && task.params?.snapshot?.template_name ? `${task.params.snapshot.template_name} · ` : ''}
                          {isCaption(task) && task.params.archive_name ? task.params.archive_name : task.input_dir}
                        </span>
                      </span>
                    </button>
                  </th>
                  <td><Status status={task.deletion_pending ? 'deletion_pending' : task.status} /></td>
                  <td><TaskProgressCell task={task} /></td>
                  <td><time dateTime={task.created_at}>{formatDate(task.created_at)}</time></td>
                  <td><TaskResultCell task={task} /></td>
                  <td>
                    <div className="row-actions">
                      {isExtraction(task) && task.status === 'succeeded' && !task.deletion_pending && <a className="text-link" href={`#/gallery/${task.id}`}>{t('阅览')}<ArrowRight size={15} aria-hidden="true" /></a>}
                      {isCaption(task) && !task.deletion_pending && <a className="text-link" href={collectionUrl(task.collection_id || task.id)}>{t('阅览')}<ArrowRight size={15} aria-hidden="true" /></a>}
                      <TaskControls task={task} busy={tasks.updating.has(task.id)} onAction={chooseAction} compact />
                      <button className="icon-button" type="button" onClick={() => setDetails(task.id)} aria-label={t('查看 {0} 的任务详情', taskDisplayName(task))} title={t('任务详情')}><Info size={17} aria-hidden="true" /></button>
                      <button className="icon-button" type="button" onClick={() => setToDelete(task)}
                        disabled={isProcessing(task) || tasks.updating.has(task.id)} aria-label={t('删除任务 {0}', taskDisplayName(task))}
                        title={isProcessing(task) ? t('处理结束后可删除') : t('删除任务')}><Trash2 size={17} aria-hidden="true" /></button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {visible.length === 0 && (tasks.items ? (
          <StatePanel icon={filter === 'all' ? (isFrameTask ? Film : Sparkles) : Image} title={filter === 'all' ? (isFrameTask ? t('暂无抽帧任务') : t('暂无标注任务')) : t('没有符合条件的任务')} />
        ) : !tasks.error && <p className="inline-loading" role="status"><LoaderCircle className="spin" size={18} aria-hidden="true" />{t('正在读取任务…')}</p>)}
      </section>
      {create && <CreateTask taskType={taskType} tasks={tasks} collections={collections} onClose={() => setCreate(false)} onCreated={(task) => { tasks.add(task); setFilter('all'); setCreate(false) }} />}
      {currentTask && (
        <TaskDetails
          task={currentTask}
          collection={isCaption(currentTask) ? byId.get(currentTask.collection_id) : undefined}
          onTaskChanged={tasks.refresh}
          onClose={() => setDetails(null)}
          onAction={chooseAction}
          onDelete={() => setToDelete(currentTask)}
          busy={tasks.updating.has(currentTask.id)}
          feedback={feedback?.id === currentTask.id && !runDialog ? feedback : null}
        />
      )}
      {runDialog && runTask && isCaption(runTask) && (
        <CaptionRunDialog
          key={`${runTask.id}-${runDialog.action}`}
          task={runTask}
          action={runDialog.action}
          busy={tasks.updating.has(runTask.id)}
          error={feedback?.id === runTask.id ? feedback.error : undefined}
          onClose={() => { setRunDialog(null); setFeedback(null) }}
          onSubmit={(options) => submitAction(runTask, runDialog.action, options)}
        />
      )}
      {deleteTask && <DeleteTask task={deleteTask} remove={tasks.remove} onClose={() => setToDelete(null)} onDeleted={() => {
        setDetails(null)
        setToDelete(null)
        setFeedback((current) => current?.id === deleteTask.id ? null : current)
        setDeletedName(taskDisplayName(deleteTask))
      }} />}
    </>
  )
}
