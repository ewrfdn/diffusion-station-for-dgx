import { t } from '../i18n'
import { useState, type MouseEvent, type SubmitEvent } from 'react'
import { ArrowDown, ArrowUp, Download, Images, Layers, LoaderCircle, Pencil, Plus, Scissors, Sparkles, Trash2, Upload, X, Zap } from 'lucide-react'
import { describeError, downloadZip, request } from '../api'
import { Dialog, Notice, StatePanel, Status, digits, formatBytes, formatDate } from '../components'
import { DatasetsPanel } from './ModelsDatasetsTab'
import { cacheEncoder, cacheModels, cacheOnly, resolutionLabel } from './cacheModels'
import PrecacheJobs, { isActivePrecache } from './PrecacheJobs'
import { datasetLabel, datasetsForTab, type PreferenceTab } from './preferenceDatasets'
import type { CacheSource, PrecacheJob, ResolutionPreset, TrainingCache, TrainingTabProps, ValPromptSet } from './types'
import { isCurrentManifest, maxValidationPrompts, promptDraft, PromptRowError, savePromptForm, type PromptDraft } from './validationManifests'
import { useValidationPage } from './ValidationPager'
import { GuidanceFields, guidanceParams } from './GenerationFields'
import { CacheTrigger, triggerLabel, triggerRequest } from './CacheTrigger'
import ImageValidationDialog from './ImageValidationDialog'
import ImportValidationDialog from './ImportValidationDialog'
import RemoveTriggerDialog from './RemoveTriggerDialog'
import { TriggerActions, TriggerCheckbox } from './ValidationTriggers'
import { collectionPath } from './validationImages'

interface CacheProps extends TrainingTabProps<'valPromptSets' | 'caches' | 'precacheJobs' | 'datasets' | 'collections' | 'localModels' | 'plugins' | 'images'> {
  cacheType: CacheSource['cache_type']
  preference?: PreferenceTab
}
type CacheDialog = { kind: 'prompts' | 'image'; set?: ValPromptSet } | { kind: 'train' | 'validation' | 'import' }
  | { kind: 'remove-trigger'; set: ValPromptSet }

interface CacheDeletion {
  total_freed_bytes: number
  deleted_nodes: string[]
  failed_nodes: Record<string, string>
  partial: boolean
}

const cacheLabels: Record<TrainingCache['status'], string> = {
  get ready() { return t('就绪') }, get building() { return t('构建中') }, get failed() { return t('失败') }, get evicted() { return t('已清理') },
}

const DEFAULT_PROMPTS: PromptDraft[] = [
  { label: '雨夜机甲少女', prompt_text: '雨夜霓虹街头，身穿深色风衣的机械少女回眸撑伞，湿润柏油路倒映彩色灯光', seed: 42, use_trigger: true },
  { label: '中世纪酒馆', prompt_text: '中世纪木质酒馆室内，戴着尖顶帽的猫耳少年正在木桌前翻阅发光古籍，壁炉暖光照亮侧脸', seed: 42, use_trigger: true },
  { label: '雪景铁道空镜', prompt_text: '冬日清晨的雪景乡间铁道空镜，白色积雪覆盖铁轨与道口栏杆，远处山峦笼罩浅蓝晨雾', seed: 42, use_trigger: true },
]

function selectedId(items: { id: string }[], current: string) {
  return items.some((item) => item.id === current) ? current : items[0]?.id ?? ''
}

function sourceId(entry: CacheSource) {
  return entry.cache_type === 'train_feature' ? entry.dataset_id : entry.val_prompt_set_id
}

function showOverflowTitle({ currentTarget }: MouseEvent<HTMLElement>) {
  if (currentTarget.scrollWidth > currentTarget.clientWidth) {
    currentTarget.title = currentTarget.textContent
  } else {
    currentTarget.removeAttribute('title')
  }
}

function positionPromptTip({ currentTarget: row }: MouseEvent<HTMLDivElement>) {
  const dialog = row.closest('dialog')
  const tip = row.querySelector<HTMLElement>('.prompt-row-tip')
  if (!dialog || !tip) return
  const { top, bottom } = row.getBoundingClientRect()
  const bounds = dialog.getBoundingClientRect()
  const above = top - bounds.top
  const below = (dialog.querySelector('.dialog-actions')?.getBoundingClientRect().top ?? bounds.bottom) - bottom
  tip.dataset.side = above > below ? 'above' : 'below'
  tip.style.maxHeight = `${Math.min(320, Math.max(above, below) - 12)}px`
  tip.scrollTop = 0
  // Short previews let the pointer pass directly to the next row.
  tip.toggleAttribute('data-scrollable', tip.scrollHeight > tip.clientHeight)
}

export default function CachesPromptsTab({
  cacheType,
  preference = false,
  collections,
  valPromptSets,
  caches: allCaches,
  precacheJobs: allJobs,
  datasets: allDatasets,
  localModels,
  plugins,
  images = [],
  onRefresh,
}: CacheProps) {
  const training = cacheType === 'train_feature'
  const masked = preference === 'mask'
  const models = cacheModels(localModels, plugins, training, !!preference)
    .filter(model => !masked || model.model_profile_id === 'minimax_h3_image')
  const datasets = datasetsForTab(allDatasets, preference)
  const buildable = datasets.filter(d => d.mask_is_latest !== false)
  const cacheLabel = masked ? t('Mask DPO 特征缓存') : preference ? t('RL 特征缓存') : training ? t('训练特征缓存') : t('验证词缓存')
  const sourceLabel = masked ? t('Mask DPO 数据集') : preference ? t('RL 数据集') : training ? t('训练数据集') : t('验证集合')
  const newCacheLabel = masked ? t('新建 Mask DPO 缓存') : preference ? t('新建 RL 缓存') : training ? t('新建训练缓存') : t('生成验证词缓存')
  const sources = training ? datasets.map(d => ({ id: d.id, name: datasetLabel(d) })) : valPromptSets
  const sourceOption = (id: string, name: string) => preference ? `${name} · ${id}` : name
  const names = new Map(sources.map(({ id, name }) => [id, name]))
  const [filter, setFilter] = useState(() => {
    const target = typeof location === 'undefined' ? '' : location.hash.split('/')[3]
    return training && sources.some(d => d.id === target) ? target : ''
  })
  const activeId = names.has(filter) ? filter : ''
  const matches = (entry: CacheSource) => entry.cache_type === cacheType
    && (!training || names.has(entry.dataset_id ?? '')) && (!activeId || sourceId(entry) === activeId)
  const caches = allCaches.filter(matches)
  const precacheJobs = allJobs.filter(matches)
  function sourceName(entry: CacheSource) {
    const id = sourceId(entry)
    return id ? names.get(id) ?? id : t('原集合已删除')
  }

  const [error, setError] = useState('')
  const [infoMessage, setInfoMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [deletingCacheId, setDeletingCacheId] = useState('')
  const [controllingId, setControllingId] = useState('')
  const [dialog, setDialog] = useState<CacheDialog | null>(null)
  const [exporting, setExporting] = useState('')
  const editingSet = dialog?.kind === 'prompts' ? dialog.set : undefined

  const [promptForm, setPromptForm] = useState({ name: '', description: '', items: DEFAULT_PROMPTS })
  const promptPage = useValidationPage(promptForm.items, busy)
  const [trainCacheForm, setTrainCacheForm] = useState({
    dataset_id: buildable[0]?.id || '',
    model_id: models[0]?.id ?? '',
    preset_name: '',
    dual_node: true,
  })
  const [valCacheForm, setValCacheForm] = useState({
    val_prompt_set_id: valPromptSets[0]?.id || '',
    model_id: models[0]?.id ?? '',
  })
  const selectedDataset = buildable.find(d => d.id === trainCacheForm.dataset_id)
  const bound = masked || !!selectedDataset?.rl_export_type
  const selectedModelId = bound ? selectedDataset?.preference_versions?.[0]?.model_id
    : (training ? trainCacheForm : valCacheForm).model_id
  const selected = models.find(m => m.id === selectedModelId)
  const cacheSet = !training ? valPromptSets.find(s => s.id === valCacheForm.val_prompt_set_id) : undefined
  const visual = cacheSet?.kind === 'image'
  const [scale, setScale] = useState('')
  const [negative, setNegative] = useState('')
  const cfg = scale || selected?.profile.defaults?.validation_cfg || 1
  const [imageChoice, setImageChoice] = useState({ model: '', image: '' })
  const { imageId, activeImages, staleImage, encoder } = cacheEncoder(selected, images, imageChoice)
  const presets: ResolutionPreset[] = selected?.profile.resolution_presets ?? []
  const chosen = presets.find(p => p.name === trainCacheForm.preset_name) ?? presets[0]
  const multiNode = selected?.backend.capabilities?.supports_multi_node !== false

  function selectModel(id: string) {
    setScale('')
    setNegative('')
    if (training) setTrainCacheForm(cur => ({ ...cur, model_id: id, preset_name: '' }))
    else setValCacheForm(cur => ({ ...cur, model_id: id }))
  }

  function closeDialog() {
    setDialog(null)
    setError('')
  }

  function selectDataset(id: string) {
    const sourceModel = datasets.find(d => d.id === id)?.preference_versions?.[0]?.model_id
    setTrainCacheForm(form => {
      const model_id = selectedId(models, sourceModel ?? form.model_id)
      return { ...form, dataset_id: id, model_id, preset_name: model_id === form.model_id ? form.preset_name : '' }
    })
  }

  function openCacheDialog() {
    setError('')
    setScale('')
    setNegative('')
    setInfoMessage('')
    if (training) {
      const id = activeId || trainCacheForm.dataset_id
      const group = datasets.find(d => d.id === id)?.mask_collection_id
      selectDataset((group && buildable.find(d => d.mask_collection_id === group)?.id) || selectedId(buildable, id))
      setDialog({ kind: 'train' })
    } else {
      setValCacheForm((form) => ({
        ...form, val_prompt_set_id: activeId || selectedId(valPromptSets, form.val_prompt_set_id),
        model_id: selectedId(models, form.model_id),
      }))
      setDialog({ kind: 'validation' })
    }
  }

  function openPromptDialog(set?: ValPromptSet) {
    if (set?.kind === 'image') {
      setDialog({ kind: 'image', set })
      return
    }
    const items = set?.items.map(promptDraft) ?? DEFAULT_PROMPTS
    promptPage.showRow(0)
    setPromptForm({
      name: set?.name ?? '',
      description: set?.description ?? '',
      items: items.length ? items : [{ label: '', prompt_text: '', seed: 42, use_trigger: true }],
    })
    setError('')
    setDialog({ kind: 'prompts', set })
  }

  function updatePromptRow<K extends keyof PromptDraft>(idx: number, field: K, value: PromptDraft[K]) {
    setPromptForm((cur) => ({
      ...cur,
      items: cur.items.map((item, i) => (i === idx ? { ...item, [field]: value } : item)),
    }))
  }

  function removePromptRow(idx: number) {
    setPromptForm((cur) => {
      if (cur.items.length <= 1) return cur
      return {
        ...cur,
        items: cur.items.filter((_, i) => i !== idx),
      }
    })
  }

  function movePromptRow(index: number, to: number) {
    promptPage.showRow(to)
    setPromptForm((current) => {
      const items = current.items.slice()
      items.splice(to, 0, ...items.splice(index, 1))
      return { ...current, items }
    })
  }

  async function savePromptSet(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError('')
    setInfoMessage('')
    try {
      const message = await savePromptForm(editingSet, promptForm, allCaches, images)
      if (editingSet) setInfoMessage(t('集合已更新。') + message)
      closeDialog()
      onRefresh()
    } catch (failure) {
      if (failure instanceof PromptRowError) {
        promptPage.showRow(failure.index)
        setError(failure.message)
      } else setError(describeError(failure, editingSet ? t('更新验证词集合失败') : t('保存验证词集合失败')))
    } finally {
      setBusy(false)
    }
  }

  function onSetSaved(group: ValPromptSet) {
    if (dialog?.kind === 'remove-trigger') {
      setValCacheForm(form => ({ ...form, val_prompt_set_id: group.id }))
      if (activeId) setFilter(group.id)
    }
    setInfoMessage(t('已保存「{0}」，共 {1} 条用例。', group.name, group.items.length))
    closeDialog()
    onRefresh()
  }

  async function exportSet(set: ValPromptSet) {
    setError('')
    setInfoMessage('')
    setExporting(set.id)
    try {
      await downloadZip(`${collectionPath}/${encodeURIComponent(set.id)}/export`, `${set.name}.zip`)
    } catch (failure) {
      setError(describeError(failure, t('导出验证集合失败。')))
    } finally {
      setExporting('')
    }
  }

  async function deletePromptSet(id: string) {
    if (!window.confirm(t('删除该验证词集合？已有独立评测的图片和提示词会保留。'))) return
    setError('')
    setInfoMessage('')
    try {
      await request(`/training/val-prompt-sets/${encodeURIComponent(id)}`, { method: 'DELETE' })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('删除验证词集合失败')))
    }
  }

  async function controlPrecache(job: PrecacheJob, action: 'pause' | 'resume') {
    setControllingId(job.id)
    setError('')
    setInfoMessage('')
    try {
      await request(`/training/precache-jobs/${encodeURIComponent(job.id)}/${action}`, { method: 'POST' })
    } catch (failure) {
      setError(describeError(failure, action === 'pause' ? t('暂停缓存构建失败') : t('继续缓存构建失败')))
    } finally {
      await onRefresh()
      setControllingId('')
    }
  }

  async function deleteFeatureCache(cache: TrainingCache, job?: PrecacheJob) {
    const nodesText = cache.synced_nodes?.join(', ') || job?.target_nodes.join(', ') || 'spark-0'
    const interrupted = job?.status === 'paused' || job?.status === 'failed'
    const scopeHint = cache.cache_key?.startsWith('vpm2_')
      ? t('将删除此清单。其他清单引用的编码和独立评测结果会保留。')
      : interrupted
      ? t('将清除节点（{0}）上已生成的缓存，删除后无法从断点继续。', nodesText)
      : t('将删除节点（{0}）上的缓存目录，约 {1}。', nodesText, formatBytes(cache.total_bytes))
    if (
      !window.confirm(
        t('确认删除缓存 {0}？\n{1}\n历史训练任务、Checkpoint 和采样图记录将保留。', cache.id, scopeHint),
      )
    ) {
      return
    }
    setDeletingCacheId(cache.id)
    setError('')
    setInfoMessage('')
    try {
      const res = await request<CacheDeletion>(`/training/caches/${encodeURIComponent(cache.id)}`, { method: 'DELETE' })
      const freedText = formatBytes(res.total_freed_bytes || 0)
      const cleanedNodes = (res.deleted_nodes || []).join(', ') || '—'
      if (res.partial) {
        const failedDetail = Object.entries(res.failed_nodes || {})
          .map(([nid, reason]) => `${nid}: ${reason}`)
          .join(t('；'))
        setError(t('{0} 清理不完整，已清理 {1}，释放 {2}。待恢复后重试失败节点（{3}）。', cache.id, cleanedNodes, freedText, failedDetail))
      } else {
        setInfoMessage(t('已删除 {0} 上的缓存 {1}，释放 {2}。', cleanedNodes, cache.id, freedText))
      }
      await onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('删除缓存 {0} 失败', cache.id)))
    } finally {
      setDeletingCacheId('')
    }
  }

  async function submitTrainCache(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!chosen || !selected || !encoder) return
    setBusy(true)
    setError('')
    try {
      const result = await request<{ reused: boolean; feature_cache: TrainingCache }>('/training/caches/train', {
        method: 'POST',
        body: {
          dataset_id: trainCacheForm.dataset_id,
          ...encoder,
          target_nodes: multiNode && trainCacheForm.dual_node ? ['spark-0', 'spark-1'] : ['spark-0'],
          resolution_profile: {
            name: chosen.name,
            mode: chosen.mode || 'max_pixels',
            max_pixels: chosen.max_pixels ?? null,
            width: chosen.width ?? null,
            height: chosen.height ?? null,
            align_multiple: chosen.align_multiple || selected.profile.capabilities?.resolution_multiple || 32,
          },
        },
      })
      closeDialog()
      if (result.reused) setInfoMessage(t('已复用就绪缓存 {0}。', result.feature_cache.id))
      if (activeId) setFilter(trainCacheForm.dataset_id)
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('提交训练缓存任务失败')))
    } finally {
      setBusy(false)
    }
  }

  async function submitValCache(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!encoder) return
    const data = new FormData(event.currentTarget)
    const guidance = guidanceParams(cfg, negative, selected?.profile)
    if (visual && !guidance) return
    setBusy(true)
    setError('')
    try {
      const result = await request<{ reused_count?: number; missing_count?: number; feature_cache: TrainingCache }>('/training/caches/val', {
        method: 'POST',
        body: {
          val_prompt_set_id: valCacheForm.val_prompt_set_id,
          ...triggerRequest(data),
          ...(visual && { width: Number(data.get('width')), height: Number(data.get('height')), ...guidance }),
          ...encoder,
        },
      })
      closeDialog()
      if (result.reused_count !== undefined && result.missing_count !== undefined) {
        setInfoMessage(t('清单 {0} · 复用 {1} 项，待编码 {2} 条。', result.feature_cache.id, result.reused_count, result.missing_count))
      }
      if (activeId) setFilter(valCacheForm.val_prompt_set_id)
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('提交验证词缓存任务失败')))
    } finally {
      setBusy(false)
    }
  }

  const modelField = (
    <div className="field">
      <label htmlFor="cache-model">{t('基础模型')}</label>
      <select id="cache-model" disabled={bound} value={selected?.id ?? ''} onChange={e => selectModel(e.target.value)} required>
        {!selected && <option value="" disabled>{t('请选择可用的基础模型')}</option>}
        {models.map(m => <option key={m.id} value={m.id}>
          {m.display_name === m.profile.display_name ? m.display_name : `${m.display_name} · ${m.profile.display_name}`}
        </option>)}
      </select>
      {bound && !selected && <span className="field-help scan-warning">{t('导出时绑定的 H3 基础模型不可用。')}</span>}
      {selected && <span className="field-help">
        {t('文本编码精度为 {0}。', selected.precision.toUpperCase())}
        {cacheOnly(selected.profile) && <> {t('当前可构建训练特征缓存和验证词缓存，训练和生图尚未开放。')}</>}
      </span>}
    </div>
  )

  const imageField = selected && (
    <label className="field">
      {t('编码镜像')}
      <select value={imageId} onChange={e => setImageChoice({ model: selected.id, image: e.target.value })}>
        <option value="">{t('使用默认镜像')}</option>
        {staleImage && <option value={imageId} disabled>{t('镜像已不可用，请重新选择')}</option>}
        {activeImages.map(i => <option key={i.id} value={i.id}>
          {i.image_ref} · {i.image_digest.replace(/^sha256:/, '').slice(0, 12)}
        </option>)}
      </select>
    </label>
  )

  return (
    <div className="training-stack">
      {error && !dialog && <Notice>{error}</Notice>}
      {infoMessage && (
        <div className="training-info-banner" role="status">
          <span>{infoMessage}</span>
          <button className="icon-button" type="button" aria-label={t('关闭提示')} onClick={() => setInfoMessage('')}>
            <X size={15} aria-hidden="true" />
          </button>
        </div>
      )}

      {training ? (
        <DatasetsPanel
          datasets={datasets}
          collections={collections}
          onRefresh={onRefresh}
          preference={preference}
          models={models}
          onPreferenceExported={({ dataset, version_id, reused }) => {
            setFilter(dataset.id)
            setError('')
            setInfoMessage(reused ? t('已复用「{0}」的图文分片，配对版本为 {1}。', dataset.display_name, version_id)
              : t('已导出「{0}」，共 {1} 对。可在下方新建 RL 缓存。', dataset.display_name, dataset.sample_count / 2))
          }}
          onDeleted={(dataset) => {
            if (filter === dataset.id) setFilter('')
            setError('')
            setInfoMessage(t('已删除训练数据集「{0}」。', datasetLabel(dataset)))
          }}
        />
      ) : (
        <section className="panel">
          <div className="panel-heading">
            <h2>{t('验证集合')}</h2>
            <div className="training-inline-actions validation-actions">
              <button className="button secondary" type="button" onClick={() => setDialog({ kind: 'import' })}>
                <Upload size={15} />{t('导入 ZIP')}
              </button>
              <button className="button secondary" type="button" onClick={() => openPromptDialog()}>
                <Plus size={15} />{t('新建集合')} · T2I
              </button>
              <button className="button primary" type="button" onClick={() => setDialog({ kind: 'image' })}>
                <Images size={15} />{t('新建图像集合')}
              </button>
            </div>
          </div>

          <div className="table-scroll">
            {valPromptSets.length ? (
              <table className="task-table prompt-set-table">
                <thead>
                  <tr>
                    <th>{t('集合名称')}</th>
                    <th>{t('说明')}</th>
                    <th>{t('提示词')}</th>
                    <th>{t('更新时间')}</th>
                    <th style={{ textAlign: 'right' }}>{t('操作')}</th>
                  </tr>
                </thead>
                <tbody>
                  {valPromptSets.map((set) => (
                    <tr key={set.id}>
                      <td>
                        <strong className="training-ink" onMouseEnter={showOverflowTitle}>{set.name}</strong>
                        <div className="field-help">{set.kind === 'image'
                          ? t('图像验证 · {0} 张图片', new Set(set.items.flatMap(item => item.images?.map(ref => ref.image_id) ?? [])).size)
                          : 'T2I'}</div>
                      </td>
                      <td><span onMouseEnter={showOverflowTitle}>{set.description || '—'}</span></td>
                      <td data-label={t('提示词')}>{t('{0} 条', set.items?.length || 0)}
                        <div className="field-help">{t('使用触发词')} {set.items.filter(row => row.use_trigger).length}</div>
                      </td>
                      <td>{formatDate(set.updated_at)}</td>
                      <td>
                        <div className="row-actions">
                          <button className="icon-button" type="button" title={t('导出 ZIP')} aria-label={t('导出「{0}」', set.name)}
                            disabled={!!exporting} onClick={() => exportSet(set)}>
                            {exporting === set.id ? <LoaderCircle size={16} className="spin" /> : <Download size={16} />}
                          </button>
                          <button className="icon-button" type="button" title={t('移除旧触发词并另存')} aria-label={t('移除旧触发词并另存')}
                            onClick={() => setDialog({ kind: 'remove-trigger', set })}>
                            <Scissors size={16} aria-hidden="true" />
                          </button>
                          <button className="icon-button" type="button" title={t('编辑集合')} onClick={() => openPromptDialog(set)}>
                            <Pencil size={16} aria-hidden="true" />
                          </button>
                          <button className="icon-button" type="button" title={t('删除集合')} onClick={() => deletePromptSet(set.id)}>
                            <Trash2 size={16} aria-hidden="true" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <StatePanel icon={Sparkles} title={t('暂无验证词集合')} />
            )}
          </div>
        </section>
      )}

      <section className={preference ? 'panel training-datasets rl-cache' : 'panel'}>
        <div className="panel-heading cache-heading">
          <h2>{cacheLabel}</h2>
          <div className="training-inline-actions">
            {sources.length > 0 && (
              <select aria-label={t('按{0}筛选缓存及构建记录', sourceLabel)} value={activeId}
                onChange={(event) => setFilter(event.target.value)}>
                <option value="">{preference === true ? t('全部 RL 数据集') : t('全部{0}', sourceLabel)}</option>
                {sources.map(({ id, name }) => <option key={id} value={id}>{sourceOption(id, name)}</option>)}
              </select>
            )}
            {!models.length && <a className="text-link" href="#/training-models">{t('去绑定本地模型')}</a>}
            <button className="button primary" type="button" onClick={openCacheDialog}
              disabled={!sources.length || !models.length}
              title={!sources.length ? (training && !masked ? t('请先导出数据集') : t('请先新建集合')) : !models.length ? t('请先绑定支持此缓存的模型') : undefined}>
              <Zap size={16} aria-hidden="true" />{newCacheLabel}
            </button>
          </div>
        </div>

        {!training && (
          <p className="field-help cache-reuse-note">
            {t('同一集合可按不同触发词生成多份缓存。最终提示词、输入图和编码条件相同时复用编码。')}
          </p>
        )}
        <div className="table-scroll">
          {caches.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>{t('缓存 ID')}</th>
                  <th>{sourceLabel}</th>
                  {training && <th>{t('分辨率')}</th>}
                  <th>{t('精度')}</th>
                  <th>{t('条目数')}</th>
                  <th>{t('体积')}</th>
                  <th>{t('同步节点')}</th>
                  <th>{t('状态')}</th>
                  <th style={{ textAlign: 'right' }}>{t('操作')}</th>
                </tr>
              </thead>
              <tbody>
                {caches.map((c) => {
                  const isDeleting = deletingCacheId === c.id
                  const job = precacheJobs.find((item) => item.feature_cache_id === c.id)
                  const building = job ? isActivePrecache(job) : c.status === 'building'
                  const disableDelete = isDeleting || !!controllingId || building
                  const paused = job?.status === 'paused' || job?.status === 'pausing'
                  return (
                    <tr key={c.id}>
                      <td>
                        <strong className="training-ink" title={c.cache_key}>{c.id}</strong>
                        <div className="field-help" title={c.model_id}>{localModels.find(m => m.id === c.model_id)?.display_name ?? c.model_id}</div>
                        {!training && (
                          <div className="field-help">
                            {isCurrentManifest(c, valPromptSets.find((s) => s.id === c.val_prompt_set_id))
                              ? t('当前清单') : c.cache_key?.startsWith('vpm2_') ? t('历史清单') : t('旧版整组')} · {formatDate(c.created_at)}
                          </div>
                        )}
                      </td>
                      <td data-label={sourceLabel}>
                        <span className="cache-source" title={sourceName(c)}>{sourceName(c)}</span>
                        {!training && <div className="field-help cache-source" title={triggerLabel(c.trigger_word)}>{triggerLabel(c.trigger_word)}</div>}
                        {c.image_conditioning && <div className="field-help">
                          {c.image_conditioning.width} × {c.image_conditioning.height} · {t('图像验证')}
                        </div>}
                      </td>
                      {training && <td data-label={t('分辨率')}><code>{c.resolution_profile || t('通用')}</code></td>}
                      <td data-label={t('精度')}><code>{c.text_encoder_precision}</code></td>
                      <td data-label={t('条目数')}>{job?.can_resume && !job.processed_count ? t('待核验') : digits.format(c.item_count || job?.processed_count || 0)}</td>
                      <td data-label={t('体积')}>{formatBytes(c.total_bytes || null)}</td>
                      <td data-label={t('同步节点')}><code>{(c.synced_nodes || []).join(', ') || '—'}</code></td>
                      <td data-label={t('状态')}>
                        {paused ? <Status status={job.status} /> : (
                          <span className={`status status-${c.status === 'ready' ? 'succeeded' : c.status === 'building' ? 'running' : 'failed'}`}>
                            <i />{cacheLabels[c.status] ?? c.status}
                          </span>
                        )}
                      </td>
                      <td>
                        <div className="row-actions">
                          <button
                            className="icon-button"
                            type="button"
                            title={building ? t('构建中不可删除') : t('删除缓存')}
                            disabled={disableDelete}
                            onClick={() => deleteFeatureCache(c, job)}
                          >
                            {isDeleting ? <LoaderCircle size={16} className="spin" aria-hidden="true" /> : <Trash2 size={16} aria-hidden="true" />}
                          </button>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          ) : (
            <StatePanel icon={Layers} title={preference === true ? t('暂无 RL 特征缓存') : t('暂无{0}', cacheLabel)} />
          )}
        </div>
      </section>

      <PrecacheJobs jobs={precacheJobs} sourceName={sourceName} busyId={controllingId}
        deletingCacheId={deletingCacheId} onControl={controlPrecache} />

      {dialog?.kind === 'image' && <ImageValidationDialog set={dialog.set} onSaved={onSetSaved} onClose={closeDialog} />}
      {dialog?.kind === 'import' && <ImportValidationDialog sets={valPromptSets} onSaved={onSetSaved} onClose={closeDialog} />}
      {dialog?.kind === 'remove-trigger' && (
        <RemoveTriggerDialog set={dialog.set} sets={valPromptSets} onSaved={onSetSaved} onClose={closeDialog} />
      )}
      {dialog?.kind === 'prompts' && (
        <Dialog
          title={editingSet ? t('编辑验证词集合') : t('新建验证词集合')}
          className="training-wide-dialog prompt-set-dialog"
          onClose={closeDialog}
          busy={busy}
        >
          <form ref={promptPage.form} onSubmit={savePromptSet}>
            <fieldset disabled={busy} className="dialog-body">
              <div className="training-two-col">
                <label className="field">
                  {t('集合名称')}
                  <input value={promptForm.name} onChange={(e) => setPromptForm({ ...promptForm, name: e.target.value })} maxLength={120} required />
                </label>
                <label className="field">
                  {t('说明')}
                  <input value={promptForm.description} onChange={(e) => setPromptForm({ ...promptForm, description: e.target.value })} maxLength={500} />
                </label>
              </div>
              {editingSet && (
                <p className="field-help">{t('保存时自动复用已有单条编码，缺少的提示词需手动补算。已创建的训练和评测仍使用原有快照。')}</p>
              )}
              <TriggerActions items={promptForm.items} onChange={use_trigger => setPromptForm(
                cur => ({ ...cur, items: cur.items.map(row => ({ ...row, use_trigger })) })
              )} />
              {promptPage.mapRows((item, idx) => (
                <div className="training-prompt-row" data-case={idx} key={idx} onMouseEnter={positionPromptTip}>
                  <input
                    value={item.label}
                    onChange={(e) => updatePromptRow(idx, 'label', e.target.value)}
                    aria-label={t('标签 {0}', idx + 1)}
                    maxLength={120}
                    placeholder={t('标签 #{0}', idx + 1)}
                  />
                  <input
                    value={item.prompt_text}
                    onChange={(e) => updatePromptRow(idx, 'prompt_text', e.target.value)}
                    placeholder={t('输入验证词')}
                    aria-label={t('验证词 {0}', idx + 1)}
                    maxLength={4000}
                    required
                  />
                  <input
                    inputMode="numeric"
                    pattern="[0-9]+"
                    maxLength={19}
                    value={item.seed}
                    onChange={(e) => updatePromptRow(idx, 'seed', e.target.value)}
                    aria-label={t('随机种子 {0}', idx + 1)}
                    placeholder="42"
                  />
                  <TriggerCheckbox index={idx} checked={!!item.use_trigger}
                    onChange={enabled => updatePromptRow(idx, 'use_trigger', enabled)} />
                  <div className="row-actions">
                    <button className="icon-button" type="button" aria-label={t('上移验证词 {0}', idx + 1)}
                      disabled={!idx} onClick={() => movePromptRow(idx, idx - 1)}><ArrowUp size={15} /></button>
                    <button className="icon-button" type="button" aria-label={t('下移验证词 {0}', idx + 1)}
                      disabled={idx === promptForm.items.length - 1} onClick={() => movePromptRow(idx, idx + 1)}><ArrowDown size={15} /></button>
                    <button className="icon-button" type="button" title={t('移除该条提示词')}
                      disabled={promptForm.items.length <= 1} onClick={() => removePromptRow(idx)}><X size={15} /></button>
                  </div>
                  {(item.label || item.prompt_text) && (
                    <div className="prompt-row-tip" role="tooltip">
                      <div>
                        <strong>{item.label || t('验证词 {0}', idx + 1)}</strong>
                        <span>{t('种子 {0}', item.seed === '' ? 42 : item.seed)}</span>
                      </div>
                      {item.prompt_text}
                    </div>
                  )}
                </div>
              ))}
              <button
                className="button subtle"
                type="button"
                disabled={promptForm.items.length >= maxValidationPrompts}
                onClick={() => {
                  promptPage.showRow(promptForm.items.length)
                  setPromptForm((c) => ({ ...c, items: [...c.items, { label: '', prompt_text: '', seed: 42, use_trigger: true }] }))
                }}
              >
                <Plus size={14} aria-hidden="true" />{t('添加验证词')}
              </button>
            </fieldset>
            <div className="dialog-actions">
              {error && <Notice>{error}</Notice>}
              {promptPage.controls}
              <span className="field-help">{t('{0} 条用例', promptForm.items.length)}</span>
              <button className="button secondary" type="button" onClick={closeDialog} disabled={busy}>{t('取消')}</button>
              <button className="button primary" type="submit" disabled={busy}>
                {busy ? t('保存中…') : editingSet ? t('保存修改') : t('保存集合')}
              </button>
            </div>
          </form>
        </Dialog>
      )}

      {dialog?.kind === 'train' && (
        <Dialog title={newCacheLabel} onClose={closeDialog} busy={busy}>
          <form onSubmit={submitTrainCache}>
            <fieldset disabled={busy} className="dialog-body">
              {error && <Notice>{error}</Notice>}
              <label className="field">
                {t('数据集')}
                <select aria-label={t('数据集')} value={trainCacheForm.dataset_id} onChange={e => selectDataset(e.target.value)} required>
                  {buildable.map((d) => <option key={d.id} value={d.id}>{t('{0} ({1} 张)', sourceOption(d.id, datasetLabel(d)), d.sample_count)}</option>)}
                </select>
              </label>
              {modelField}
              {imageField}
              <label className="field">
                {t('分辨率')}
                <select required value={chosen?.name ?? ''} onChange={(e) => setTrainCacheForm({ ...trainCacheForm, preset_name: e.target.value })}>
                  {presets.map((p) => <option key={p.name} value={p.name}>{resolutionLabel(p)}</option>)}
                </select>
              </label>
              <label className="training-check-row">
                <input
                  type="checkbox"
                  disabled={!multiNode}
                  checked={multiNode && trainCacheForm.dual_node}
                  onChange={(e) => setTrainCacheForm({ ...trainCacheForm, dual_node: e.target.checked })}
                />
                <span>{t('双机并行编码（spark-0 和 spark-1）')}</span>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={closeDialog} disabled={busy}>{t('取消')}</button>
              <button className="button primary" type="submit" disabled={busy || !encoder || !chosen}>{busy ? t('提交中…') : t('开始构建缓存')}</button>
            </div>
          </form>
        </Dialog>
      )}

      {dialog?.kind === 'validation' && (
        <Dialog title={t('生成验证词缓存')} onClose={closeDialog} busy={busy}>
          <form onSubmit={submitValCache}>
            <fieldset disabled={busy} className="dialog-body">
              {error && <Notice>{error}</Notice>}
              <label className="field">
                {t('验证词集合')}
                <select value={valCacheForm.val_prompt_set_id} onChange={(e) => setValCacheForm({ ...valCacheForm, val_prompt_set_id: e.target.value })} required>
                  {valPromptSets.map((s) => <option key={s.id} value={s.id}>{t('{0} ({1} 条)', s.name, s.items?.length || 0)} · {s.kind === 'image' ? t('图像验证') : 'T2I'}</option>)}
                </select>
              </label>
              {modelField}
              {imageField}
              {cacheSet && <CacheTrigger set={cacheSet} datasets={allDatasets} modelId={selected?.id} />}
              {visual && selected && <div key={selected.id} className="training-two-col">
                <label className="field">{t('宽度（px）')}<input name="width" type="number" min={256} max={4096} step={32}
                  defaultValue={selected.profile.defaults?.validation_width ?? 1920} required /></label>
                <label className="field">{t('高度（px）')}<input name="height" type="number" min={256} max={4096} step={32}
                  defaultValue={selected.profile.defaults?.validation_height ?? 1088} required /></label>
                <GuidanceFields profile={selected.profile} scale={cfg} negative={negative} onScale={setScale} onNegative={setNegative} />
              </div>}
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={closeDialog} disabled={busy}>{t('取消')}</button>
              <button className="button primary" type="submit" disabled={busy || !encoder}>{busy ? t('提交中…') : t('开始编码')}</button>
            </div>
          </form>
        </Dialog>
      )}
    </div>
  )
}
