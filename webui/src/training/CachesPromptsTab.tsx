import { t } from '../i18n'
import { useState, type MouseEvent, type SubmitEvent } from 'react'
import { Download, Images, Layers, LoaderCircle, Pencil, Plus, Scissors, Sparkles, Trash2, Upload, X, Zap } from 'lucide-react'
import { describeError, downloadZip, request } from '../api'
import { Dialog, Notice, StatePanel, Status, digits, formatBytes, formatDate, useConfirm } from '../components'
import { DatasetsPanel } from './ModelsDatasetsTab'
import { cacheEncoder, cacheModels, cacheOnly, resolutionLabel } from './cacheModels'
import { supportsPromptSet } from './modelProfiles'
import PrecacheJobs, { isActivePrecache } from './PrecacheJobs'
import { datasetLabel, datasetsForTab, type PreferenceTab } from './preferenceDatasets'
import type { CacheSource, PrecacheJob, ResolutionPreset, TrainingCache, TrainingTabProps, ValPromptSet } from './types'
import { isCurrentManifest } from './validationManifests'
import ValidationPromptDialog from './ValidationPromptDialog'
import { GuidanceFields, guidanceParams } from './GenerationFields'
import { CacheTrigger, triggerLabel, triggerRequest } from './CacheTrigger'
import ImageValidationDialog from './ImageValidationDialog'
import ImportValidationDialog from './ImportValidationDialog'
import RemoveTriggerDialog from './RemoveTriggerDialog'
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
  const { confirmAction, confirmDialog } = useConfirm()
  const training = cacheType === 'train_feature'
  const masked = preference === 'mask'
  const models = cacheModels(localModels, plugins, training, !!preference, masked)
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
  const cacheSet = !training ? valPromptSets.find(s => s.id === valCacheForm.val_prompt_set_id) : undefined
  const availableModels = models.filter(m => supportsPromptSet(m.model_profile_id, cacheSet))
  const selected = availableModels.find(m => m.id === selectedModelId)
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
    setError('')
    setDialog({ kind: set?.kind === 'image' ? 'image' : 'prompts', set })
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

  async function deletePromptSet(set: ValPromptSet) {
    if (!await confirmAction({
      title: t('删除验证集合'),
      subject: set.name,
      message: t('已有独立评测的图片和提示词会保留。'),
      confirmLabel: t('确认删除'),
      danger: true,
    })) return
    setError('')
    setInfoMessage('')
    try {
      await request(`/training/val-prompt-sets/${encodeURIComponent(set.id)}`, { method: 'DELETE' })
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
    if (!await confirmAction({
      title: t('删除缓存'),
      subject: cache.id,
      message: t('{0}\n历史训练任务、Checkpoint 和采样图记录将保留。', scopeHint),
      confirmLabel: t('确认删除'),
      danger: true,
    })) return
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
        {availableModels.map(m => <option key={m.id} value={m.id}>
          {m.display_name === m.profile.display_name ? m.display_name : `${m.display_name} · ${m.profile.display_name}`}
        </option>)}
      </select>
      {bound && !selected && <span className="field-help scan-warning">{t('导出时绑定的基础模型不可用。')}</span>}
      {!selected && availableModels.length !== models.length && <span className="field-help scan-warning">
        {t('MOSS-Image-Base 仅支持文生图，请选择文本验证集合或其他基础模型。')}
      </span>}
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
      {confirmDialog}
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
                          <button className="icon-button" type="button" title={t('删除集合')} onClick={() => deletePromptSet(set)}>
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
        <ValidationPromptDialog set={dialog.set} caches={allCaches} images={images}
          onClose={closeDialog} onSaved={message => {
            setInfoMessage(message)
            closeDialog()
            onRefresh()
          }} />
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
