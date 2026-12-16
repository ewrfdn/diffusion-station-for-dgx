import { useState, type MouseEvent, type SubmitEvent } from 'react'
import { ArrowDown, ArrowUp, Layers, LoaderCircle, Pencil, Plus, Sparkles, Trash2, X, Zap } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice, StatePanel, Status, digits, formatBytes, formatDate } from '../components'
import { DatasetsPanel } from './ModelsDatasetsTab'
import PrecacheJobs, { isActivePrecache } from './PrecacheJobs'
import type { CacheSource, PrecacheJob, ResolutionPreset, TrainingCache, TrainingTabProps, ValPrompt, ValPromptSet } from './types'
import { isCurrentManifest, refreshPromptManifests } from './validationManifests'

interface CacheProps extends TrainingTabProps<'valPromptSets' | 'caches' | 'precacheJobs' | 'datasets' | 'collections' | 'localModels' | 'plugins'> {
  cacheType: CacheSource['cache_type']
}
type PromptDraft = Omit<ValPrompt, 'seed'> & { seed: string | number }
type CacheDialog = { kind: 'prompts'; set?: ValPromptSet } | { kind: 'train' | 'validation' }

interface CacheDeletion {
  total_freed_bytes: number
  deleted_nodes: string[]
  failed_nodes: Record<string, string>
  partial: boolean
}

const cacheLabels: Record<TrainingCache['status'], string> = {
  ready: '就绪', building: '构建中', failed: '失败', evicted: '已清理',
}

const DEFAULT_PROMPTS: PromptDraft[] = [
  { label: '雨夜机甲少女', prompt_text: '雨夜霓虹街头，身穿深色风衣的机械少女回眸撑伞，湿润柏油路倒映彩色灯光', seed: 42 },
  { label: '中世纪酒馆', prompt_text: '中世纪木质酒馆室内，戴着尖顶帽的猫耳少年正在木桌前翻阅发光古籍，壁炉暖光照亮侧脸', seed: 42 },
  { label: '雪景铁道空镜', prompt_text: '冬日清晨的雪景乡间铁道空镜，白色积雪覆盖铁轨与道口栏杆，远处山峦笼罩浅蓝晨雾', seed: 42 },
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
  collections,
  valPromptSets,
  caches: allCaches,
  precacheJobs: allJobs,
  datasets,
  localModels,
  plugins,
  onRefresh,
}: CacheProps) {
  const training = cacheType === 'train_feature'
  const cacheLabel = training ? '训练特征缓存' : '验证词缓存'
  const sourceLabel = training ? '训练数据集' : '验证集合'
  const sources = training ? datasets.map(({ id, display_name }) => ({ id, name: display_name })) : valPromptSets
  const names = new Map(sources.map(({ id, name }) => [id, name]))
  const [filter, setFilter] = useState('')
  const activeId = names.has(filter) ? filter : ''
  const matches = (entry: CacheSource) => entry.cache_type === cacheType && (!activeId || sourceId(entry) === activeId)
  const caches = allCaches.filter(matches)
  const precacheJobs = allJobs.filter(matches)
  function sourceName(entry: CacheSource) {
    const id = sourceId(entry)
    return id ? names.get(id) ?? id : '原集合已删除'
  }

  const [error, setError] = useState('')
  const [infoMessage, setInfoMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [deletingCacheId, setDeletingCacheId] = useState('')
  const [controllingId, setControllingId] = useState('')
  const [dialog, setDialog] = useState<CacheDialog | null>(null)
  const editingSet = dialog?.kind === 'prompts' ? dialog.set : undefined

  const [promptForm, setPromptForm] = useState({ name: '', description: '', items: DEFAULT_PROMPTS })
  const firstModel = plugins.models?.[0]
  const presets: ResolutionPreset[] = firstModel?.resolution_presets?.length ? firstModel.resolution_presets : [
    { name: '720p_ar', label: '720p 动态长宽比 (1280x704)', mode: 'max_pixels', max_pixels: 921600, align_multiple: 32 },
    { name: '1080p_ar', label: '1080p 动态长宽比 (1920x1056)', mode: 'max_pixels', max_pixels: 2073600, align_multiple: 32 },
  ]

  const [trainCacheForm, setTrainCacheForm] = useState({
    dataset_id: datasets[0]?.id || '',
    model_id: localModels[0]?.id || '',
    backend_id: plugins.backends?.[0]?.id || 'diffsynth_studio',
    text_encoder_precision: 'bf16',
    preset_name: presets[0]?.name || '720p_ar',
    dual_node: true,
  })

  const [valCacheForm, setValCacheForm] = useState({
    val_prompt_set_id: valPromptSets[0]?.id || '',
    model_id: localModels[0]?.id || '',
    backend_id: plugins.backends?.[0]?.id || 'diffsynth_studio',
    text_encoder_precision: 'bf16',
  })

  function closeDialog() {
    setDialog(null)
    setError('')
  }

  function openCacheDialog() {
    setError('')
    setInfoMessage('')
    if (training) {
      setTrainCacheForm((form) => ({
        ...form, dataset_id: activeId || selectedId(datasets, form.dataset_id),
        model_id: selectedId(localModels, form.model_id),
      }))
      setDialog({ kind: 'train' })
    } else {
      setValCacheForm((form) => ({
        ...form, val_prompt_set_id: activeId || selectedId(valPromptSets, form.val_prompt_set_id),
        model_id: selectedId(localModels, form.model_id),
      }))
      setDialog({ kind: 'validation' })
    }
  }

  function openPromptDialog(set?: ValPromptSet) {
    const items = set?.items.map(({ label, prompt_text, seed, seed_text }) => ({
      label, prompt_text, seed: seed_text ?? seed,
    })) ?? DEFAULT_PROMPTS
    setPromptForm({
      name: set?.name ?? '',
      description: set?.description ?? '',
      items: items.length ? items : [{ label: '', prompt_text: '', seed: 42 }],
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
    const endpoint = editingSet
      ? `/training/val-prompt-sets/${encodeURIComponent(editingSet.id)}`
      : '/training/val-prompt-sets'
    try {
      const items = promptForm.items.map(({ label, prompt_text, seed }) => ({
        label, prompt_text, seed: seed === '' ? 42 : seed,
      }))
      await request(endpoint, {
        method: editingSet ? 'PUT' : 'POST',
        body: { name: promptForm.name, description: promptForm.description, items },
      })
      if (editingSet) {
        const message = await refreshPromptManifests(editingSet, items, allCaches)
        setInfoMessage('集合已更新。' + message)
      }
      closeDialog()
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, editingSet ? '更新验证词集合失败' : '保存验证词集合失败'))
    } finally {
      setBusy(false)
    }
  }

  async function deletePromptSet(id: string) {
    if (!window.confirm('删除该验证词集合？已有独立评测的图片和提示词会保留。')) return
    setError('')
    setInfoMessage('')
    try {
      await request(`/training/val-prompt-sets/${encodeURIComponent(id)}`, { method: 'DELETE' })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '删除验证词集合失败'))
    }
  }

  async function controlPrecache(job: PrecacheJob, action: 'pause' | 'resume') {
    setControllingId(job.id)
    setError('')
    setInfoMessage('')
    try {
      await request(`/training/precache-jobs/${encodeURIComponent(job.id)}/${action}`, { method: 'POST' })
    } catch (failure) {
      setError(describeError(failure, action === 'pause' ? '暂停缓存构建失败' : '继续缓存构建失败'))
    } finally {
      await onRefresh()
      setControllingId('')
    }
  }

  async function deleteFeatureCache(cache: TrainingCache, job?: PrecacheJob) {
    const nodesText = cache.synced_nodes?.join(', ') || job?.target_nodes.join(', ') || 'spark-0'
    const interrupted = job?.status === 'paused' || job?.status === 'failed'
    const scopeHint = cache.cache_key?.startsWith('vpm2_')
      ? '将删除此清单。其他清单引用的编码和独立评测结果会保留。'
      : interrupted
      ? `将清除节点（${nodesText}）上已生成的缓存，删除后无法从断点继续。`
      : `将删除节点（${nodesText}）上的缓存目录，约 ${formatBytes(cache.total_bytes)}。`
    if (
      !window.confirm(
        `确认删除缓存 ${cache.id}？\n${scopeHint}\n历史训练任务、Checkpoint 和采样图记录将保留。`,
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
          .join('；')
        setError(`${cache.id} 清理不完整，已清理 ${cleanedNodes}，释放 ${freedText}。待恢复后重试失败节点（${failedDetail}）。`)
      } else {
        setInfoMessage(`已删除 ${cleanedNodes} 上的缓存 ${cache.id}，释放 ${freedText}。`)
      }
      await onRefresh()
    } catch (failure) {
      setError(describeError(failure, `删除缓存 ${cache.id} 失败`))
    } finally {
      setDeletingCacheId('')
    }
  }

  async function submitTrainCache(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError('')
    const chosen = presets.find((p) => p.name === trainCacheForm.preset_name) || presets[0]
    try {
      await request('/training/caches/train', {
        method: 'POST',
        body: {
          dataset_id: trainCacheForm.dataset_id,
          model_id: trainCacheForm.model_id,
          backend_id: trainCacheForm.backend_id,
          target_nodes: trainCacheForm.dual_node ? ['spark-0', 'spark-1'] : ['spark-0'],
          text_encoder_precision: trainCacheForm.text_encoder_precision,
          resolution_profile: {
            name: chosen.name,
            mode: chosen.mode || 'max_pixels',
            max_pixels: chosen.max_pixels,
            width: chosen.width ?? null,
            height: chosen.height ?? null,
            align_multiple: chosen.align_multiple || 32,
          },
        },
      })
      closeDialog()
      if (activeId) setFilter(trainCacheForm.dataset_id)
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '提交训练缓存任务失败'))
    } finally {
      setBusy(false)
    }
  }

  async function submitValCache(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      const result = await request<{ reused_count?: number; missing_count?: number; feature_cache: TrainingCache }>('/training/caches/val', {
        method: 'POST',
        body: {
          val_prompt_set_id: valCacheForm.val_prompt_set_id,
          model_id: valCacheForm.model_id,
          backend_id: valCacheForm.backend_id,
          text_encoder_precision: valCacheForm.text_encoder_precision,
        },
      })
      closeDialog()
      if (result.reused_count !== undefined && result.missing_count !== undefined) {
        setInfoMessage(`清单 ${result.feature_cache.id} · 复用 ${result.reused_count} 项，待编码 ${result.missing_count} 条。`)
      }
      if (activeId) setFilter(valCacheForm.val_prompt_set_id)
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '提交验证词缓存任务失败'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="training-stack">
      {error && !dialog && <Notice>{error}</Notice>}
      {infoMessage && (
        <div className="training-info-banner" role="status">
          <span>{infoMessage}</span>
          <button className="icon-button" type="button" aria-label="关闭提示" onClick={() => setInfoMessage('')}>
            <X size={15} aria-hidden="true" />
          </button>
        </div>
      )}

      {training ? (
        <DatasetsPanel
          datasets={datasets}
          collections={collections}
          onRefresh={onRefresh}
          onDeleted={(dataset) => {
            if (filter === dataset.id) setFilter('')
            setError('')
            setInfoMessage(`已删除训练数据集「${dataset.display_name}」。`)
          }}
        />
      ) : (
        <section className="panel">
          <div className="panel-heading">
            <h2>验证词集合</h2>
            <button className="button primary" type="button" onClick={() => openPromptDialog()}>
              <Plus size={16} aria-hidden="true" />新建集合
            </button>
          </div>

          <div className="table-scroll">
            {valPromptSets.length ? (
              <table className="task-table prompt-set-table">
                <thead>
                  <tr>
                    <th>集合名称</th>
                    <th>说明</th>
                    <th>提示词</th>
                    <th>更新时间</th>
                    <th style={{ textAlign: 'right' }}>操作</th>
                  </tr>
                </thead>
                <tbody>
                  {valPromptSets.map((set) => (
                    <tr key={set.id}>
                      <td><strong className="training-ink" onMouseEnter={showOverflowTitle}>{set.name}</strong></td>
                      <td><span onMouseEnter={showOverflowTitle}>{set.description || '—'}</span></td>
                      <td>{set.items?.length || 0} 条</td>
                      <td>{formatDate(set.updated_at)}</td>
                      <td>
                        <div className="row-actions">
                          <button className="icon-button" type="button" title="编辑集合" onClick={() => openPromptDialog(set)}>
                            <Pencil size={16} aria-hidden="true" />
                          </button>
                          <button className="icon-button" type="button" title="删除集合" onClick={() => deletePromptSet(set.id)}>
                            <Trash2 size={16} aria-hidden="true" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <StatePanel icon={Sparkles} title="暂无验证词集合" />
            )}
          </div>
        </section>
      )}

      <section className="panel">
        <div className="panel-heading cache-heading">
          <h2>{cacheLabel}</h2>
          <div className="training-inline-actions">
            {sources.length > 0 && (
              <select aria-label={`按${sourceLabel}筛选缓存及构建记录`} value={activeId}
                onChange={(event) => setFilter(event.target.value)}>
                <option value="">全部{sourceLabel}</option>
                {sources.map(({ id, name }) => <option key={id} value={id}>{name}</option>)}
              </select>
            )}
            {!localModels.length && <a className="text-link" href="#/training-models">去绑定本地模型</a>}
            <button className="button primary" type="button" onClick={openCacheDialog}
              disabled={!sources.length || !localModels.length}
              title={!sources.length ? (training ? '请先导出数据集' : '请先新建集合') : !localModels.length ? '请先绑定模型' : undefined}>
              <Zap size={16} aria-hidden="true" />{training ? '新建训练缓存' : '生成验证词缓存'}
            </button>
          </div>
        </div>

        {!training && (
          <p className="field-help cache-reuse-note">
            同一编码配置下，跨集合的相同提示词只编码一次。修改种子、标签或顺序只更新清单。旧版整组缓存可继续用于训练。
          </p>
        )}
        <div className="table-scroll">
          {caches.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>缓存 ID</th>
                  <th>{sourceLabel}</th>
                  {training && <th>分辨率</th>}
                  <th>精度</th>
                  <th>条目数</th>
                  <th>体积</th>
                  <th>同步节点</th>
                  <th>状态</th>
                  <th style={{ textAlign: 'right' }}>操作</th>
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
                        {!training && (
                          <div className="field-help">
                            {isCurrentManifest(c, valPromptSets.find((s) => s.id === c.val_prompt_set_id))
                              ? '当前清单' : c.cache_key?.startsWith('vpm2_') ? '历史清单' : '旧版整组'} · {formatDate(c.created_at)}
                          </div>
                        )}
                      </td>
                      <td>
                        <span className="cache-source" title={sourceName(c)}>{sourceName(c)}</span>
                      </td>
                      {training && <td><code>{c.resolution_profile || '通用'}</code></td>}
                      <td><code>{c.text_encoder_precision}</code></td>
                      <td>{job?.can_resume && !job.processed_count ? '待核验' : digits.format(c.item_count || job?.processed_count || 0)}</td>
                      <td>{formatBytes(c.total_bytes || null)}</td>
                      <td><code>{(c.synced_nodes || []).join(', ') || '—'}</code></td>
                      <td>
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
                            title={building ? '构建中不可删除' : '删除缓存'}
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
            <StatePanel icon={Layers} title={`暂无${cacheLabel}`} />
          )}
        </div>
      </section>

      <PrecacheJobs jobs={precacheJobs} sourceName={sourceName} busyId={controllingId}
        deletingCacheId={deletingCacheId} onControl={controlPrecache} />

      {dialog?.kind === 'prompts' && (
        <Dialog
          title={editingSet ? '编辑验证词集合' : '新建验证词集合'}
          className="training-wide-dialog prompt-set-dialog"
          onClose={closeDialog}
          busy={busy}
        >
          <form onSubmit={savePromptSet}>
            <fieldset disabled={busy} className="dialog-body">
              {error && <Notice>{error}</Notice>}
              <div className="training-two-col">
                <label className="field">
                  集合名称
                  <input value={promptForm.name} onChange={(e) => setPromptForm({ ...promptForm, name: e.target.value })} maxLength={120} required />
                </label>
                <label className="field">
                  说明
                  <input value={promptForm.description} onChange={(e) => setPromptForm({ ...promptForm, description: e.target.value })} maxLength={500} />
                </label>
              </div>
              {editingSet && (
                <p className="field-help">保存时自动复用已有单条编码，缺少的提示词需手动补算。已创建的训练和评测仍使用原有快照。</p>
              )}
              {promptForm.items.map((item, idx) => (
                <div className="training-prompt-row" key={idx} onMouseEnter={positionPromptTip}>
                  <input
                    value={item.label}
                    onChange={(e) => updatePromptRow(idx, 'label', e.target.value)}
                    aria-label={`标签 ${idx + 1}`}
                    maxLength={120}
                    placeholder={`标签 #${idx + 1}`}
                  />
                  <input
                    value={item.prompt_text}
                    onChange={(e) => updatePromptRow(idx, 'prompt_text', e.target.value)}
                    placeholder="输入验证词"
                    aria-label={`验证词 ${idx + 1}`}
                    maxLength={4000}
                    required
                  />
                  <input
                    inputMode="numeric"
                    pattern="[0-9]+"
                    maxLength={19}
                    value={item.seed}
                    onChange={(e) => updatePromptRow(idx, 'seed', e.target.value)}
                    aria-label={`随机种子 ${idx + 1}`}
                    placeholder="42"
                  />
                  <div className="row-actions">
                    <button className="icon-button" type="button" aria-label={`上移验证词 ${idx + 1}`}
                      disabled={!idx} onClick={() => movePromptRow(idx, idx - 1)}><ArrowUp size={15} /></button>
                    <button className="icon-button" type="button" aria-label={`下移验证词 ${idx + 1}`}
                      disabled={idx === promptForm.items.length - 1} onClick={() => movePromptRow(idx, idx + 1)}><ArrowDown size={15} /></button>
                    <button className="icon-button" type="button" title="移除该条提示词"
                      disabled={promptForm.items.length <= 1} onClick={() => removePromptRow(idx)}><X size={15} /></button>
                  </div>
                  {(item.label || item.prompt_text) && (
                    <div className="prompt-row-tip" role="tooltip">
                      <div>
                        <strong>{item.label || `验证词 ${idx + 1}`}</strong>
                        <span>种子 {item.seed === '' ? 42 : item.seed}</span>
                      </div>
                      {item.prompt_text}
                    </div>
                  )}
                </div>
              ))}
              <button
                className="button subtle"
                type="button"
                disabled={promptForm.items.length >= 24}
                onClick={() => setPromptForm((c) => ({ ...c, items: [...c.items, { label: '', prompt_text: '', seed: 42 }] }))}
              >
                <Plus size={14} aria-hidden="true" />添加验证词
              </button>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={closeDialog} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy}>
                {busy ? '保存中…' : editingSet ? '保存修改' : '保存集合'}
              </button>
            </div>
          </form>
        </Dialog>
      )}

      {dialog?.kind === 'train' && (
        <Dialog title="新建训练缓存" onClose={closeDialog} busy={busy}>
          <form onSubmit={submitTrainCache}>
            <fieldset disabled={busy} className="dialog-body">
              {error && <Notice>{error}</Notice>}
              <label className="field">
                数据集
                <select value={trainCacheForm.dataset_id} onChange={(e) => setTrainCacheForm({ ...trainCacheForm, dataset_id: e.target.value })} required>
                  {datasets.map((d) => <option key={d.id} value={d.id}>{d.display_name} ({d.sample_count} 张)</option>)}
                </select>
              </label>
              <label className="field">
                基础模型
                <select value={trainCacheForm.model_id} onChange={(e) => setTrainCacheForm({ ...trainCacheForm, model_id: e.target.value })} required>
                  {localModels.map((m) => <option key={m.id} value={m.id}>{m.display_name}</option>)}
                </select>
              </label>
              <label className="field">
                分辨率
                <select value={trainCacheForm.preset_name} onChange={(e) => setTrainCacheForm({ ...trainCacheForm, preset_name: e.target.value })}>
                  {presets.map((p) => <option key={p.name} value={p.name}>{p.label || p.name}</option>)}
                </select>
              </label>
              <label className="training-check-row">
                <input
                  type="checkbox"
                  checked={trainCacheForm.dual_node}
                  onChange={(e) => setTrainCacheForm({ ...trainCacheForm, dual_node: e.target.checked })}
                />
                <span>双机并行编码（spark-0 和 spark-1）</span>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={closeDialog} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy}>{busy ? '提交中…' : '开始构建缓存'}</button>
            </div>
          </form>
        </Dialog>
      )}

      {dialog?.kind === 'validation' && (
        <Dialog title="生成验证词缓存" onClose={closeDialog} busy={busy}>
          <form onSubmit={submitValCache}>
            <fieldset disabled={busy} className="dialog-body">
              {error && <Notice>{error}</Notice>}
              <label className="field">
                验证词集合
                <select value={valCacheForm.val_prompt_set_id} onChange={(e) => setValCacheForm({ ...valCacheForm, val_prompt_set_id: e.target.value })} required>
                  {valPromptSets.map((s) => <option key={s.id} value={s.id}>{s.name} ({s.items?.length || 0} 条)</option>)}
                </select>
              </label>
              <label className="field">
                基础模型
                <select value={valCacheForm.model_id} onChange={(e) => setValCacheForm({ ...valCacheForm, model_id: e.target.value })} required>
                  {localModels.map((m) => <option key={m.id} value={m.id}>{m.display_name}</option>)}
                </select>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={closeDialog} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy}>{busy ? '提交中…' : '开始编码'}</button>
            </div>
          </form>
        </Dialog>
      )}
    </div>
  )
}
