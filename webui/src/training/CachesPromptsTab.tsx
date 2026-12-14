import { useState, type SubmitEvent } from 'react'
import { Layers, LoaderCircle, Pencil, Plus, Sparkles, Trash2, X, Zap } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice, StatePanel, Status, digits, formatBytes, formatDate } from '../components'
import type { ResolutionPreset, TrainingCache, TrainingTabProps, ValPrompt, ValPromptSet } from './types'

type CacheProps = TrainingTabProps<'valPromptSets' | 'caches' | 'precacheJobs' | 'datasets' | 'localModels' | 'plugins'>
type PromptDraft = Omit<ValPrompt, 'seed'> & { seed: number | '' }
type CacheDialog = { kind: 'prompts'; setId: string | null } | { kind: 'train' | 'validation' }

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

export default function CachesPromptsTab({
  valPromptSets,
  caches,
  precacheJobs,
  datasets,
  localModels,
  plugins,
  onRefresh,
}: CacheProps) {
  const [error, setError] = useState('')
  const [infoMessage, setInfoMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [deletingCacheId, setDeletingCacheId] = useState('')
  const [dialog, setDialog] = useState<CacheDialog | null>(null)
  const editingSetId = dialog?.kind === 'prompts' ? dialog.setId : null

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

  function openPromptDialog(set?: ValPromptSet) {
    const items = set?.items ?? DEFAULT_PROMPTS
    setPromptForm({
      name: set?.name ?? '',
      description: set?.description ?? '',
      items: items.length ? items : [{ label: '', prompt_text: '', seed: 42 }],
    })
    setError('')
    setDialog({ kind: 'prompts', setId: set?.id ?? null })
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

  async function savePromptSet(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError('')
    setInfoMessage('')
    const isEdit = editingSetId !== null
    const endpoint = isEdit
      ? `/training/val-prompt-sets/${encodeURIComponent(editingSetId)}`
      : '/training/val-prompt-sets'
    try {
      await request(endpoint, {
        method: isEdit ? 'PUT' : 'POST',
        body: {
          name: promptForm.name,
          description: promptForm.description,
          items: promptForm.items.map((item) => ({
            label: item.label,
            prompt_text: item.prompt_text,
            seed: item.seed === '' ? 42 : item.seed,
          })),
        },
      })
      closeDialog()
      if (isEdit) {
        setInfoMessage('集合已更新。请重新生成验证词缓存以应用修改。')
      }
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, isEdit ? '更新验证词集合失败' : '保存验证词集合失败'))
    } finally {
      setBusy(false)
    }
  }

  async function deletePromptSet(id: string) {
    if (!window.confirm('删除该验证词集合？已生成的缓存将保留原快照。')) return
    setError('')
    setInfoMessage('')
    try {
      await request(`/training/val-prompt-sets/${encodeURIComponent(id)}`, { method: 'DELETE' })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '删除验证词集合失败'))
    }
  }

  async function deleteFeatureCache(cache: TrainingCache) {
    const nodesText = (cache.synced_nodes || []).length ? cache.synced_nodes.join(', ') : 'spark-0'
    const scopeHint = cache.cache_type === 'train_feature'
      ? `将删除所有在线节点（${nodesText}）上的缓存目录，约 ${formatBytes(cache.total_bytes)}。`
      : `将删除主节点（spark-0）上的验证词缓存，约 ${formatBytes(cache.total_bytes)}。`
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
      onRefresh()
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
      await request('/training/caches/val', {
        method: 'POST',
        body: {
          val_prompt_set_id: valCacheForm.val_prompt_set_id,
          model_id: valCacheForm.model_id,
          backend_id: valCacheForm.backend_id,
          text_encoder_precision: valCacheForm.text_encoder_precision,
        },
      })
      closeDialog()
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

      <section className="panel">
        <div className="panel-heading">
          <h2>验证词集合</h2>
          <div className="training-inline-actions">
            <button
              className="button secondary"
              type="button"
              onClick={() => {
                setError('')
                setInfoMessage('')
                setValCacheForm((c) => ({
                  ...c,
                  val_prompt_set_id: selectedId(valPromptSets, c.val_prompt_set_id),
                  model_id: selectedId(localModels, c.model_id),
                }))
                setDialog({ kind: 'validation' })
              }}
              disabled={!valPromptSets.length || !localModels.length}
              title={!valPromptSets.length ? '请先新建集合' : !localModels.length ? '请先绑定模型' : undefined}
            >
              <Sparkles size={16} aria-hidden="true" />生成验证词缓存
            </button>
            <button className="button primary" type="button" onClick={() => openPromptDialog()}>
              <Plus size={16} aria-hidden="true" />新建集合
            </button>
          </div>
        </div>

        <div className="table-scroll">
          {valPromptSets.length ? (
            <table className="task-table">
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
                    <td><strong className="training-ink">{set.name}</strong></td>
                    <td>{set.description || '—'}</td>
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

      <section className="panel">
        <div className="panel-heading">
          <h2>特征缓存</h2>
          <button
            className="button primary"
            type="button"
            disabled={!datasets.length || !localModels.length}
            title={!datasets.length ? '请先导出数据集' : !localModels.length ? '请先绑定模型' : undefined}
            onClick={() => {
              setError('')
              setInfoMessage('')
              setTrainCacheForm((c) => ({
                ...c,
                dataset_id: selectedId(datasets, c.dataset_id),
                model_id: selectedId(localModels, c.model_id),
              }))
              setDialog({ kind: 'train' })
            }}
          >
            <Zap size={16} aria-hidden="true" />新建训练缓存
          </button>
        </div>

        <div className="table-scroll">
          {caches.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>缓存 ID</th>
                  <th>类型</th>
                  <th>分辨率</th>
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
                  const disableDelete = isDeleting || c.status === 'building'
                  return (
                    <tr key={c.id}>
                      <td>
                        <strong className="training-ink" title={c.cache_key}>{c.id}</strong>
                      </td>
                      <td>
                        <span className="training-pill">
                          {c.cache_type === 'train_feature' ? '训练特征' : '验证词'}
                        </span>
                      </td>
                      <td><code>{c.resolution_profile || '通用'}</code></td>
                      <td><code>{c.text_encoder_precision}</code></td>
                      <td>{digits.format(c.item_count || 0)}</td>
                      <td>{formatBytes(c.total_bytes)}</td>
                      <td><code>{(c.synced_nodes || []).join(', ') || '—'}</code></td>
                      <td>
                        <span className={`status status-${c.status === 'ready' ? 'succeeded' : c.status === 'building' ? 'running' : 'failed'}`}>
                          <i />{cacheLabels[c.status] ?? c.status}
                        </span>
                      </td>
                      <td>
                        <div className="row-actions">
                          <button
                            className="icon-button"
                            type="button"
                            title={c.status === 'building' ? '构建中不可删除' : '删除缓存（级联清理所有节点磁盘）'}
                            disabled={disableDelete}
                            onClick={() => deleteFeatureCache(c)}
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
            <StatePanel icon={Layers} title="暂无特征缓存" />
          )}
        </div>
      </section>

      {precacheJobs.length > 0 && (
        <section className="panel">
          <div className="panel-heading">
            <h2>缓存构建记录</h2>
          </div>
          <div className="table-scroll">
            <table className="task-table">
              <thead>
                <tr>
                  <th>任务 ID</th>
                  <th>目标缓存</th>
                  <th>当前阶段</th>
                  <th>节点</th>
                  <th>状态</th>
                  <th>错误信息</th>
                </tr>
              </thead>
              <tbody>
                {precacheJobs.slice(0, 12).map((pj) => (
                  <tr key={pj.id}>
                    <td><code>{pj.id}</code></td>
                    <td><code>{pj.feature_cache_id}</code></td>
                    <td><code>{pj.current_stage}</code></td>
                    <td><code>{(pj.target_nodes || []).join(', ')}</code></td>
                    <td><Status status={pj.status} /></td>
                    <td className="calls-fail-note">{pj.error_detail || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {dialog?.kind === 'prompts' && (
        <Dialog
          title={editingSetId ? '编辑验证词集合' : '新建验证词集合'}
          className="training-wide-dialog"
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
              {editingSetId && (
                <p className="field-help">修改后需重新生成验证词缓存。</p>
              )}
              {promptForm.items.map((item, idx) => (
                <div className="training-prompt-row" key={idx}>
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
                    type="number"
                    min={0}
                    value={item.seed}
                    onChange={(e) => updatePromptRow(idx, 'seed', e.target.value === '' ? '' : e.target.valueAsNumber)}
                    aria-label={`随机种子 ${idx + 1}`}
                    placeholder="42"
                    title="固定 Seed"
                  />
                  <button
                    className="icon-button"
                    type="button"
                    title="移除该条提示词"
                    disabled={promptForm.items.length <= 1}
                    onClick={() => removePromptRow(idx)}
                  >
                    <X size={15} aria-hidden="true" />
                  </button>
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
                {busy ? '保存中…' : editingSetId ? '保存修改' : '保存集合'}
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
