import { useState } from 'react'
import { Layers, Plus, Sparkles, Trash2, Zap } from 'lucide-react'
import { describeError, request } from '../api.js'
import { Dialog, Notice, StatePanel, digits, formatDate } from '../components.jsx'
import { formatBytes } from './ClusterImagesTab.jsx'

const DEFAULT_PROMPTS = [
  { label: '雨夜机甲少女', prompt_text: '雨夜霓虹街头，身穿深色风衣的机械少女回眸撑伞，湿润柏油路倒映彩色灯光', seed: 42 },
  { label: '中世纪酒馆', prompt_text: '中世纪木质酒馆室内，戴着尖顶帽的猫耳少年正在木桌前翻阅发光古籍，壁炉暖光照亮侧脸', seed: 42 },
  { label: '雪景铁道空镜', prompt_text: '冬日清晨的雪景乡间铁道空镜，白色积雪覆盖铁轨与道口栏杆，远处山峦笼罩浅蓝晨雾', seed: 42 },
]

export default function CachesPromptsTab({
  valPromptSets,
  caches,
  precacheJobs,
  datasets,
  localModels,
  plugins,
  onRefresh,
}) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [showPromptDialog, setShowPromptDialog] = useState(false)
  const [showTrainCacheDialog, setShowTrainCacheDialog] = useState(false)
  const [showValCacheDialog, setShowValCacheDialog] = useState(false)

  const [setForm, setSetForm] = useState({ name: '', description: '', items: DEFAULT_PROMPTS })
  const firstModel = plugins.models?.[0]
  const presets = firstModel?.resolution_presets || [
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

  function updatePromptRow(idx, field, value) {
    setSetForm((cur) => ({
      ...cur,
      items: cur.items.map((item, i) => (i === idx ? { ...item, [field]: value } : item)),
    }))
  }

  async function savePromptSet(event) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      await request('/training/val-prompt-sets', {
        method: 'POST',
        body: {
          name: setForm.name,
          description: setForm.description,
          items: setForm.items.map((item) => ({
            label: item.label,
            prompt_text: item.prompt_text,
            seed: Number(item.seed) || 42,
          })),
        },
      })
      setShowPromptDialog(false)
      setSetForm({ name: '', description: '', items: DEFAULT_PROMPTS })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '保存验证词集合失败'))
    } finally {
      setBusy(false)
    }
  }

  async function deletePromptSet(id) {
    if (!window.confirm('确认删除该验证词集合？已生成的验证词缓存会保留快照不受影响。')) return
    try {
      await request(`/training/val-prompt-sets/${encodeURIComponent(id)}`, { method: 'DELETE' })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '删除验证词集合失败'))
    }
  }

  async function submitTrainCache(event) {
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
            width: null,
            height: null,
            align_multiple: chosen.align_multiple || 32,
          },
        },
      })
      setShowTrainCacheDialog(false)
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '提交训练缓存任务失败'))
    } finally {
      setBusy(false)
    }
  }

  async function submitValCache(event) {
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
      setShowValCacheDialog(false)
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '提交验证词缓存任务失败'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="training-stack">
      {error && <Notice>{error}</Notice>}

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h2>验证提示词集合（`val_prompt_sets`）</h2>
            <p className="field-help">集中维护 3~6 条跨域评测提示词；生成验证词缓存仅需在 Spark-0 单机跑 ~10 秒，纯文生图全分辨率通用。</p>
          </div>
          <div className="training-inline-actions">
            <button
              className="button secondary"
              type="button"
              onClick={() => {
                setValCacheForm((c) => ({
                  ...c,
                  val_prompt_set_id: c.val_prompt_set_id || valPromptSets[0]?.id || '',
                  model_id: c.model_id || localModels[0]?.id || '',
                }))
                setShowValCacheDialog(true)
              }}
              disabled={!valPromptSets.length || !localModels.length}
            >
              <Sparkles size={16} aria-hidden="true" />生成验证词缓存
            </button>
            <button className="button primary" type="button" onClick={() => setShowPromptDialog(true)}>
              <Plus size={16} aria-hidden="true" />新建验证词集合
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
                  <th>提示词条数</th>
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
            <StatePanel
              icon={Sparkles}
              title="尚未创建验证提示词集合"
              description="建议准备 3~6 条覆盖角色特写、室内光影、纯场景空镜的评测提示词，用于训练中途 6-Step 对比。"
            />
          )}
        </div>
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h2>独立特征缓存资产库（`feature_caches` 统一管理）</h2>
            <p className="field-help">方案 A：单次构建严格生成 1 个分辨率档位的训练缓存（720p 或 1080p）；一次编码完成后，后续修改 LR / BatchSize / Rank 秒开复用。</p>
          </div>
          <button
            className="button primary"
            type="button"
            disabled={!datasets.length || !localModels.length}
            onClick={() => {
              setTrainCacheForm((c) => ({
                ...c,
                dataset_id: c.dataset_id || datasets[0]?.id || '',
                model_id: c.model_id || localModels[0]?.id || '',
              }))
              setShowTrainCacheDialog(true)
            }}
          >
            <Zap size={16} aria-hidden="true" />新建训练特征缓存
          </button>
        </div>

        <div className="table-scroll">
          {caches.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>缓存 ID / Key</th>
                  <th>类型</th>
                  <th>分辨率档位</th>
                  <th>精度</th>
                  <th>条目数</th>
                  <th>体积</th>
                  <th>同步节点</th>
                  <th>状态</th>
                </tr>
              </thead>
              <tbody>
                {caches.map((c) => (
                  <tr key={c.id}>
                    <td>
                      <strong className="training-ink">{c.id}</strong>
                      <div className="field-help"><code>{c.cache_key}</code></div>
                    </td>
                    <td>
                      <span className="training-pill">
                        {c.cache_type === 'train_feature' ? '训练特征 (train)' : '验证词 (val · 仅主节点)'}
                      </span>
                    </td>
                    <td><code>{c.resolution_profile || '全分辨率通用'}</code></td>
                    <td><code>{c.text_encoder_precision}</code></td>
                    <td>{digits.format(c.item_count || 0)}</td>
                    <td>{formatBytes(c.total_bytes)}</td>
                    <td><code>{(c.synced_nodes || []).join(', ') || '—'}</code></td>
                    <td>
                      <span className={`status status-${c.status === 'ready' ? 'succeeded' : c.status === 'building' ? 'running' : 'failed'}`}>
                        <i />{c.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <StatePanel
              icon={Layers}
              title="暂无特征缓存资产"
              description="先分别生成一份「训练特征缓存」和一份「验证词缓存」，即可随时秒开纯 DiT 双机训练。"
            />
          )}
        </div>
      </section>

      {precacheJobs.length > 0 && (
        <section className="panel">
          <div className="panel-heading">
            <h2>缓存构建任务历史（`precache_jobs`）</h2>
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
                    <td><span className={`status status-${pj.status === 'queued' ? 'pending' : pj.status}`}><i />{pj.status}</span></td>
                    <td className="calls-fail-note">{pj.error_detail || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {showPromptDialog && (
        <Dialog title="新建验证提示词集合" className="training-wide-dialog" onClose={() => setShowPromptDialog(false)} busy={busy}>
          <form onSubmit={savePromptSet}>
            <fieldset disabled={busy} className="dialog-body">
              <div className="training-two-col">
                <label className="field">
                  集合名称
                  <input value={setForm.name} onChange={(e) => setSetForm({ ...setForm, name: e.target.value })} placeholder="二次元画风_3跨域基准" required />
                </label>
                <label className="field">
                  说明
                  <input value={setForm.description} onChange={(e) => setSetForm({ ...setForm, description: e.target.value })} placeholder="人物+光影+纯空镜" />
                </label>
              </div>
              {setForm.items.map((item, idx) => (
                <div className="training-prompt-row" key={idx}>
                  <input
                    value={item.label}
                    onChange={(e) => updatePromptRow(idx, 'label', e.target.value)}
                    placeholder={`标签 #${idx + 1}`}
                  />
                  <input
                    value={item.prompt_text}
                    onChange={(e) => updatePromptRow(idx, 'prompt_text', e.target.value)}
                    placeholder="输入验证提示词（不含系统模板）"
                    required
                  />
                  <input
                    type="number"
                    value={item.seed}
                    onChange={(e) => updatePromptRow(idx, 'seed', e.target.value)}
                    title="固定 Seed"
                  />
                </div>
              ))}
              <button
                className="button subtle"
                type="button"
                onClick={() => setSetForm((c) => ({ ...c, items: [...c.items, { label: '', prompt_text: '', seed: 42 }] }))}
              >
                <Plus size={14} aria-hidden="true" />添加一条提示词
              </button>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={() => setShowPromptDialog(false)} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy}>{busy ? '保存中…' : '保存集合'}</button>
            </div>
          </form>
        </Dialog>
      )}

      {showTrainCacheDialog && (
        <Dialog title="新建单分辨率训练特征缓存" onClose={() => setShowTrainCacheDialog(false)} busy={busy}>
          <form onSubmit={submitTrainCache}>
            <fieldset disabled={busy} className="dialog-body">
              <label className="field">
                选择导出数据集
                <select value={trainCacheForm.dataset_id} onChange={(e) => setTrainCacheForm({ ...trainCacheForm, dataset_id: e.target.value })} required>
                  {datasets.map((d) => <option key={d.id} value={d.id}>{d.display_name} ({d.sample_count} 张)</option>)}
                </select>
              </label>
              <label className="field">
                选择基础模型
                <select value={trainCacheForm.model_id} onChange={(e) => setTrainCacheForm({ ...trainCacheForm, model_id: e.target.value })} required>
                  {localModels.map((m) => <option key={m.id} value={m.id}>{m.display_name}</option>)}
                </select>
              </label>
              <label className="field">
                目标分辨率档位（单次生成 1 个分辨率）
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
                <span>启用 Spark-0 + Spark-1 双机 50/50 并行编码 + 200GbE 双向合并</span>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={() => setShowTrainCacheDialog(false)} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy}>{busy ? '提交中…' : '开始构建缓存'}</button>
            </div>
          </form>
        </Dialog>
      )}

      {showValCacheDialog && (
        <Dialog title="生成主节点验证词缓存（~10 秒，无需选分辨率）" onClose={() => setShowValCacheDialog(false)} busy={busy}>
          <form onSubmit={submitValCache}>
            <fieldset disabled={busy} className="dialog-body">
              <label className="field">
                选择验证词集合
                <select value={valCacheForm.val_prompt_set_id} onChange={(e) => setValCacheForm({ ...valCacheForm, val_prompt_set_id: e.target.value })} required>
                  {valPromptSets.map((s) => <option key={s.id} value={s.id}>{s.name} ({s.items?.length || 0} 条)</option>)}
                </select>
              </label>
              <label className="field">
                选择基础模型
                <select value={valCacheForm.model_id} onChange={(e) => setValCacheForm({ ...valCacheForm, model_id: e.target.value })} required>
                  {localModels.map((m) => <option key={m.id} value={m.id}>{m.display_name}</option>)}
                </select>
              </label>
              <p className="field-help">纯文生图验证词只走 Qwen3-VL 文本编码器，仅存在 Spark-0 本地，720p 与 1080p 训练均可直接复用。</p>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={() => setShowValCacheDialog(false)} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy}>{busy ? '提交中…' : '开始编码'}</button>
            </div>
          </form>
        </Dialog>
      )}
    </div>
  )
}
