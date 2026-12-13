import { useState } from 'react'
import { Box, Database, Eye, FolderOpen, PackageCheck, Plus, Trash2 } from 'lucide-react'
import { describeError, request } from '../api.js'
import { Dialog, Notice, StatePanel, digits, formatDate } from '../components.jsx'
import { formatBytes } from './ClusterImagesTab.jsx'

export default function ModelsDatasetsTab({ localModels, datasets, plugins, captionTasks, onRefresh }) {
  const [error, setError] = useState('')
  const [showAddModel, setShowAddModel] = useState(false)
  const [showExport, setShowExport] = useState(false)
  const [busy, setBusy] = useState(false)

  const [modelForm, setModelForm] = useState({
    display_name: 'MiniMax H3-Image BF16',
    model_profile_id: plugins.models?.[0]?.id || 'minimax_h3_image',
    bind_mode: 'bundle_dir',
    root_path: '',
    compute_file_hashes: true,
  })

  const [exportForm, setExportForm] = useState({
    display_name: '',
    source_task_ids: [],
    source_dirs_text: '',
    trigger_word: '',
    min_caption_chars: 8,
    max_caption_chars: 4000,
    blacklist_text: '',
    target_shard_mb: 768,
  })
  const [preview, setPreview] = useState(null)

  async function submitModel(event) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      await request('/training/models', {
        method: 'POST',
        body: {
          display_name: modelForm.display_name,
          model_profile_id: modelForm.model_profile_id,
          bind_mode: modelForm.bind_mode,
          source_paths: { root: modelForm.root_path },
          compute_file_hashes: modelForm.compute_file_hashes,
        },
      })
      setShowAddModel(false)
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '登记本地模型失败'))
    } finally {
      setBusy(false)
    }
  }

  async function removeModel(id) {
    if (!window.confirm('确认解绑并移除该本地模型硬链接目录？原始权重目录不会被删除。')) return
    setError('')
    try {
      await request(`/training/models/${encodeURIComponent(id)}`, { method: 'DELETE' })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '删除本地模型失败'))
    }
  }

  function toggleTaskId(id) {
    setPreview(null)
    setExportForm((cur) => ({
      ...cur,
      source_task_ids: cur.source_task_ids.includes(id)
        ? cur.source_task_ids.filter((item) => item !== id)
        : [...cur.source_task_ids, id],
    }))
  }

  function buildFilterRules() {
    return {
      trigger_word: exportForm.trigger_word,
      min_caption_chars: Number(exportForm.min_caption_chars) || 8,
      max_caption_chars: Number(exportForm.max_caption_chars) || 4000,
      blacklist_words: exportForm.blacklist_text
        .split(/[\n,，]/)
        .map((s) => s.trim())
        .filter(Boolean),
    }
  }

  function parsedSourceDirs() {
    return exportForm.source_dirs_text
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean)
  }

  async function runPreview() {
    setBusy(true)
    setError('')
    try {
      const res = await request('/training/datasets/preview', {
        method: 'POST',
        body: {
          source_task_ids: exportForm.source_task_ids,
          source_dirs: parsedSourceDirs(),
          filter_rules: buildFilterRules(),
        },
      })
      setPreview(res)
    } catch (failure) {
      setError(describeError(failure, '质检预览失败'))
    } finally {
      setBusy(false)
    }
  }

  async function runExport(event) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      await request('/training/datasets/export', {
        method: 'POST',
        body: {
          display_name: exportForm.display_name,
          preview_snapshot_id: preview?.preview_snapshot_id || null,
          source_task_ids: exportForm.source_task_ids,
          source_dirs: parsedSourceDirs(),
          filter_rules: buildFilterRules(),
          target_shard_mb: Number(exportForm.target_shard_mb) || 768,
        },
      })
      setShowExport(false)
      setPreview(null)
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '导出数据集失败'))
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
            <h2>本地基础模型管理（方案 1B 同分区硬链接）</h2>
            <p className="field-help">整包绑定（Qwen3-VL + DiT + VAE + pdd_fused_heads 合一），硬链接至 `/srv/model/&lt;model_id&gt;/files` 零额外空间占用。</p>
          </div>
          <button className="button primary" type="button" onClick={() => setShowAddModel(true)}>
            <Plus size={16} aria-hidden="true" />绑定本地模型
          </button>
        </div>

        <div className="table-scroll">
          {localModels.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>模型名称 / ID</th>
                  <th>模型插件</th>
                  <th>绑定模式</th>
                  <th>总大小</th>
                  <th>Revision SHA256</th>
                  <th>创建时间</th>
                  <th style={{ textAlign: 'right' }}>操作</th>
                </tr>
              </thead>
              <tbody>
                {localModels.map((m) => (
                  <tr key={m.id}>
                    <td>
                      <strong className="training-ink">{m.display_name}</strong>
                      <div className="field-help"><code>{m.id}</code></div>
                    </td>
                    <td><code>{m.model_profile_id}</code></td>
                    <td>{m.bind_mode === 'bundle_dir' ? '整包硬链接' : '组件拼装'}</td>
                    <td>{formatBytes(m.total_bytes)}</td>
                    <td><code title={m.revision_sha256}>{m.revision_sha256.slice(0, 14)}…</code></td>
                    <td>{formatDate(m.created_at)}</td>
                    <td>
                      <div className="row-actions">
                        <button className="icon-button" type="button" title="移除绑定" onClick={() => removeModel(m.id)}>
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
              icon={Box}
              title="尚未登记本地基础模型"
              description="选择 Spark-0 上的完整模型目录（如 /path/to/models/MiniMax-H3-Image），一键硬链接入库并生成 manifest.json。"
            />
          )}
        </div>
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h2>训练数据集快照（磁盘 `.json` 真源 · 无压缩 WebDataset `.tar` 分片）</h2>
            <p className="field-help">与模型解耦；保留原图格式不二次转码，先质检预览锁定样本清单再流式打包，一份数据集可衍生多份不同分辨率缓存。</p>
          </div>
          <button className="button primary" type="button" onClick={() => { setPreview(null); setShowExport(true) }}>
            <PackageCheck size={16} aria-hidden="true" />导出数据集
          </button>
        </div>

        <div className="table-scroll">
          {datasets.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>数据集名称 / ID</th>
                  <th>触发词</th>
                  <th>有效样本数</th>
                  <th>.tar 分片数</th>
                  <th>总体积</th>
                  <th>导出时间</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((ds) => (
                  <tr key={ds.id}>
                    <td>
                      <strong className="training-ink">{ds.display_name}</strong>
                      <div className="field-help"><code>{ds.id}</code></div>
                    </td>
                    <td><code>{ds.trigger_word || '（无）'}</code></td>
                    <td><strong>{digits.format(ds.sample_count)}</strong></td>
                    <td>{ds.shard_count} 片</td>
                    <td>{formatBytes(ds.total_bytes)}</td>
                    <td>{formatDate(ds.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <StatePanel
              icon={Database}
              title="尚未导出训练数据集"
              description="勾选已完成的自动标注任务或目录，执行质检预览后导出为无压缩 WebDataset .tar 分片。"
            />
          )}
        </div>
      </section>

      {showAddModel && (
        <Dialog title="绑定本地基础模型（硬链接）" onClose={() => setShowAddModel(false)} busy={busy}>
          <form onSubmit={submitModel}>
            <fieldset disabled={busy} className="dialog-body">
              <label className="field">
                模型展示名称
                <input
                  value={modelForm.display_name}
                  onChange={(e) => setModelForm({ ...modelForm, display_name: e.target.value })}
                  required
                />
              </label>
              <label className="field">
                模型插件家族
                <select
                  value={modelForm.model_profile_id}
                  onChange={(e) => setModelForm({ ...modelForm, model_profile_id: e.target.value })}
                >
                  {(plugins.models || []).map((m) => (
                    <option key={m.id} value={m.id}>{m.display_name}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                Spark-0 原始模型整包根目录
                <input
                  value={modelForm.root_path}
                  onChange={(e) => setModelForm({ ...modelForm, root_path: e.target.value })}
                  placeholder="/path/to/models/MiniMax-H3-Image"
                  required
                  spellCheck={false}
                />
                <span className="field-help">同分区自动创建文件级硬链接（0 额外空间），忽略 .cache / .git / examples。</span>
              </label>
              <label className="training-check-row">
                <input
                  type="checkbox"
                  checked={modelForm.compute_file_hashes}
                  onChange={(e) => setModelForm({ ...modelForm, compute_file_hashes: e.target.checked })}
                />
                <span>计算全量文件 SHA256（大权重首次登记约需 20~40 秒，保障双机校验一致性）</span>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={() => setShowAddModel(false)} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy}>
                {busy ? '正在绑定校验…' : '确认绑定'}
              </button>
            </div>
          </form>
        </Dialog>
      )}

      {showExport && (
        <Dialog title="质检预览与导出 WebDataset .tar" className="training-wide-dialog" onClose={() => setShowExport(false)} busy={busy}>
          <form onSubmit={runExport}>
            <fieldset disabled={busy} className="dialog-body">
              <label className="field">
                数据集快照名称
                <input
                  value={exportForm.display_name}
                  onChange={(e) => setExportForm({ ...exportForm, display_name: e.target.value })}
                  placeholder="例如：二次元柔光画风_10k_v1"
                  required
                />
              </label>

              <div className="field">
                <span>选择已完成的自动标注任务（以磁盘最新图片与同名 .json 为准）</span>
                {captionTasks.length ? (
                  <div className="training-checklist">
                    {captionTasks.map((t) => (
                      <label className="training-check-row" key={t.id}>
                        <input
                          type="checkbox"
                          checked={exportForm.source_task_ids.includes(t.id)}
                          onChange={() => toggleTaskId(t.id)}
                        />
                        <span>
                          <strong>{t.id.slice(0, 8)}</strong> · <code>{t.input_dir}</code>
                        </span>
                      </label>
                    ))}
                  </div>
                ) : (
                  <p className="field-help">暂无已完成的 image_caption 任务，可在下方直接填写含同名 .json 的磁盘目录。</p>
                )}
              </div>

              <label className="field">
                <span><FolderOpen size={14} aria-hidden="true" /> 附加磁盘目录（每行一个绝对路径，可选）</span>
                <textarea
                  rows={2}
                  value={exportForm.source_dirs_text}
                  onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, source_dirs_text: e.target.value }) }}
                  placeholder="/path/to/datasets/anime_frames_01"
                  spellCheck={false}
                />
              </label>

              <div className="training-two-col">
                <label className="field">
                  风格触发词（自动拼在句首，可选）
                  <input
                    value={exportForm.trigger_word}
                    onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, trigger_word: e.target.value }) }}
                    placeholder="例如：xyz_style，"
                  />
                </label>
                <label className="field">
                  单分片目标体积（MB）
                  <input
                    type="number"
                    min={1}
                    max={4096}
                    value={exportForm.target_shard_mb}
                    onChange={(e) => setExportForm({ ...exportForm, target_shard_mb: e.target.value })}
                  />
                </label>
              </div>

              <label className="field">
                黑名单过滤词（逗号或换行分隔，命中整条剔除）
                <input
                  value={exportForm.blacklist_text}
                  onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, blacklist_text: e.target.value }) }}
                  placeholder="watermark, subtitle, 字幕"
                />
              </label>

              <div className="training-inline-actions">
                <button className="button secondary" type="button" onClick={runPreview} disabled={busy}>
                  <Eye size={16} aria-hidden="true" />质检预览（锁定样本清单）
                </button>
                {preview && (
                  <span className="training-pill">
                    有效样本：{digits.format(preview.valid_count)} 张 · 约 {formatBytes(preview.estimated_total_bytes)}
                  </span>
                )}
              </div>

              {preview && (
                <div className="training-preview-box">
                  <div className="training-preview-stats">
                    <span>缺 JSON：{preview.rejected_counts.missing_sidecar}</span>
                    <span>过短/空标注：{preview.rejected_counts.empty_or_short_caption}</span>
                    <span>拒答/黑名单：{preview.rejected_counts.refusal_or_blacklist}</span>
                    <span>损坏/尺寸过小：{preview.rejected_counts.unreadable_or_small_image}</span>
                    <span>重复路径：{preview.rejected_counts.duplicate_path}</span>
                  </div>
                  {preview.sample_preview?.slice(0, 3).map((item) => (
                    <div className="training-preview-item" key={item.image_path}>
                      <code>{item.width}×{item.height} {item.ext}</code>
                      <span>{item.caption}</span>
                    </div>
                  ))}
                </div>
              )}
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={() => setShowExport(false)} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy || !exportForm.display_name.trim()}>
                {busy ? '打包导出中…' : '确认打包导出 .tar'}
              </button>
            </div>
          </form>
        </Dialog>
      )}
    </div>
  )
}
