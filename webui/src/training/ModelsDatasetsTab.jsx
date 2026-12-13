import { useState } from 'react'
import { Box, Database, FolderOpen, PackageCheck, Plus, Trash2 } from 'lucide-react'
import { describeError, request } from '../api.js'
import { Dialog, Notice, StatePanel, digits, formatDate } from '../components.jsx'
import DatasetExportDialog from '../DatasetExportDialog.jsx'
import DirectoryPicker from '../DirectoryPicker.jsx'
import { formatBytes } from './ClusterImagesTab.jsx'

const ABSOLUTE_PATH_RE = /^(\/|\\\\|[A-Za-z]:[\\/])/

export default function ModelsDatasetsTab({ localModels, datasets, plugins, captionTasks, onRefresh }) {
  const [error, setError] = useState('')
  const [modelError, setModelError] = useState('')
  const [showAddModel, setShowAddModel] = useState(false)
  const [showModelDirPicker, setShowModelDirPicker] = useState(false)
  const [showExport, setShowExport] = useState(false)
  const [busy, setBusy] = useState(false)

  const [modelForm, setModelForm] = useState({
    display_name: 'MiniMax H3-Image BF16',
    model_profile_id: plugins.models?.[0]?.id || 'minimax_h3_image',
    bind_mode: 'bundle_dir',
    root_path: '',
    compute_file_hashes: true,
  })

  function closeAddModel() {
    if (busy) return
    setShowModelDirPicker(false)
    setShowAddModel(false)
    setModelError('')
  }

  async function submitModel(event) {
    event.preventDefault()
    const displayName = modelForm.display_name.trim()
    const rootPath = modelForm.root_path.trim()
    if (busy || !displayName || !rootPath) return
    setBusy(true)
    setModelError('')
    try {
      await request('/training/models', {
        method: 'POST',
        body: {
          display_name: displayName,
          model_profile_id: modelForm.model_profile_id,
          bind_mode: modelForm.bind_mode,
          source_paths: { root: rootPath },
          compute_file_hashes: modelForm.compute_file_hashes,
        },
      })
      setShowModelDirPicker(false)
      setShowAddModel(false)
      setModelForm((cur) => ({ ...cur, root_path: '' }))
      onRefresh()
    } catch (failure) {
      setModelError(describeError(failure, '登记本地模型失败'))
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

  return (
    <div className="training-stack">
      {error && <Notice>{error}</Notice>}

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h2>本地基础模型管理（方案 1B 同分区硬链接）</h2>
            <p className="field-help">整包绑定（Qwen3-VL + DiT + VAE + pdd_fused_heads 合一），硬链接至 `/srv/model/&lt;model_id&gt;/files` 零额外空间占用。</p>
          </div>
          <button
            className="button primary"
            type="button"
            onClick={() => {
              setModelError('')
              setShowModelDirPicker(false)
              setShowAddModel(true)
            }}
          >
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
          <button className="button primary" type="button" onClick={() => setShowExport(true)}>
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
        <Dialog title="绑定本地基础模型（硬链接）" onClose={closeAddModel} busy={busy}>
          <form onSubmit={submitModel}>
            <fieldset disabled={busy} className="dialog-body">
              {modelError && <Notice>{modelError}</Notice>}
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
              <div className="field">
                <label htmlFor="model-root-directory">Spark-0 原始模型整包根目录</label>
                <div className="path-field">
                  <input
                    id="model-root-directory"
                    value={modelForm.root_path}
                    onChange={(e) => setModelForm({ ...modelForm, root_path: e.target.value })}
                    placeholder="选择或输入服务器上的模型目录（如 /path/to/models/MiniMax-H3-Image）"
                    required
                    spellCheck={false}
                    aria-describedby="model-root-directory-help"
                  />
                  <button
                    type="button"
                    className="button secondary"
                    disabled={busy}
                    onClick={() => setShowModelDirPicker(true)}
                  >
                    <FolderOpen size={17} aria-hidden="true" />浏览<span className="sr-only">模型目录</span>
                  </button>
                </div>
                <span className="field-help" id="model-root-directory-help">
                  可浏览磁盘或输入服务器绝对路径；同分区自动创建文件级硬链接（0 额外空间），忽略 .cache / .git / examples。
                </span>
              </div>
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
              <button className="button secondary" type="button" onClick={closeAddModel} disabled={busy}>取消</button>
              <button
                className="button primary"
                type="submit"
                disabled={busy || !modelForm.display_name.trim() || !modelForm.root_path.trim()}
              >
                {busy ? '正在绑定校验…' : '确认绑定'}
              </button>
            </div>
          </form>
        </Dialog>
      )}
      {showAddModel && showModelDirPicker && (
        <DirectoryPicker
          kind="input"
          title="选择模型目录"
          initialPath={ABSOLUTE_PATH_RE.test(modelForm.root_path.trim()) ? modelForm.root_path.trim() : ''}
          onChoose={(path) => {
            setModelForm((cur) => ({ ...cur, root_path: path }))
            setShowModelDirPicker(false)
          }}
          onClose={() => setShowModelDirPicker(false)}
        />
      )}

      {showExport && (
        <DatasetExportDialog
          captionTasks={captionTasks}
          onClose={() => setShowExport(false)}
          onExported={() => {
            setShowExport(false)
            onRefresh()
          }}
        />
      )}
    </div>
  )
}
