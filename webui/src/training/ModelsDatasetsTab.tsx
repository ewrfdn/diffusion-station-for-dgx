import { useState, type SubmitEvent } from 'react'
import { Box, Database, FolderOpen, PackageCheck, Plus, Trash2 } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice, StatePanel, digits, formatBytes, formatDate } from '../components'
import DatasetExportDialog from '../DatasetExportDialog'
import DirectoryPicker from '../DirectoryPicker'
import { collectionUrl } from '../datasetSources'
import type { ExportedDataset, TrainingTabProps } from './types'

const ABSOLUTE_PATH_RE = /^(\/|\\\\|[A-Za-z]:[\\/])/

type ModelProps = TrainingTabProps<'localModels' | 'plugins'>
type DatasetProps = TrainingTabProps<'datasets' | 'collections'> & {
  onDeleted: (dataset: ExportedDataset) => void
}

export default function LocalModelsTab({ localModels, plugins, onRefresh }: ModelProps) {
  const [error, setError] = useState('')
  const [modelError, setModelError] = useState('')
  const [showAddModel, setShowAddModel] = useState(false)
  const [showModelDirPicker, setShowModelDirPicker] = useState(false)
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

  async function submitModel(event: SubmitEvent<HTMLFormElement>) {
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

  async function removeModel(id: string) {
    if (!window.confirm('确认解绑模型并移除硬链接目录？原始权重将保留。')) return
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
          <h2>本地模型</h2>
          <button
            className="button primary"
            type="button"
            onClick={() => {
              setModelError('')
              setShowModelDirPicker(false)
              setShowAddModel(true)
            }}
          >
            <Plus size={16} aria-hidden="true" />绑定模型
          </button>
        </div>

        <div className="table-scroll">
          {localModels.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>名称 / ID</th>
                  <th>模型插件</th>
                  <th>绑定模式</th>
                  <th>总大小</th>
                  <th>SHA256</th>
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
            <StatePanel icon={Box} title="暂无本地模型" />
          )}
        </div>
      </section>

      {showAddModel && (
        <Dialog title="绑定本地模型" onClose={closeAddModel} busy={busy}>
          <form onSubmit={submitModel}>
            <fieldset disabled={busy} className="dialog-body">
              {modelError && <Notice>{modelError}</Notice>}
              <label className="field">
                模型名称
                <input
                  value={modelForm.display_name}
                  onChange={(e) => setModelForm({ ...modelForm, display_name: e.target.value })}
                  maxLength={120}
                  required
                />
              </label>
              <label className="field">
                模型插件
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
                <label htmlFor="model-root-directory">主节点模型根目录</label>
                <div className="path-field">
                  <input
                    id="model-root-directory"
                    value={modelForm.root_path}
                    onChange={(e) => setModelForm({ ...modelForm, root_path: e.target.value })}
                    placeholder="/path/to/models/MiniMax-H3-Image"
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
                  硬链接要求原始模型与目标目录位于同一分区。
                </span>
              </div>
              <label className="training-check-row">
                <input
                  type="checkbox"
                  checked={modelForm.compute_file_hashes}
                  onChange={(e) => setModelForm({ ...modelForm, compute_file_hashes: e.target.checked })}
                />
                <span>计算全部文件的 SHA256</span>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={closeAddModel} disabled={busy}>取消</button>
              <button
                className="button primary"
                type="submit"
                disabled={busy || !modelForm.display_name.trim() || !modelForm.root_path.trim()}
              >
                {busy ? '绑定中…' : '确认绑定'}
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
    </div>
  )
}

export function DatasetsPanel({ datasets, collections, onRefresh, onDeleted }: DatasetProps) {
  const names = new Map(collections.map(item => [item.id, item.name]))
  const [showExport, setShowExport] = useState(false)
  const [deleting, setDeleting] = useState<ExportedDataset | null>(null)

  return (
    <>
      <section className="panel training-datasets">
        <div className="panel-heading">
          <h2>训练数据集</h2>
          <button className="button primary" type="button" onClick={() => setShowExport(true)}>
            <PackageCheck size={16} aria-hidden="true" />导出数据集
          </button>
        </div>

        <div className="table-scroll">
          {datasets.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>名称 / ID</th>
                  <th>触发词</th>
                  <th>有效样本</th>
                  <th>分片数</th>
                  <th>总体积</th>
                  <th>导出时间</th>
                  <th style={{ textAlign: 'right' }}>操作</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((ds) => (
                  <tr key={ds.id}>
                    <td>
                      <strong className="training-ink">{ds.display_name}</strong>
                      <div className="field-help"><code>{ds.id}</code></div>
                      {!!ds.collection_ids?.length && (
                        <div className="dataset-collections" aria-label="来源集合">
                          {ds.collection_ids.map(id => (
                            <a key={id} href={collectionUrl(id)} title={id}>{names.get(id) || id}</a>
                          ))}
                        </div>
                      )}
                    </td>
                    <td data-label="触发词"><code>{ds.trigger_word || '—'}</code></td>
                    <td data-label="有效样本"><strong>{digits.format(ds.sample_count)}</strong></td>
                    <td data-label="分片数">{ds.shard_count} 片</td>
                    <td data-label="总体积">{formatBytes(ds.total_bytes)}</td>
                    <td data-label="导出时间">{formatDate(ds.created_at)}</td>
                    <td>
                      <div className="row-actions">
                        <button
                          className="icon-button danger-icon"
                          type="button"
                          title="删除训练数据集"
                          aria-label={`删除训练数据集 ${ds.display_name}`}
                          onClick={() => setDeleting(ds)}
                        >
                          <Trash2 size={16} aria-hidden="true" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <StatePanel icon={Database} title="暂无训练数据集" />
          )}
        </div>
      </section>

      {showExport && (
        <DatasetExportDialog
          collections={collections}
          onClose={() => setShowExport(false)}
          onExported={() => {
            setShowExport(false)
            onRefresh()
          }}
        />
      )}
      {deleting && (
        <DeleteDatasetDialog
          dataset={deleting}
          onClose={() => setDeleting(null)}
          onDeleted={() => {
            setDeleting(null)
            onDeleted(deleting)
            onRefresh()
          }}
        />
      )}
    </>
  )
}

export async function removeTrainingDataset(id: string) {
  const result = await request<{ deleted: boolean }>(`/training/datasets/${encodeURIComponent(id)}`, { method: 'DELETE' })
  if (result.deleted !== true) throw new Error('删除训练数据集失败')
}

interface DeleteDatasetProps {
  dataset: ExportedDataset
  onClose: () => void
  onDeleted: () => void
}

export function DeleteDatasetDialog({ dataset, onClose, onDeleted }: DeleteDatasetProps) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function confirm() {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      await removeTrainingDataset(dataset.id)
    } catch (failure) {
      setError(describeError(failure, '删除训练数据集失败，请重试。'))
      setBusy(false)
      return
    }
    onDeleted()
  }

  return (
    <Dialog title="删除训练数据集" titleIcon={Trash2} onClose={onClose} busy={busy}>
      <div className="dialog-body delete-task-body">
        <div>
          <strong>{dataset.display_name}</strong>
          <div className="field-help">ID <code>{dataset.id}</code></div>
        </div>
        <p>将永久删除已导出的数据集及其全部分片，保留原图与标注。此操作无法撤销。</p>
        <p className="muted">如有关联的缓存或训练任务，请先处理这些关联，再删除数据集。</p>
        {error && <Notice>{error}</Notice>}
      </div>
      <div className="dialog-actions">
        <button className="button secondary" type="button" disabled={busy} onClick={onClose}>取消</button>
        <button className="button danger-button" type="button" disabled={busy} onClick={confirm}>
          {busy ? '正在删除…' : '确认删除'}
        </button>
      </div>
    </Dialog>
  )
}
