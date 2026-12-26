import { t } from '../i18n'
import { useState, type SubmitEvent } from 'react'
import { Box, Database, Download, FolderOpen, PackageCheck, Plus, Trash2 } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice, StatePanel, digits, formatBytes, formatDate } from '../components'
import DatasetExportDialog from '../DatasetExportDialog'
import DirectoryPicker from '../DirectoryPicker'
import { collectionUrl } from '../datasetSources'
import { cacheOnly, profileName } from './cacheModels'
import { QwenLicense } from './GenerationFields'
import PreferenceExportDialog from './PreferenceExportDialog'
import type { PreferenceExport } from './preferenceDatasets'
import type { ExportedDataset, TrainingTabProps } from './types'

const ABSOLUTE_PATH_RE = /^(\/|\\\\|[A-Za-z]:[\\/])/

type ModelProps = TrainingTabProps<'localModels' | 'plugins'>
type DatasetProps = TrainingTabProps<'datasets' | 'collections'> & {
  preference: boolean
  onPreferenceExported: (result: PreferenceExport) => void
  onDeleted: (dataset: ExportedDataset) => void
}

export default function LocalModelsTab({ localModels, plugins, onRefresh }: ModelProps) {
  const [error, setError] = useState('')
  const [modelError, setModelError] = useState('')
  const [showAddModel, setShowAddModel] = useState(false)
  const [showModelDirPicker, setShowModelDirPicker] = useState(false)
  const [busy, setBusy] = useState(false)

  const [modelForm, setModelForm] = useState({
    display_name: plugins.models?.[0]?.display_name || '',
    model_profile_id: plugins.models?.[0]?.id || '',
    bind_mode: 'bundle_dir',
    root_path: '',
    compute_file_hashes: true,
  })
  const profile = plugins.models.find(m => m.id === modelForm.model_profile_id)
  const required = profile?.capabilities?.required_components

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
    if (busy || !profile || !displayName || !rootPath) return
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
      setModelError(describeError(failure, t('登记本地模型失败')))
    } finally {
      setBusy(false)
    }
  }

  async function removeModel(id: string) {
    if (!window.confirm(t('确认解绑模型并移除硬链接目录？原始权重将保留。'))) return
    setError('')
    try {
      await request(`/training/models/${encodeURIComponent(id)}`, { method: 'DELETE' })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('删除本地模型失败')))
    }
  }

  return (
    <div className="training-stack">
      {error && <Notice>{error}</Notice>}

      <section className="panel">
        <div className="panel-heading">
          <h2>{t('本地模型')}</h2>
          <button
            className="button primary"
            type="button"
            disabled={!plugins.models.length}
            onClick={() => {
              if (!profile && plugins.models.length) {
                const first = plugins.models[0]
                setModelForm(cur => ({ ...cur, model_profile_id: first.id, display_name: first.display_name, root_path: '' }))
              }
              setModelError('')
              setShowModelDirPicker(false)
              setShowAddModel(true)
            }}
          >
            <Plus size={16} aria-hidden="true" />{t('绑定模型')}
          </button>
        </div>

        <div className="table-scroll">
          {localModels.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>{t('名称 / ID')}</th>
                  <th>{t('模型插件')}</th>
                  <th>{t('绑定模式')}</th>
                  <th>{t('总大小')}</th>
                  <th>SHA256</th>
                  <th>{t('创建时间')}</th>
                  <th style={{ textAlign: 'right' }}>{t('操作')}</th>
                </tr>
              </thead>
              <tbody>
                {localModels.map((m) => (
                  <tr key={m.id}>
                    <td>
                      <strong className="training-ink">{m.display_name}</strong>
                      <div className="field-help"><code>{m.id}</code></div>
                    </td>
                    <td>
                      {plugins.models.find(p => p.id === m.model_profile_id)?.display_name ?? m.model_profile_id}
                      {m.model_profile_id === 'qwen_image_21' && <div><QwenLicense compact /></div>}
                    </td>
                    <td>{m.bind_mode === 'bundle_dir' ? t('整包硬链接') : t('组件拼装')}</td>
                    <td>{formatBytes(m.total_bytes)}</td>
                    <td><code title={m.revision_sha256}>{m.revision_sha256.slice(0, 14)}…</code></td>
                    <td>{formatDate(m.created_at)}</td>
                    <td>
                      <div className="row-actions">
                        <button className="icon-button" type="button" title={t('移除绑定')} onClick={() => removeModel(m.id)}>
                          <Trash2 size={16} aria-hidden="true" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <StatePanel icon={Box} title={t('暂无本地模型')} />
          )}
        </div>
      </section>

      {showAddModel && (
        <Dialog title={t('绑定本地模型')} onClose={closeAddModel} busy={busy}>
          <form onSubmit={submitModel}>
            <fieldset disabled={busy} className="dialog-body">
              {modelError && <Notice>{modelError}</Notice>}
              <label className="field">
                {t('模型名称')}
                <input
                  value={modelForm.display_name}
                  onChange={(e) => setModelForm({ ...modelForm, display_name: e.target.value })}
                  maxLength={120}
                  required
                />
              </label>
              <label className="field">
                {t('模型插件')}
                <select
                  required
                  value={profile?.id ?? ''}
                  onChange={(e) => {
                    const next = plugins.models.find(m => m.id === e.target.value)
                    if (next) setModelForm({ ...modelForm, model_profile_id: next.id,
                      display_name: profileName(modelForm.display_name, profile, next) })
                  }}
                >
                  {!profile && <option value="" disabled>{t('请选择模型插件')}</option>}
                  {plugins.models.map((m) => (
                    <option key={m.id} value={m.id}>{m.display_name}</option>
                  ))}
                </select>
              </label>
              {plugins.source === 'fallback' && <Notice>{t('训练端未连接，暂时只显示内置模型。连接后请刷新。')}</Notice>}
              {cacheOnly(profile) && <span className="field-help">{t('当前可构建训练特征缓存和验证词缓存，训练和生图尚未开放。')}</span>}
              {profile?.id === 'qwen_image_21' && <QwenLicense />}
              <div className="field">
                <label htmlFor="model-root-directory">{t('主节点模型根目录')}</label>
                <div className="path-field">
                  <input
                    id="model-root-directory"
                    value={modelForm.root_path}
                    onChange={(e) => setModelForm({ ...modelForm, root_path: e.target.value })}
                    placeholder={profile?.id === 'qwen_image_21' ? '/path/to/models/Qwen-Image-2.1' : `/path/to/models/${modelForm.model_profile_id}`}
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
                    <FolderOpen size={17} aria-hidden="true" />{t('浏览')}<span className="sr-only">{t('模型目录')}</span>
                  </button>
                </div>
                <span className="field-help" id="model-root-directory-help">
                  {profile?.id === 'qwen_image_21' && <>{t('请选择 Qwen-Image-2.1 标准版整包目录。')}<br /></>}
                  {!!required?.length && <>{t('所需组件包括 {0}。', required.join(', '))}<br /></>}
                  {t('硬链接要求原始模型与目标目录位于同一分区。')}
                </span>
              </div>
              <label className="training-check-row">
                <input
                  type="checkbox"
                  checked={modelForm.compute_file_hashes}
                  onChange={(e) => setModelForm({ ...modelForm, compute_file_hashes: e.target.checked })}
                />
                <span>{t('计算全部文件的 SHA256')}</span>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={closeAddModel} disabled={busy}>{t('取消')}</button>
              <button
                className="button primary"
                type="submit"
                disabled={busy || !profile || !modelForm.display_name.trim() || !modelForm.root_path.trim()}
              >
                {busy ? t('绑定中…') : t('确认绑定')}
              </button>
            </div>
          </form>
        </Dialog>
      )}
      {showAddModel && showModelDirPicker && (
        <DirectoryPicker
          kind="input"
          title={t('选择模型目录')}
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

function PreferenceFiles({ dataset }: { dataset: ExportedDataset }) {
  const versions = dataset.preference_versions ?? []
  const [selected, setSelected] = useState('')
  const version = versions.find(v => v.id === selected) ?? versions[0]
  if (!version) return <>—</>
  return (
    <div className="dpo-files">
      {versions.length > 1 ? (
        <select aria-label={t('选择配对版本')} title={version.id} value={version.id} onChange={e => setSelected(e.target.value)}>
          {versions.map(v => <option value={v.id} key={v.id}>{v.display_name} · {formatDate(v.created_at)} · {v.id}</option>)}
        </select>
      ) : <code>{version.id}</code>}
      {version.group_ids && version.group_ids.length > 1 ? (
        <details className="field-help">
          <summary>{t('已合并 {0} 个素材组', version.group_ids.length)}</summary>
          {version.group_ids.map(id => <div key={id}>{id}</div>)}
        </details>
      ) : <span className="field-help">{t('素材组 {0}', version.group_id)}</span>}
      <a className="text-link" title={version.pairs_sha256} download={`${version.id}-pairs.jsonl`}
        href={`/api/training/preference/versions/${encodeURIComponent(version.id)}/pairs.jsonl`}>
        <Download size={14} aria-hidden="true" />{t('下载配对清单')}
      </a>
    </div>
  )
}

export function DatasetsPanel({ datasets, collections, preference, onRefresh, onDeleted, onPreferenceExported }: DatasetProps) {
  const names = new Map(collections.map(item => [item.id, item.name]))
  const [showExport, setShowExport] = useState(false)
  const [deleting, setDeleting] = useState<ExportedDataset | null>(null)

  return (
    <>
      <section className="panel training-datasets">
        <div className="panel-heading">
          <h2>{preference ? t('RL 数据集') : t('训练数据集')}</h2>
          <button className="button primary" type="button" onClick={() => setShowExport(true)}>
            <PackageCheck size={16} aria-hidden="true" />{preference ? t('导出 DPO 数据集') : t('导出数据集')}
          </button>
        </div>

        {preference && datasets.length > 0 && (
          <p className="field-help cache-reuse-note">
            {t('仅反转优劣时，新的配对清单可复用原图文分片和缓存。RL 缓存仅供偏好训练使用。')}
          </p>
        )}
        <div className="table-scroll">
          {datasets.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>{t('名称 / ID')}</th>
                  <th>{preference ? t('配对版本') : t('触发词')}</th>
                  <th>{t('有效样本')}</th>
                  <th>{t('分片数')}</th>
                  <th>{t('总体积')}</th>
                  <th>{t('导出时间')}</th>
                  <th style={{ textAlign: 'right' }}>{t('操作')}</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((ds) => (
                  <tr key={ds.id}>
                    <td>
                      <strong className="training-ink" title={ds.mount_dir}>{ds.display_name}</strong>
                      <div className="field-help"><code>{ds.id}</code></div>
                      {!!ds.collection_ids?.length && (
                        <div className="dataset-collections" aria-label={t('来源集合')}>
                          {ds.collection_ids.map(id => (
                            <a key={id} href={collectionUrl(id)} title={id}>{names.get(id) || id}</a>
                          ))}
                        </div>
                      )}
                    </td>
                    <td data-label={preference ? t('配对版本') : t('触发词')}>
                      {preference ? <PreferenceFiles key={ds.preference_versions?.[0]?.id} dataset={ds} /> : <code>{ds.trigger_word || '—'}</code>}
                    </td>
                    <td data-label={t('有效样本')}><strong>
                      {preference ? (ds.sample_count === 2 ? t('1 对 · 2 张图') : t('{0} 对 · {1} 张图', ds.sample_count / 2, ds.sample_count))
                        : digits.format(ds.sample_count)}
                    </strong></td>
                    <td data-label={t('分片数')}>{ds.shard_count === 1 ? t('1 片') : t('{0} 片', ds.shard_count)}</td>
                    <td data-label={t('总体积')}>{formatBytes(ds.total_bytes)}</td>
                    <td data-label={t('导出时间')}>{formatDate(ds.created_at)}</td>
                    <td>
                      <div className="row-actions">
                        <button
                          className="icon-button danger-icon"
                          type="button"
                          title={t('删除训练数据集')}
                          aria-label={t('删除训练数据集 {0}', ds.display_name)}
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
            <StatePanel icon={Database} title={preference ? t('暂无 RL 数据集') : t('暂无训练数据集')}
              description={preference ? t('按同词图片的最高分与最低分导出 DPO 配对，再为数据集构建特征缓存。') : undefined} />
          )}
        </div>
      </section>

      {showExport && preference && (
        <PreferenceExportDialog onClose={() => setShowExport(false)} onExported={(result) => {
          setShowExport(false)
          onPreferenceExported(result)
          onRefresh()
        }} />
      )}
      {showExport && !preference && (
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
  if (result.deleted !== true) throw new Error(t('删除训练数据集失败'))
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
      setError(describeError(failure, t('删除训练数据集失败，请重试。')))
      setBusy(false)
      return
    }
    onDeleted()
  }

  return (
    <Dialog title={t('删除训练数据集')} titleIcon={Trash2} onClose={onClose} busy={busy}>
      <div className="dialog-body delete-task-body">
        <div>
          <strong>{dataset.display_name}</strong>
          <div className="field-help">ID <code>{dataset.id}</code></div>
        </div>
        <p>{dataset.purpose === 'preference'
          ? t('将永久删除全部图文分片和 {0} 个配对版本，保留原素材组与标注。此操作无法撤销。', dataset.preference_versions?.length ?? 0)
          : t('将永久删除已导出的数据集及其全部分片，保留原图与标注。此操作无法撤销。')}</p>
        <p className="muted">{t('如有关联的缓存或训练任务，请先处理这些关联，再删除数据集。')}</p>
        {error && <Notice>{error}</Notice>}
      </div>
      <div className="dialog-actions">
        <button className="button secondary" type="button" disabled={busy} onClick={onClose}>{t('取消')}</button>
        <button className="button danger-button" type="button" disabled={busy} onClick={confirm}>
          {busy ? t('正在删除…') : t('确认删除')}
        </button>
      </div>
    </Dialog>
  )
}
