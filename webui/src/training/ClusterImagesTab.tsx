import { t } from '../i18n'
import { useState, type SubmitEvent } from 'react'
import { Check, Cpu, HardDrive, ListChecks, LoaderCircle, Network, Plus, Server, Star, Trash2, X } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice, StatePanel, formatDate, useConfirm } from '../components'
import { GarbageCollectionDialog, ImageVerificationDialog, type Verification } from './RegistryDialogs'
import type { TrainerImage, TrainingTabProps } from './types'

type ClusterProps = TrainingTabProps<'cluster' | 'images' | 'plugins'>

interface ImageDeletion {
  registry_status: string
  registry_job_id?: string | null
  gc_ran: boolean
  gc_status?: string
  gc_error?: string | null
  deleted_nodes: string[]
  failed_nodes: Record<string, string>
}

const registryHints: Record<string, string> = {
  get deleted() { return t('已从仓库删除') },
  get already_absent() { return t('仓库无此版本') },
  get skipped_shared_digest() { return t('其他版本共用此 Digest，已保留仓库清单') },
  get skipped_external() { return t('外部镜像，仅清理本地记录') },
}

export function imageDeletionConfirmation(imageRef: string, cluster: ClusterProps['cluster']) {
  const registry = cluster?.registry_host
  const warning = cluster?.registry_mode !== 'nuc'
    ? t('将尝试删除私有仓库中的对应版本。\n')
    : registry && imageRef.startsWith(registry + '/')
      ? t('移除仓库标签时会短暂停止整个仓库的推拉。空间回收需另行确认。\n')
      : ''
  return {
    title: t('删除训练镜像'),
    subject: imageRef,
    message: warning + t('将清理节点上的本地镜像标签，保留训练缓存。\n') + t('历史训练任务和参数快照将保留。'),
    confirmLabel: t('确认删除'),
    danger: true,
  }
}

export function imageDeletionMessage(imageRef: string, result: ImageDeletion) {
  const registryHint = registryHints[result.registry_status] || result.registry_status
  const gcHint = result.gc_ran ? t('，已完成 GC') :
    result.gc_status === 'confirmation_required' ? t('，请另行预演并确认空间回收') : ''
  const nodes = (result.deleted_nodes || []).join(', ') || '—'
  const job = result.registry_job_id ? t(' NUC 维护任务 {0}', result.registry_job_id) : ''
  return t('已删除镜像 {0}（{1}{2}）。已清理节点 {3}。', imageRef, registryHint, gcHint, nodes) + job
}

export default function ClusterImagesTab({ cluster, images, plugins, onRefresh }: ClusterProps) {
  const { confirmAction, confirmDialog } = useConfirm()
  const [showAdd, setShowAdd] = useState(false)
  const [busy, setBusy] = useState(false)
  const [deletingId, setDeletingId] = useState('')
  const [checking, setChecking] = useState(false)
  const [verification, setVerification] = useState<Verification | null>(null)
  const [showGc, setShowGc] = useState(false)
  const [error, setError] = useState('')
  const [infoMessage, setInfoMessage] = useState('')
  const registry = cluster?.registry_host
  const nuc = cluster?.registry_mode === 'nuc'
  const working = busy || checking || !!deletingId
  const [form, setForm] = useState({
    backend_id: plugins.backends?.[0]?.id || 'diffsynth_studio',
    image_ref: registry ? `${registry}/h3-diffsynth:2026.12.1-arm64` : '',
    image_digest: '',
    upstream_commit: '',
    cache_schema_version: 'v1',
    is_default: true,
    notes: '',
  })

  async function submitImage(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      await request('/training/images', { method: 'POST', body: form })
      setShowAdd(false)
      setForm((prev) => ({ ...prev, image_digest: '', notes: '' }))
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('登记镜像失败')))
    } finally {
      setBusy(false)
    }
  }

  async function setDefault(id: string) {
    setBusy(true)
    setError('')
    try {
      await request(`/training/images/${encodeURIComponent(id)}/default`, { method: 'POST' })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('切换默认镜像失败')))
    } finally {
      setBusy(false)
    }
  }

  async function toggleStatus(img: TrainerImage) {
    setBusy(true)
    setError('')
    const nextStatus = img.status === 'active' ? 'deprecated' : 'active'
    try {
      await request(`/training/images/${encodeURIComponent(img.id)}`, {
        method: 'PATCH',
        body: { status: nextStatus },
      })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('更新镜像状态失败')))
    } finally {
      setBusy(false)
    }
  }

  async function verifyImages() {
    setChecking(true)
    setError('')
    try {
      setVerification(await request<Verification>('/training/images/verify'))
    } catch (failure) {
      setError(describeError(failure, t('核对镜像版本失败，请稍后重试。')))
    } finally {
      setChecking(false)
    }
  }

  async function deleteImage(img: TrainerImage) {
    if (!await confirmAction(imageDeletionConfirmation(img.image_ref, cluster))) return
    setDeletingId(img.id)
    setError('')
    setInfoMessage('')
    try {
      const res = await request<ImageDeletion>(`/training/images/${encodeURIComponent(img.id)}`, { method: 'DELETE' })
      setInfoMessage(imageDeletionMessage(img.image_ref, res))
      const failedEntries = Object.entries(res.failed_nodes || {})
      if (res.gc_error) {
        setError(res.gc_error)
      } else if (failedEntries.length) {
        const failedDetail = failedEntries.map(([nid, reason]) => `${nid}: ${reason}`).join(t('；'))
        setError(t('部分节点清理失败（{0}）', failedDetail))
      }
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('删除镜像 {0} 失败', img.image_ref)))
    } finally {
      setDeletingId('')
    }
  }

  return (
    <div className="training-stack">
      {confirmDialog}
      {error && !showAdd && <Notice>{error}</Notice>}
      {infoMessage && (
        <div className="training-info-banner" role="status">
          <span>{infoMessage}</span>
          <button className="icon-button" type="button" aria-label={t('关闭提示')} onClick={() => setInfoMessage('')}>
            <X size={15} aria-hidden="true" />
          </button>
        </div>
      )}

      <section className="panel">
        <div className="panel-heading">
          <div className="training-inline-actions">
            <h2>{t('集群节点')}</h2>
            <span className={`status status-${cluster?.agent_online ? 'succeeded' : 'failed'}`}>
              <i />{cluster?.agent_online ? t('Agent 在线') : t('Agent 离线')}
            </span>
          </div>
        </div>

        <div className="training-section-body">
          {cluster?.nodes?.length ? (
            <div className="training-node-grid">
              {cluster.nodes.map((node) => {
                const hw = node.hardware
                const usedMem = Math.max(0, (hw?.mem_total_gb || 0) - (hw?.mem_available_gb || 0))
                return (
                  <article className="training-node-card" key={node.node_id}>
                    <div className="training-node-head">
                      <div className="training-node-title">
                        <Server size={18} aria-hidden="true" />
                        <strong>{node.node_id}</strong>
                        <span className="training-pill">{node.role === 'master' ? t('主节点') : t('工作节点')}</span>
                      </div>
                      <span className={`status status-${node.online ? 'succeeded' : 'failed'}`}>
                        <i />{node.online ? t('在线') : t('离线')}
                      </span>
                    </div>
                    {hw && <div className="training-kv-grid">
                      <div>
                        <span className="muted"><Cpu size={13} aria-hidden="true" />{t(' 统一内存')}</span>
                        <strong>{usedMem.toFixed(1)} / {(hw.mem_total_gb || 0).toFixed(0)} GB</strong>
                        <small className="muted">{t('可用 {0} GB', (hw.mem_available_gb || 0).toFixed(1))}</small>
                      </div>
                      <div>
                        <span className="muted"><HardDrive size={13} aria-hidden="true" />{t(' NVMe 剩余')}</span>
                        <strong>{(hw.disk_free_gb || 0).toFixed(1)} GB</strong>
                        <small className="muted">GPU {hw.gpu_util_pct ?? 0}% · {hw.gpu_temp_c ?? 0}°C</small>
                      </div>
                      <div>
                        <span className="muted"><Network size={13} aria-hidden="true" /> ConnectX-7</span>
                        <strong>{node.rdma_ip}</strong>
                        <small className="muted">
                          {hw.rdma_link_up ? (hw.rdma_speed_gbps ? `${hw.rdma_speed_gbps} GbE` : t('已连接')) : t('未检测到 RDMA')}
                        </small>
                      </div>
                    </div>}
                  </article>
                )
              })}
            </div>
          ) : (
            <StatePanel
              icon={Server}
              title={t('暂无节点数据')}
              description={t('请检查各节点的 train-agent 服务。')}
            />
          )}
        </div>
      </section>

      <section className="panel">
        <div className="panel-heading image-registry-heading">
          <div className="training-inline-actions">
            <h2>{t('训练镜像')}</h2>
            {registry && <code className="muted">{registry}</code>}
          </div>
          <div className="training-inline-actions">
            {nuc && (
              <>
                <button className="button secondary" type="button" disabled={working} onClick={verifyImages}>
                  {checking ? <LoaderCircle size={16} className="spin" aria-hidden="true" /> : <ListChecks size={16} aria-hidden="true" />}
                  {checking ? t('核对中…') : t('核对版本')}
                </button>
                <button className="button secondary" type="button" disabled={working}
                  onClick={() => { setError(''); setInfoMessage(''); setShowGc(true) }}>
                  <HardDrive size={16} aria-hidden="true" />{t('空间回收')}
                </button>
              </>
            )}
            <button className="button primary" type="button" disabled={working} onClick={() => { setError(''); setShowAdd(true) }}>
              <Plus size={16} aria-hidden="true" />{t('登记镜像')}
            </button>
          </div>
        </div>

        {nuc && <p className="field-help image-registry-note">{t('列表显示平台登记记录。点击「核对版本」可检查仓库和节点上的实际镜像，不会自动同步。')}</p>}
        <div className="table-scroll">
          {images.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>{t('镜像地址')}</th>
                  <th>{t('后端插件')}</th>
                  <th>SHA256</th>
                  <th>{t('上游 Commit')}</th>
                  <th>{t('状态')}</th>
                  <th>{t('登记时间')}</th>
                  <th style={{ textAlign: 'right' }}>{t('操作')}</th>
                </tr>
              </thead>
              <tbody>
                {images.map((img) => (
                  <tr key={img.id}>
                    <td>
                      <strong className="training-ink">{img.image_ref}</strong>
                      {img.notes && <div className="field-help">{img.notes}</div>}
                    </td>
                    <td><code>{img.backend_id}</code></td>
                    <td><code title={img.image_digest}>{img.image_digest.slice(0, 22)}…</code></td>
                    <td><code>{img.upstream_commit || '—'}</code></td>
                    <td>
                      {img.is_default ? (
                        <span className="status status-succeeded"><i />{t('默认')}</span>
                      ) : (
                        <span className={`status status-${img.status === 'active' ? 'pending' : 'failed'}`}>
                          <i />{img.status === 'active' ? t('可用') : t('已弃用')}
                        </span>
                      )}
                    </td>
                    <td>{formatDate(img.created_at)}</td>
                    <td>
                      <div className="row-actions">
                        {!img.is_default && img.status === 'active' && (
                          <button className="button subtle row-retry" type="button" disabled={working} onClick={() => setDefault(img.id)}>
                            <Star size={14} aria-hidden="true" />{t('设为默认')}
                          </button>
                        )}
                        <button className="button secondary row-retry" type="button" disabled={working} onClick={() => toggleStatus(img)}>
                          {img.status === 'active' ? t('弃用') : t('重新启用')}
                        </button>
                        <button
                          className="icon-button danger-icon"
                          type="button"
                          disabled={Boolean(img.is_default) || working}
                          title={
                            img.is_default
                              ? t('删除前请先切换默认镜像')
                              : t('删除镜像并清理节点上的镜像标签')
                          }
                          aria-label={t('删除镜像 {0}', img.image_ref)}
                          onClick={() => deleteImage(img)}
                        >
                          {deletingId === img.id ? (
                            <LoaderCircle size={15} className="spin" aria-hidden="true" />
                          ) : (
                            <Trash2 size={15} aria-hidden="true" />
                          )}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <StatePanel icon={Cpu} title={t('暂无训练镜像')} />
          )}
        </div>
      </section>

      {verification && <ImageVerificationDialog result={verification} onClose={() => setVerification(null)} />}
      {showGc && (
        <GarbageCollectionDialog onClose={() => setShowGc(false)}
          onCollected={(message) => { setShowGc(false); setInfoMessage(message); onRefresh() }} />
      )}

      {showAdd && (
        <Dialog title={t('登记训练镜像')} onClose={() => setShowAdd(false)} busy={busy}>
          <form onSubmit={submitImage}>
            <fieldset disabled={busy} className="dialog-body">
              {error && <Notice>{error}</Notice>}
              <label className="field">
                {t('训练后端')}
                <select value={form.backend_id} onChange={(e) => setForm({ ...form, backend_id: e.target.value })}>
                  {(plugins.backends || []).map((b) => (
                    <option key={b.id} value={b.id}>{b.display_name}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                {t('镜像地址（固定版本，禁用 :latest）')}
                <input
                  value={form.image_ref}
                  onChange={(e) => setForm({ ...form, image_ref: e.target.value })}
                  placeholder="registry.example.com/h3-diffsynth:2026.12.1-arm64"
                  maxLength={256}
                  required
                  spellCheck={false}
                />
              </label>
              <label className="field">
                {t('镜像摘要')}
                <input
                  value={form.image_digest}
                  onChange={(e) => setForm({ ...form, image_digest: e.target.value })}
                  placeholder="sha256:7d8f9e0a..."
                  maxLength={128}
                  required
                  spellCheck={false}
                />
              </label>
              <div className="training-two-col">
                <label className="field">
                  {t('上游框架 Commit')}
                  <input
                    value={form.upstream_commit}
                    onChange={(e) => setForm({ ...form, upstream_commit: e.target.value })}
                    placeholder="DiffSynth-Studio@a1b2c3d"
                  />
                </label>
                <label className="field">
                  {t('缓存 Schema 版本')}
                  <input
                    value={form.cache_schema_version}
                    onChange={(e) => setForm({ ...form, cache_schema_version: e.target.value })}
                    required
                  />
                </label>
              </div>
              <label className="field">
                {t('备注')}
                <input
                  value={form.notes}
                  onChange={(e) => setForm({ ...form, notes: e.target.value })}
                />
              </label>
              <label className="training-check-row">
                <input
                  type="checkbox"
                  checked={form.is_default}
                  onChange={(e) => setForm({ ...form, is_default: e.target.checked })}
                />
                <span>{t('设为该后端的默认镜像')}</span>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={() => setShowAdd(false)} disabled={busy}>{t('取消')}</button>
              <button className="button primary" type="submit" disabled={busy}>
                <Check size={16} aria-hidden="true" />{busy ? t('登记中…') : t('保存版本')}
              </button>
            </div>
          </form>
        </Dialog>
      )}
    </div>
  )
}
