import { useState } from 'react'
import { Check, Cpu, HardDrive, LoaderCircle, Network, Plus, RefreshCw, Server, Star, Trash2, X } from 'lucide-react'
import { describeError, request } from '../api.js'
import { Dialog, Notice, StatePanel, formatDate } from '../components.jsx'

export function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let v = Number(bytes)
  let i = 0
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i += 1
  }
  return `${v.toFixed(i === 0 ? 0 : 2)} ${units[i]}`
}

export default function ClusterImagesTab({ cluster, images, plugins, onRefresh }) {
  const [showAdd, setShowAdd] = useState(false)
  const [busy, setBusy] = useState(false)
  const [deletingId, setDeletingId] = useState('')
  const [error, setError] = useState('')
  const [infoMessage, setInfoMessage] = useState('')
  const defaultRegistry = cluster?.registry_host || '192.168.100.1:5000'
  const [form, setForm] = useState({
    backend_id: plugins.backends?.[0]?.id || 'diffsynth_studio',
    image_ref: `${defaultRegistry}/h3-diffsynth:2026.12.1-arm64`,
    image_digest: '',
    upstream_commit: '',
    cache_schema_version: 'v1',
    is_default: true,
    notes: '',
  })

  async function submitImage(event) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      await request('/training/images', { method: 'POST', body: form })
      setShowAdd(false)
      setForm((prev) => ({ ...prev, image_digest: '', notes: '' }))
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '登记镜像失败'))
    } finally {
      setBusy(false)
    }
  }

  async function setDefault(id) {
    setError('')
    try {
      await request(`/training/images/${encodeURIComponent(id)}/default`, { method: 'POST' })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '切换默认镜像失败'))
    }
  }

  async function toggleStatus(img) {
    setError('')
    const nextStatus = img.status === 'active' ? 'deprecated' : 'active'
    try {
      await request(`/training/images/${encodeURIComponent(img.id)}`, {
        method: 'PATCH',
        body: { status: nextStatus },
      })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '更新镜像状态失败'))
    }
  }

  async function deleteImage(img) {
    const nodesText = (img.synced_nodes || []).length ? img.synced_nodes.join(', ') : 'spark-0, spark-1'
    if (
      !window.confirm(
        `确认删除历史训练镜像「${img.image_ref}」？\n` +
          `• 将自动删除私有镜像仓库中的该版本 Manifest 并触发垃圾回收（GC）\n` +
          `• 将同步清理在线节点（${nodesText}）上的本地 Docker 镜像 Tag\n` +
          `• 已使用过该镜像的历史训练任务与参数快照会保留，不受影响`,
      )
    ) {
      return
    }
    setDeletingId(img.id)
    setError('')
    setInfoMessage('')
    try {
      const res = await request(`/training/images/${encodeURIComponent(img.id)}`, { method: 'DELETE' })
      const registryHintMap = {
        deleted: '远端仓库已删除',
        already_absent: '远端仓库已无此版本',
        skipped_shared_digest: '存在其他版本共享相同 Digest，已保留远端仓库 Manifest',
        skipped_external: '外部公共仓库镜像，仅清理集群本地记录',
      }
      const registryHint = registryHintMap[res.registry_status] || res.registry_status
      const gcHint = res.gc_ran ? '，已完成仓库 GC 回收' : ''
      const cleanedNodes = (res.deleted_nodes || []).join(', ') || '—'
      setInfoMessage(
        `已删除镜像 ${img.image_ref}（${registryHint}${gcHint}；已清理节点：${cleanedNodes}）。`,
      )
      const failedEntries = Object.entries(res.failed_nodes || {})
      if (failedEntries.length) {
        const failedDetail = failedEntries.map(([nid, reason]) => `${nid}: ${reason}`).join('；')
        setError(`远端仓库与登记记录已删除，但部分节点本地清理未完成：${failedDetail}`)
      }
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, `删除镜像 ${img.image_ref} 失败`))
    } finally {
      setDeletingId('')
    }
  }

  return (
    <div className="training-stack">
      {error && <Notice>{error}</Notice>}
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
          <div>
            <h2>DGX Spark 双机集群状态</h2>
            <p className="field-help">
              {cluster?.agent_online
                ? `Master Agent 在线 · 私有镜像源 ${cluster.registry_host || '10.0.0.10:5000'}`
                : 'Master Train Agent 当前未连接（仅本地资产管理可用；在 Spark-0 启动 train-agent 后自动上线）'}
            </p>
          </div>
          <button className="button secondary" type="button" onClick={onRefresh}>
            <RefreshCw size={16} aria-hidden="true" />刷新遥测
          </button>
        </div>

        <div className="training-section-body">
          {cluster?.nodes?.length ? (
            <div className="training-node-grid">
              {cluster.nodes.map((node) => {
                const hw = node.hardware || {}
                const usedMem = Math.max(0, (hw.mem_total_gb || 0) - (hw.mem_available_gb || 0))
                return (
                  <article className="training-node-card" key={node.node_id}>
                    <div className="training-node-head">
                      <div className="training-node-title">
                        <Server size={18} aria-hidden="true" />
                        <strong>{node.node_id}</strong>
                        <span className="training-pill">{node.role === 'master' ? 'Master · Rank 0' : 'Worker · Rank 1'}</span>
                      </div>
                      <span className={`status status-${node.online ? 'succeeded' : 'failed'}`}>
                        <i />{node.online ? '在线' : '离线'}
                      </span>
                    </div>
                    <div className="training-kv-grid">
                      <div>
                        <span className="muted"><Cpu size={13} aria-hidden="true" /> 统一内存</span>
                        <strong>{usedMem.toFixed(1)} / {(hw.mem_total_gb || 0).toFixed(0)} GB</strong>
                        <small className="muted">可用 {(hw.mem_available_gb || 0).toFixed(1)} GB</small>
                      </div>
                      <div>
                        <span className="muted"><HardDrive size={13} aria-hidden="true" /> NVMe 剩余</span>
                        <strong>{(hw.disk_free_gb || 0).toFixed(1)} GB</strong>
                        <small className="muted">GPU {hw.gpu_util_pct ?? 0}% · {hw.gpu_temp_c ?? 0}°C</small>
                      </div>
                      <div>
                        <span className="muted"><Network size={13} aria-hidden="true" /> ConnectX-7</span>
                        <strong>{node.rdma_ip}</strong>
                        <small className="muted">
                          {hw.rdma_link_up ? `${hw.rdma_speed_gbps || 200}GbE UP` : '未检测到 RDMA'}
                        </small>
                      </div>
                    </div>
                  </article>
                )
              })}
            </div>
          ) : (
            <StatePanel
              icon={Server}
              title="尚未收到节点心跳"
              description="在 Spark-0 / Spark-1 宿主机通过 systemd 启动 train-agent 后，这里会实时展示双机 128GB 统一内存、ConnectX-7 链路与镜像同步状态。"
            />
          )}
        </div>
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h2>训练镜像版本管理（`trainer_images`）</h2>
            <p className="field-help">运维离线构建并推送至 {defaultRegistry} 后在此登记不可变 Tag 与 sha256 digest（严禁 :latest），支持秒级切换默认版与回滚。</p>
          </div>
          <button className="button primary" type="button" onClick={() => setShowAdd(true)}>
            <Plus size={16} aria-hidden="true" />登记镜像版本
          </button>
        </div>

        <div className="table-scroll">
          {images.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>镜像 Tag</th>
                  <th>后端插件</th>
                  <th>Digest (sha256)</th>
                  <th>上游 Commit</th>
                  <th>状态</th>
                  <th>登记时间</th>
                  <th style={{ textAlign: 'right' }}>操作</th>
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
                        <span className="status status-succeeded"><i />默认生产版</span>
                      ) : (
                        <span className={`status status-${img.status === 'active' ? 'pending' : 'failed'}`}>
                          <i />{img.status === 'active' ? '可用' : '已弃用'}
                        </span>
                      )}
                    </td>
                    <td>{formatDate(img.created_at)}</td>
                    <td>
                      <div className="row-actions">
                        {!img.is_default && img.status === 'active' && (
                          <button className="button subtle row-retry" type="button" onClick={() => setDefault(img.id)}>
                            <Star size={14} aria-hidden="true" />设为默认
                          </button>
                        )}
                        <button className="button secondary row-retry" type="button" onClick={() => toggleStatus(img)}>
                          {img.status === 'active' ? '弃用' : '重新启用'}
                        </button>
                        <button
                          className="icon-button danger-icon"
                          type="button"
                          disabled={Boolean(img.is_default) || deletingId === img.id}
                          title={
                            img.is_default
                              ? '当前默认生产镜像不可删除，请先将其他版本设为默认'
                              : '删除镜像（自动删除私有仓库对应版本、触发 GC 并清理节点缓存）'
                          }
                          aria-label={`删除镜像 ${img.image_ref}`}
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
            <StatePanel
              icon={Cpu}
              title="尚未登记训练镜像"
              description={`先登记至少一个不可变版本的训练镜像（例如 ${defaultRegistry}/h3-diffsynth:2026.12.1-arm64），预缓存与训练任务会自动校验双机 digest 一致。`}
            />
          )}
        </div>
      </section>

      {showAdd && (
        <Dialog title="登记训练镜像版本" onClose={() => setShowAdd(false)} busy={busy}>
          <form onSubmit={submitImage}>
            <fieldset disabled={busy} className="dialog-body">
              <label className="field">
                训练后端
                <select value={form.backend_id} onChange={(e) => setForm({ ...form, backend_id: e.target.value })}>
                  {(plugins.backends || []).map((b) => (
                    <option key={b.id} value={b.id}>{b.display_name}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                不可变镜像地址（严禁 :latest）
                <input
                  value={form.image_ref}
                  onChange={(e) => setForm({ ...form, image_ref: e.target.value })}
                  required
                  spellCheck={false}
                />
              </label>
              <label className="field">
                镜像 Digest（sha256:...）
                <input
                  value={form.image_digest}
                  onChange={(e) => setForm({ ...form, image_digest: e.target.value })}
                  placeholder="sha256:7d8f9e0a..."
                  required
                  spellCheck={false}
                />
              </label>
              <div className="training-two-col">
                <label className="field">
                  上游框架 Commit
                  <input
                    value={form.upstream_commit}
                    onChange={(e) => setForm({ ...form, upstream_commit: e.target.value })}
                    placeholder="DiffSynth-Studio@a1b2c3d"
                  />
                </label>
                <label className="field">
                  缓存 Schema 版本
                  <input
                    value={form.cache_schema_version}
                    onChange={(e) => setForm({ ...form, cache_schema_version: e.target.value })}
                    required
                  />
                </label>
              </div>
              <label className="field">
                变更备注
                <input
                  value={form.notes}
                  onChange={(e) => setForm({ ...form, notes: e.target.value })}
                  placeholder="例如：支持 pdd_fused_heads 与 optimizer_step 计数"
                />
              </label>
              <label className="training-check-row">
                <input
                  type="checkbox"
                  checked={form.is_default}
                  onChange={(e) => setForm({ ...form, is_default: e.target.checked })}
                />
                <span>设为该后端当前默认镜像</span>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={() => setShowAdd(false)} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy}>
                <Check size={16} aria-hidden="true" />{busy ? '登记中…' : '保存版本'}
              </button>
            </div>
          </form>
        </Dialog>
      )}
    </div>
  )
}
