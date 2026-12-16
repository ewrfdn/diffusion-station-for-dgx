import { useState } from 'react'
import { Archive, Award, Columns2, Download, Link2, Unlink } from 'lucide-react'
import { describeError, request } from '../api'
import { Notice, StatePanel, formatBytes, formatDate } from '../components'
import type { LoraAsset, TrainingTabProps } from './types'

type AssetProps = TrainingTabProps<'loraAssets'> & { onEvaluate: (id: string) => void }

export default function LoraAssetsTab({ loraAssets, onRefresh, onEvaluate }: AssetProps) {
  const [error, setError] = useState('')
  const [busyId, setBusyId] = useState('')

  async function toggleComfyLink(asset: LoraAsset) {
    setBusyId(asset.id)
    setError('')
    try {
      await request(`/loras/assets/${encodeURIComponent(asset.id)}/comfyui-link`, {
        method: 'POST',
        body: { enable: !asset.comfyui_link_path },
      })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '切换 ComfyUI 硬链接失败'))
    } finally {
      setBusyId('')
    }
  }

  async function toggleArchive(asset: LoraAsset) {
    setBusyId(asset.id)
    setError('')
    try {
      await request(`/loras/assets/${encodeURIComponent(asset.id)}`, {
        method: 'PATCH',
        body: { status: asset.status === 'active' ? 'archived' : 'active' },
      })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '更新归档状态失败'))
    } finally {
      setBusyId('')
    }
  }

  return (
    <div className="training-stack">
      {error && <Notice>{error}</Notice>}

      <section className="panel">
        <div className="panel-heading">
          <h2>LoRA 资产</h2>
        </div>

        <div className="table-scroll">
          {loraAssets.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>名称 / 版本</th>
                  <th>触发词</th>
                  <th>Rank / Alpha</th>
                  <th>推荐权重</th>
                  <th>体积 / SHA256</th>
                  <th>ComfyUI</th>
                  <th>发布时间</th>
                  <th style={{ textAlign: 'right' }}>操作</th>
                </tr>
              </thead>
              <tbody>
                {loraAssets.map((a) => (
                  <tr key={a.id}>
                    <td>
                      <strong className="training-ink">{a.name} <span className="training-pill">{a.version}</span></strong>
                      {a.status === 'archived' && <span className="status status-pending">已归档</span>}
                      {a.notes && <div className="field-help">{a.notes}</div>}
                    </td>
                    <td><code>{a.trigger_word || '—'}</code></td>
                    <td><code>{a.rank} / {a.alpha}</code></td>
                    <td><strong>{Number(a.recommended_weight).toFixed(2)}</strong></td>
                    <td>
                      <div>{formatBytes(a.file_size_bytes)}</div>
                      <div className="field-help"><code title={a.sha256}>{a.sha256.slice(0, 12)}…</code></div>
                    </td>
                    <td>
                      {a.comfyui_link_path ? (
                        <span className="status status-succeeded" title={a.comfyui_link_path}><i />已推送</span>
                      ) : (
                        <span className="status status-pending"><i />未推送</span>
                      )}
                    </td>
                    <td>{formatDate(a.created_at)}</td>
                    <td>
                      <div className="row-actions">
                        {a.status === 'active' && (
                          <button className="button secondary row-retry" type="button" onClick={() => onEvaluate(a.id)}>
                            <Columns2 size={14} aria-hidden="true" />评测
                          </button>
                        )}
                        <button
                          className="button secondary row-retry"
                          type="button"
                          disabled={busyId === a.id}
                          onClick={() => toggleComfyLink(a)}
                        >
                          {a.comfyui_link_path ? <Unlink size={14} aria-hidden="true" /> : <Link2 size={14} aria-hidden="true" />}
                          {a.comfyui_link_path ? '撤回' : '推送'}
                        </button>
                        <a
                          className="button subtle row-retry"
                          href={`/api/loras/assets/${encodeURIComponent(a.id)}/download`}
                          download
                        >
                          <Download size={14} aria-hidden="true" />下载
                        </a>
                        <button
                          className="icon-button"
                          type="button"
                          title={a.status === 'active' ? '归档' : '恢复启用'}
                          disabled={busyId === a.id}
                          onClick={() => toggleArchive(a)}
                        >
                          <Archive size={15} aria-hidden="true" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <StatePanel icon={Award} title="暂无 LoRA 资产" />
          )}
        </div>
      </section>
    </div>
  )
}
