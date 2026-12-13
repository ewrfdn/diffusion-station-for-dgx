import { useEffect, useState } from 'react'
import { Award, Flame, GitBranch, Play, RotateCcw, Square, Trash2 } from 'lucide-react'
import { describeError, request } from '../api.js'
import { Dialog, Notice, StatePanel, digits, formatDate } from '../components.jsx'
import { formatBytes } from './ClusterImagesTab.jsx'

function LossCurveSvg({ metrics }) {
  if (!metrics.length) return <p className="field-help">等待容器上报 optimizer_step 指标…</p>
  const w = 680
  const h = 180
  const pad = 28
  const steps = metrics.map((m) => m.step)
  const losses = metrics.map((m) => m.loss)
  const minS = Math.min(...steps)
  const maxS = Math.max(...steps, minS + 1)
  const minL = Math.min(...losses)
  const maxL = Math.max(...losses, minL + 1e-4)

  const points = metrics
    .map((m) => {
      const x = pad + ((m.step - minS) / (maxS - minS)) * (w - pad * 2)
      const y = h - pad - ((m.loss - minL) / (maxL - minL)) * (h - pad * 2)
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')

  return (
    <div className="training-chart-wrap">
      <svg viewBox={`0 0 ${w} ${h}`} className="training-loss-svg" role="img" aria-label="训练 Loss 曲线">
        <line x1={pad} y1={h - pad} x2={w - pad} y2={h - pad} stroke="var(--line)" />
        <line x1={pad} y1={pad} x2={pad} y2={h - pad} stroke="var(--line)" />
        <polyline fill="none" stroke="var(--accent)" strokeWidth="2.2" points={points} />
        <text x={pad} y={16} fill="var(--muted)" fontSize="11">max {maxL.toFixed(4)}</text>
        <text x={pad} y={h - 8} fill="var(--muted)" fontSize="11">Step {minS}</text>
        <text x={w - pad - 56} y={h - 8} fill="var(--muted)" fontSize="11">Step {maxS}</text>
      </svg>
    </div>
  )
}

export default function TrainJobsTab({ trainJobs, caches, plugins, onRefresh }) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [selectedJobId, setSelectedJobId] = useState(trainJobs[0]?.id || null)
  const [detail, setDetail] = useState(null)
  const [showCreate, setShowCreate] = useState(false)
  const [publishTarget, setPublishTarget] = useState(null)
  const [lightboxUrl, setLightboxUrl] = useState('')

  const readyTrainCaches = caches.filter((c) => c.cache_type === 'train_feature' && c.status === 'ready')
  const readyValCaches = caches.filter((c) => c.cache_type === 'val_prompt' && c.status === 'ready')

  const [jobForm, setJobForm] = useState({
    display_name: 'H3二次元_720p_r64',
    train_cache_id: '',
    val_cache_id: '',
    backend_id: plugins.backends?.[0]?.id || 'diffsynth_studio',
    dual_node: true,
    parent_job_id: null,
    init_checkpoint_id: null,
    rank: 64,
    alpha: 32,
    learning_rate: 1e-4,
    lr_scheduler: 'cosine',
    epochs: 3,
    gradient_accumulation_steps: 8,
    save_every_steps: 250,
    eval_every_steps: 250,
    caption_dropout: 0.08,
    val_width: 1920,
    val_height: 1088,
  })

  const [pubForm, setPubForm] = useState({
    name: '',
    version: 'v1',
    trigger_word: '',
    recommended_weight: 0.85,
    notes: '',
    link_to_comfyui: false,
  })

  const activeBackend = (plugins.backends || []).find((b) => b.id === jobForm.backend_id)
  const supportsMultiNode = activeBackend ? activeBackend.capabilities?.supports_multi_node !== false : true

  useEffect(() => {
    if (!selectedJobId && trainJobs.length) {
      setSelectedJobId(trainJobs[0].id)
    }
  }, [trainJobs, selectedJobId])

  useEffect(() => {
    if (!selectedJobId) {
      setDetail(null)
      return
    }
    let cancelled = false
    request(`/training/jobs/${encodeURIComponent(selectedJobId)}`)
      .then((res) => { if (!cancelled) setDetail(res) })
      .catch(() => {})
    return () => { cancelled = true }
  }, [selectedJobId, trainJobs])

  function openNewJobDialog(opts = {}) {
    setJobForm((cur) => ({
      ...cur,
      display_name: opts.display_name || cur.display_name,
      train_cache_id: opts.train_cache_id || readyTrainCaches[0]?.id || '',
      val_cache_id: opts.val_cache_id ?? (readyValCaches[0]?.id || ''),
      parent_job_id: opts.parent_job_id || null,
      init_checkpoint_id: opts.init_checkpoint_id || null,
      learning_rate: opts.learning_rate ?? cur.learning_rate,
    }))
    setShowCreate(true)
  }

  async function submitTrainJob(event) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      const created = await request('/training/jobs', {
        method: 'POST',
        body: {
          display_name: jobForm.display_name,
          train_cache_id: jobForm.train_cache_id,
          val_cache_id: jobForm.val_cache_id || null,
          backend_id: jobForm.backend_id,
          target_nodes: supportsMultiNode && jobForm.dual_node ? ['spark-0', 'spark-1'] : ['spark-0'],
          parent_job_id: jobForm.parent_job_id,
          init_checkpoint_id: jobForm.init_checkpoint_id,
          lora: {
            rank: Number(jobForm.rank),
            alpha: Number(jobForm.alpha),
            target_modules: ['attn.qkv_proj', 'attn.out_proj', 'mlp.fc1', 'mlp.fc2'],
            extra_exclude: ['adaln_proj'],
          },
          training: {
            epochs: Number(jobForm.epochs),
            micro_batch_size: 1,
            gradient_accumulation_steps: Number(jobForm.gradient_accumulation_steps),
            learning_rate: Number(jobForm.learning_rate),
            lr_scheduler: jobForm.lr_scheduler,
            warmup_ratio: 0.05,
            optimizer: 'adamw8bit',
            weight_decay: 0.01,
            caption_dropout: Number(jobForm.caption_dropout),
            save_every_steps: Number(jobForm.save_every_steps),
            eval_every_steps: Number(jobForm.eval_every_steps),
            keep_last_snapshots: 2,
          },
          validation: {
            enabled: Boolean(jobForm.val_cache_id),
            steps: 6,
            cfg_scale: 1.0,
            width: Number(jobForm.val_width),
            height: Number(jobForm.val_height),
          },
        },
      })
      setShowCreate(false)
      setSelectedJobId(created.id)
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '提交训练任务失败'))
    } finally {
      setBusy(false)
    }
  }

  async function cancelJob(jobId) {
    setError('')
    try {
      await request(`/training/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '早停训练失败'))
    }
  }

  async function resumeJob(jobId, mode) {
    setError('')
    try {
      await request(`/training/jobs/${encodeURIComponent(jobId)}/resume`, {
        method: 'POST',
        body: { resume_mode: mode },
      })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '续训提交失败'))
    }
  }

  async function pruneUnselected(jobId) {
    if (!window.confirm('确认清理本任务所有未发布为正式 LoRA 的临时 Checkpoint 文件以释放 NVMe？采样图和历史记录会保留。')) return
    setError('')
    try {
      await request(`/loras/jobs/${encodeURIComponent(jobId)}/checkpoints/prune`, {
        method: 'POST',
        body: { keep_checkpoint_ids: [] },
      })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '清理临时 Checkpoint 失败'))
    }
  }

  async function submitPublish(event) {
    event.preventDefault()
    if (!publishTarget) return
    setBusy(true)
    setError('')
    try {
      await request('/loras/assets/publish', {
        method: 'POST',
        body: {
          checkpoint_id: publishTarget.id,
          name: pubForm.name,
          version: pubForm.version,
          trigger_word: pubForm.trigger_word || null,
          recommended_weight: Number(pubForm.recommended_weight) || 0.85,
          notes: pubForm.notes,
          link_to_comfyui: pubForm.link_to_comfyui,
        },
      })
      setPublishTarget(null)
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, '发布正式 LoRA 失败'))
    } finally {
      setBusy(false)
    }
  }

  const samples = detail?.samples || []
  const sampleSteps = [...new Set(samples.map((s) => s.step))].sort((a, b) => a - b)
  const promptRows = [...new Map(samples.map((s) => [s.prompt_index, s.prompt_text])).entries()].sort((a, b) => a[0] - b[0])
  const sampleLookup = new Map(samples.map((s) => [`${s.step}:${s.prompt_index}`, s]))

  return (
    <div className="training-stack">
      {error && <Notice>{error}</Notice>}

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h2>纯 DiT 双机训练任务（单任务单分辨率 · 改超参秒开）</h2>
            <p className="field-help">显式选择 1 份就绪训练缓存 + 1 份主节点验证词缓存；720p→1080p 精修可在健康步数一键发起子任务。</p>
          </div>
          <button
            className="button primary"
            type="button"
            disabled={!readyTrainCaches.length}
            onClick={() => openNewJobDialog()}
          >
            <Play size={16} aria-hidden="true" />新建纯 DiT 训练
          </button>
        </div>

        <div className="table-scroll">
          {trainJobs.length ? (
            <table className="task-table">
              <thead>
                <tr>
                  <th>实验名称 / ID</th>
                  <th>训练缓存</th>
                  <th>阶段</th>
                  <th>优化步数</th>
                  <th>最新 Loss</th>
                  <th>状态</th>
                  <th>创建时间</th>
                </tr>
              </thead>
              <tbody>
                {trainJobs.map((j) => (
                  <tr
                    key={j.id}
                    className={j.id === selectedJobId ? 'training-row-active' : ''}
                    onClick={() => setSelectedJobId(j.id)}
                    style={{ cursor: 'pointer' }}
                  >
                    <td>
                      <strong className="training-ink">{j.display_name}</strong>
                      <div className="field-help">
                        <code>{j.id}</code>
                        {j.parent_job_id && <span> · 继承自 {j.parent_job_id}</span>}
                      </div>
                    </td>
                    <td><code>{j.train_cache_id}</code></td>
                    <td><code>{j.current_stage}</code></td>
                    <td>{digits.format(j.current_step)} / {digits.format(j.total_steps || 0)}</td>
                    <td>{j.latest_loss != null ? j.latest_loss.toFixed(4) : '—'}</td>
                    <td>
                      <span className={`status status-${j.status === 'queued' ? 'pending' : j.status === 'cancelled' ? 'deletion_pending' : j.status}`}>
                        <i />{j.status}
                      </span>
                    </td>
                    <td>{formatDate(j.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <StatePanel
              icon={Flame}
              title="暂无纯 DiT 训练任务"
              description="先在「缓存与验证词」生成并就绪至少 1 份训练特征缓存，即可在此秒开双机 DDP 训练。"
            />
          )}
        </div>
      </section>

      {detail?.job && (
        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>任务详情：{detail.job.display_name}</h2>
              <p className="field-help">
                缓存 <code>{detail.job.train_cache_id}</code> · 镜像 digest <code>{detail.job.image_digest.slice(0, 18)}…</code>
                {detail.job.error_detail && <span className="calls-fail-note"> · {detail.job.error_code}: {detail.job.error_detail}</span>}
              </p>
            </div>
            <div className="training-inline-actions">
              {(detail.job.status === 'running' || detail.job.status === 'queued') && (
                <button className="button danger-button" type="button" onClick={() => cancelJob(detail.job.id)}>
                  <Square size={15} aria-hidden="true" />早停训练
                </button>
              )}
              {(detail.job.status === 'failed' || detail.job.status === 'cancelled') && detail.job.latest_resume_step != null && (
                <button className="button secondary" type="button" onClick={() => resumeJob(detail.job.id, 'exact_state')}>
                  <RotateCcw size={15} aria-hidden="true" />精确续训 (Step {detail.job.latest_resume_step})
                </button>
              )}
              {(detail.checkpoints || []).some((c) => !c.is_pruned) && (
                <button className="button secondary" type="button" onClick={() => pruneUnselected(detail.job.id)}>
                  <Trash2 size={15} aria-hidden="true" />清理未选中临时权重
                </button>
              )}
            </div>
          </div>

          <div className="training-section-body training-stack">
            <div>
              <h3 className="training-subhead">Loss 曲线（按 `optimizer_step` 连贯计数）</h3>
              <LossCurveSvg metrics={detail.metrics || []} />
            </div>

            <div>
              <h3 className="training-subhead">可发布 Checkpoint（`.safetensors` 纯权重）</h3>
              {detail.checkpoints?.length ? (
                <div className="table-scroll">
                  <table className="task-table">
                    <thead>
                      <tr>
                        <th>Step</th>
                        <th>Epoch</th>
                        <th>Loss</th>
                        <th>体积</th>
                        <th>状态</th>
                        <th style={{ textAlign: 'right' }}>决策操作</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.checkpoints.map((c) => (
                        <tr key={c.id}>
                          <td><strong>Step {c.step}</strong></td>
                          <td>{Number(c.epoch).toFixed(2)}</td>
                          <td>{c.loss != null ? Number(c.loss).toFixed(4) : '—'}</td>
                          <td>{formatBytes(c.file_size_bytes)}</td>
                          <td>{c.is_pruned ? '已清理释放' : c.is_final ? '最终步' : '磁盘完好'}</td>
                          <td>
                            <div className="row-actions">
                              {!c.is_pruned && (
                                <>
                                  <button
                                    className="button secondary row-retry"
                                    type="button"
                                    onClick={() => openNewJobDialog({
                                      display_name: `${detail.job.display_name}_1080p_from_s${c.step}`,
                                      parent_job_id: detail.job.id,
                                      init_checkpoint_id: c.id,
                                      learning_rate: 4e-5,
                                    })}
                                  >
                                    <GitBranch size={14} aria-hidden="true" />开 1080p 子任务
                                  </button>
                                  <button
                                    className="button primary row-retry"
                                    type="button"
                                    onClick={() => {
                                      setPubForm({
                                        name: detail.job.display_name,
                                        version: `s${c.step}`,
                                        trigger_word: '',
                                        recommended_weight: 0.85,
                                        notes: `源自 ${detail.job.id} Step ${c.step}`,
                                        link_to_comfyui: false,
                                      })
                                      setPublishTarget(c)
                                    }}
                                  >
                                    <Award size={14} aria-hidden="true" />发布正式 LoRA
                                  </button>
                                </>
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="field-help">尚无落盘 Checkpoint。</p>
              )}
            </div>

            <div>
              <h3 className="training-subhead">步数 × 提示词 6-Step 验证采样对比矩阵</h3>
              {sampleSteps.length ? (
                <div className="table-scroll">
                  <table className="training-matrix">
                    <thead>
                      <tr>
                        <th>验证提示词</th>
                        {sampleSteps.map((st) => <th key={st}>Step {st}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {promptRows.map(([pIdx, pText]) => (
                        <tr key={pIdx}>
                          <td className="training-matrix-prompt">
                            <strong>#{pIdx}</strong>
                            <span>{pText}</span>
                          </td>
                          {sampleSteps.map((st) => {
                            const smp = sampleLookup.get(`${st}:${pIdx}`)
                            if (!smp) return <td key={st}>—</td>
                            const url = `/api/loras/samples/${encodeURIComponent(smp.id)}/image`
                            return (
                              <td key={st}>
                                <button
                                  type="button"
                                  className="training-sample-thumb"
                                  onClick={() => setLightboxUrl(url)}
                                >
                                  <img src={url} alt={`Step ${st} Prompt ${pIdx}`} loading="lazy" />
                                </button>
                              </td>
                            )
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="field-help">触发 `eval_every_steps` 后，Spark-0 生成的 6-Step 验证对比图会在此实时刷新。</p>
              )}
            </div>
          </div>
        </section>
      )}

      {showCreate && (
        <Dialog title="新建纯 DiT 双机训练任务" className="training-wide-dialog" onClose={() => setShowCreate(false)} busy={busy}>
          <form onSubmit={submitTrainJob}>
            <fieldset disabled={busy} className="dialog-body">
              <label className="field">
                实验名称
                <input value={jobForm.display_name} onChange={(e) => setJobForm({ ...jobForm, display_name: e.target.value })} required />
              </label>

              {jobForm.init_checkpoint_id && (
                <div className="task-retry-feedback">
                  <span>子任务继承起步权重：<code>{jobForm.init_checkpoint_id}</code>（Master 将物化复制至本任务 init/ 并同步双机）</span>
                </div>
              )}

              <div className="training-two-col">
                <label className="field">
                  选择已就绪训练特征缓存（必填）
                  <select value={jobForm.train_cache_id} onChange={(e) => setJobForm({ ...jobForm, train_cache_id: e.target.value })} required>
                    {readyTrainCaches.map((c) => (
                      <option key={c.id} value={c.id}>{c.id} ({c.resolution_profile} · {c.item_count} 张)</option>
                    ))}
                  </select>
                </label>
                <label className="field">
                  选择主节点验证词缓存（可选）
                  <select value={jobForm.val_cache_id} onChange={(e) => setJobForm({ ...jobForm, val_cache_id: e.target.value })}>
                    <option value="">关闭中途验证出图</option>
                    {readyValCaches.map((c) => (
                      <option key={c.id} value={c.id}>{c.id} ({c.item_count} 条 Prompt)</option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="training-three-col">
                <label className="field">
                  LoRA Rank
                  <input type="number" value={jobForm.rank} onChange={(e) => setJobForm({ ...jobForm, rank: e.target.value })} min={4} max={256} />
                </label>
                <label className="field">
                  LoRA Alpha
                  <input type="number" value={jobForm.alpha} onChange={(e) => setJobForm({ ...jobForm, alpha: e.target.value })} min={1} max={256} />
                </label>
                <label className="field">
                  学习率 (LR)
                  <input type="number" step="any" value={jobForm.learning_rate} onChange={(e) => setJobForm({ ...jobForm, learning_rate: e.target.value })} />
                </label>
              </div>

              <div className="training-three-col">
                <label className="field">
                  Epochs
                  <input type="number" value={jobForm.epochs} onChange={(e) => setJobForm({ ...jobForm, epochs: e.target.value })} min={1} max={100} />
                </label>
                <label className="field">
                  梯度累积步数
                  <input type="number" value={jobForm.gradient_accumulation_steps} onChange={(e) => setJobForm({ ...jobForm, gradient_accumulation_steps: e.target.value })} min={1} max={128} />
                </label>
                <label className="field">
                  LR 调度器
                  <select value={jobForm.lr_scheduler} onChange={(e) => setJobForm({ ...jobForm, lr_scheduler: e.target.value })}>
                    <option value="cosine">cosine + warmup</option>
                    <option value="constant_with_warmup">constant_with_warmup</option>
                    <option value="constant">constant</option>
                  </select>
                </label>
              </div>

              <div className="training-three-col">
                <label className="field">
                  保存频率 (optimizer_step)
                  <input type="number" value={jobForm.save_every_steps} onChange={(e) => setJobForm({ ...jobForm, save_every_steps: e.target.value })} min={1} />
                </label>
                <label className="field">
                  采样验证宽 (32 倍数)
                  <input type="number" step={32} value={jobForm.val_width} onChange={(e) => setJobForm({ ...jobForm, val_width: e.target.value })} />
                </label>
                <label className="field">
                  采样验证高 (32 倍数)
                  <input type="number" step={32} value={jobForm.val_height} onChange={(e) => setJobForm({ ...jobForm, val_height: e.target.value })} />
                </label>
              </div>

              <label className="training-check-row">
                <input
                  type="checkbox"
                  checked={supportsMultiNode && jobForm.dual_node}
                  disabled={!supportsMultiNode}
                  onChange={(e) => setJobForm({ ...jobForm, dual_node: e.target.checked })}
                />
                <span>
                  {supportsMultiNode
                    ? '启用 Spark-0 + Spark-1 双机 DDP (ConnectX-7 200GbE 静态 Rendezvous)'
                    : '当前后端仅支持单机 Spark-0 运行'}
                </span>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={() => setShowCreate(false)} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy}>{busy ? '启动中…' : '立即开训'}</button>
            </div>
          </form>
        </Dialog>
      )}

      {publishTarget && (
        <Dialog title={`发布正式 LoRA（Step ${publishTarget.step}）`} onClose={() => setPublishTarget(null)} busy={busy}>
          <form onSubmit={submitPublish}>
            <fieldset disabled={busy} className="dialog-body">
              <p className="field-help">发布时自动执行 ComfyUI 键名转换、显式写入每层 `.alpha` 标量张量并做静态完整性校验，防止加载强度翻倍。</p>
              <div className="training-two-col">
                <label className="field">
                  资产名称
                  <input value={pubForm.name} onChange={(e) => setPubForm({ ...pubForm, name: e.target.value })} required />
                </label>
                <label className="field">
                  版本号
                  <input value={pubForm.version} onChange={(e) => setPubForm({ ...pubForm, version: e.target.value })} required />
                </label>
              </div>
              <div className="training-two-col">
                <label className="field">
                  触发词（留空自动继承数据集触发词）
                  <input value={pubForm.trigger_word} onChange={(e) => setPubForm({ ...pubForm, trigger_word: e.target.value })} />
                </label>
                <label className="field">
                  推荐推理权重
                  <input type="number" step="0.05" min="0" max="2" value={pubForm.recommended_weight} onChange={(e) => setPubForm({ ...pubForm, recommended_weight: e.target.value })} />
                </label>
              </div>
              <label className="field">
                评测笔记
                <textarea rows={2} value={pubForm.notes} onChange={(e) => setPubForm({ ...pubForm, notes: e.target.value })} />
              </label>
              <label className="training-check-row">
                <input
                  type="checkbox"
                  checked={pubForm.link_to_comfyui}
                  onChange={(e) => setPubForm({ ...pubForm, link_to_comfyui: e.target.checked })}
                />
                <span>发布后立即硬链接到 ComfyUI `loras/` 目录</span>
              </label>
            </fieldset>
            <div className="dialog-actions">
              <button className="button secondary" type="button" onClick={() => setPublishTarget(null)} disabled={busy}>取消</button>
              <button className="button primary" type="submit" disabled={busy}>{busy ? '转换校验并发布…' : '确认发布'}</button>
            </div>
          </form>
        </Dialog>
      )}

      {lightboxUrl && (
        <Dialog title="6-Step 验证图放大对比" className="training-wide-dialog" onClose={() => setLightboxUrl('')}>
          <div className="dialog-body">
            <img src={lightboxUrl} alt="6-Step 放大预览" style={{ width: '100%', borderRadius: 8 }} />
          </div>
        </Dialog>
      )}
    </div>
  )
}
