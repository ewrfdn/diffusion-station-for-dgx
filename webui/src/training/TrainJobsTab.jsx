import { useEffect, useState } from 'react'
import {
  Award,
  Copy,
  CopyPlus,
  Flame,
  FolderOpen,
  GitBranch,
  LoaderCircle,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Trash2,
  X,
} from 'lucide-react'
import { describeError, request } from '../api.js'
import { Dialog, Notice, StatePanel, digits, formatDate } from '../components.jsx'
import DirectoryPicker from '../DirectoryPicker.jsx'
import { formatBytes } from './ClusterImagesTab.jsx'

const TIMESTEP_WEIGHTING_LABELS = {
  pdd_balanced: 'pdd_balanced（推荐 · 压低高噪防发糊）',
  uniform: 'uniform（全 1.0 等权）',
  bell: 'bell（DiffSynth 原生钟形）',
  detail_focus: 'detail_focus（低噪细节精修）',
}

function basenameOfPath(rawPath) {
  if (!rawPath) return ''
  const parts = String(rawPath).replace(/\\/g, '/').split('/')
  return parts[parts.length - 1] || String(rawPath)
}

function sanitizeSpecForDisplay(spec) {
  if (!spec || typeof spec !== 'object') return {}
  const copy = { ...spec }
  if (copy.runtime && typeof copy.runtime === 'object') {
    const rt = { ...copy.runtime }
    delete rt.callback_token
    copy.runtime = rt
  }
  return copy
}

function formatLearningRate(value) {
  if (value == null || value === '') return '—'
  const num = Number(value)
  if (!Number.isFinite(num)) return String(value)
  if (num > 0 && num < 0.01) return num.toExponential().replace(/e([+-])(\d)/, 'e$1$2')
  return String(num)
}

function extractJobParams(job) {
  const spec = job?.spec && typeof job.spec === 'object' ? job.spec : {}
  const lora = spec.lora || {}
  const training = spec.training || {}
  const validation = spec.validation || {}
  const modelWeights = spec.model_weights || {}
  const runtime = spec.runtime || {}
  const trainerImage = runtime.trainer_image || {}
  const nodes = (job?.target_nodes?.length ? job.target_nodes : spec.target_nodes) || ['spark-0']
  const microBatch = Number(training.micro_batch_size || 1)
  const gradAccum = Number(training.gradient_accumulation_steps || 1)
  const globalBatch = microBatch * gradAccum * Math.max(nodes.length, 1)
  const rank = lora.rank != null ? Number(lora.rank) : null
  const alpha = lora.alpha != null ? Number(lora.alpha) : null
  const scale = rank && alpha != null ? alpha / rank : null
  return {
    spec,
    lora,
    training,
    validation,
    modelWeights,
    runtime,
    trainerImage,
    nodes,
    microBatch,
    gradAccum,
    globalBatch,
    rank,
    alpha,
    scale,
  }
}

function LossCurveSvg({ metrics }) {
  if (!metrics.length) return <p className="field-help">等待容器上报 optimizer_step 指标…</p>
  const w = 680
  const h = 196
  const padLeft = 56
  const padRight = 24
  const padTop = 28
  const padBottom = 26
  const plotW = w - padLeft - padRight
  const plotH = h - padTop - padBottom

  // Prefer trainer-reported EMA; fall back to client-side EMA (beta=0.9) for historical runs
  let fallbackEma = null
  const enriched = metrics.map((m) => {
    const raw = Number(m.loss)
    fallbackEma = fallbackEma == null ? raw : 0.9 * fallbackEma + 0.1 * raw
    const ema = m.ema_loss != null && Number.isFinite(Number(m.ema_loss)) ? Number(m.ema_loss) : fallbackEma
    return { step: Number(m.step), raw, ema }
  })

  const steps = enriched.map((m) => m.step)
  const allY = enriched.flatMap((m) => [m.raw, m.ema])
  const minS = Math.min(...steps)
  const maxS = Math.max(...steps, minS + 1)
  const minL = Math.min(...allY)
  const maxL = Math.max(...allY, minL + 1e-4)
  const midL = (minL + maxL) / 2

  const toX = (s) => padLeft + ((s - minS) / (maxS - minS)) * plotW
  const toY = (v) => padTop + plotH - ((v - minL) / (maxL - minL)) * plotH

  const rawPoints = enriched.map((m) => `${toX(m.step).toFixed(1)},${toY(m.raw).toFixed(1)}`).join(' ')
  const emaPoints = enriched.map((m) => `${toX(m.step).toFixed(1)},${toY(m.ema).toFixed(1)}`).join(' ')
  const latest = enriched[enriched.length - 1]
  const midY = toY(midL)

  return (
    <div className="training-chart-wrap">
      <svg viewBox={`0 0 ${w} ${h}`} className="training-loss-svg" role="img" aria-label="训练 Loss 曲线（含 EMA 平滑）">
        <line x1={padLeft} y1={padTop} x2={w - padRight} y2={padTop} stroke="var(--line)" strokeDasharray="3 3" strokeOpacity="0.6" />
        <line x1={padLeft} y1={midY} x2={w - padRight} y2={midY} stroke="var(--line)" strokeDasharray="3 3" strokeOpacity="0.45" />
        <line x1={padLeft} y1={padTop + plotH} x2={w - padRight} y2={padTop + plotH} stroke="var(--line)" />
        <line x1={padLeft} y1={padTop} x2={padLeft} y2={padTop + plotH} stroke="var(--line)" />

        <polyline fill="none" stroke="var(--accent)" strokeOpacity="0.32" strokeWidth="1.4" points={rawPoints} />
        <polyline fill="none" stroke="var(--accent)" strokeWidth="2.4" points={emaPoints} />

        <text x={padLeft - 6} y={padTop + 4} fill="var(--muted)" fontSize="10.5" textAnchor="end">{maxL.toFixed(4)}</text>
        <text x={padLeft - 6} y={midY + 4} fill="var(--muted)" fontSize="10.5" textAnchor="end">{midL.toFixed(4)}</text>
        <text x={padLeft - 6} y={padTop + plotH + 3} fill="var(--muted)" fontSize="10.5" textAnchor="end">{minL.toFixed(4)}</text>

        <text x={padLeft} y={16} fill="var(--muted)" fontSize="11">
          min {minL.toFixed(4)} · max {maxL.toFixed(4)}
        </text>
        <line x1={w - padRight - 228} y1={12} x2={w - padRight - 210} y2={12} stroke="var(--accent)" strokeWidth="2.4" />
        <text x={w - padRight - 204} y={16} fill="var(--ink)" fontSize="11">
          EMA {latest.ema.toFixed(4)}
        </text>
        <line x1={w - padRight - 108} y1={12} x2={w - padRight - 90} y2={12} stroke="var(--accent)" strokeOpacity="0.4" strokeWidth="1.6" />
        <text x={w - padRight - 84} y={16} fill="var(--muted)" fontSize="11">
          单步 {latest.raw.toFixed(4)}
        </text>

        <text x={padLeft} y={h - 7} fill="var(--muted)" fontSize="11">Step {minS}</text>
        <text x={w - padRight} y={h - 7} fill="var(--muted)" fontSize="11" textAnchor="end">Step {maxS}</text>
      </svg>
    </div>
  )
}

export default function TrainJobsTab({ trainJobs, caches, plugins, loraAssets = [], onRefresh }) {
  const [error, setError] = useState('')
  const [infoMessage, setInfoMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [deletingJobId, setDeletingJobId] = useState('')
  const [selectedJobId, setSelectedJobId] = useState(trainJobs[0]?.id || null)
  const [detail, setDetail] = useState(null)
  const [showCreate, setShowCreate] = useState(false)
  const [publishTarget, setPublishTarget] = useState(null)
  const [paramsJob, setParamsJob] = useState(null)
  const [copiedSpec, setCopiedSpec] = useState(false)
  const [lightboxUrl, setLightboxUrl] = useState('')
  const [trainingAdapters, setTrainingAdapters] = useState({ recommended_dir: '', items: [] })
  const [customAdapterMode, setCustomAdapterMode] = useState(false)
  const [showAdapterPicker, setShowAdapterPicker] = useState(false)

  const readyTrainCaches = caches.filter((c) => c.cache_type === 'train_feature' && c.status === 'ready')
  const readyValCaches = caches.filter((c) => c.cache_type === 'val_prompt' && c.status === 'ready')

  const [jobForm, setJobForm] = useState({
    display_name: 'H3二次元_720p_r32',
    train_cache_id: '',
    val_cache_id: '',
    backend_id: plugins.backends?.[0]?.id || 'diffsynth_studio',
    dual_node: true,
    parent_job_id: null,
    init_checkpoint_id: null,
    training_adapter: '',
    training_adapter_strength: 1.0,
    rank: 32,
    alpha: 16,
    learning_rate: 3e-5,
    lr_scheduler: 'cosine',
    timestep_weighting: 'pdd_balanced',
    epochs: 3,
    gradient_accumulation_steps: 4,
    save_every_steps: 37,
    eval_every_steps: 37,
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
    if (!trainJobs.length) {
      if (selectedJobId !== null) setSelectedJobId(null)
      return
    }
    if (!selectedJobId || !trainJobs.some((j) => j.id === selectedJobId)) {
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

  async function refreshTrainingAdapters(selectedPath = '') {
    try {
      const res = await request('/training/training-adapters')
      const items = Array.isArray(res?.items) ? res.items : []
      setTrainingAdapters({ recommended_dir: res?.recommended_dir || '', items })
      if (selectedPath && !items.some((it) => it.path === selectedPath)) {
        setCustomAdapterMode(true)
      }
    } catch {
      // Non-fatal: manual path entry remains available
    }
  }

  function openNewJobDialog(opts = {}) {
    const nextAdapter = opts.training_adapter !== undefined ? opts.training_adapter : jobForm.training_adapter
    setJobForm((cur) => ({
      ...cur,
      display_name: opts.display_name ?? cur.display_name,
      train_cache_id: opts.train_cache_id !== undefined ? opts.train_cache_id : (readyTrainCaches[0]?.id || ''),
      val_cache_id: opts.val_cache_id !== undefined ? opts.val_cache_id : (readyValCaches[0]?.id || ''),
      backend_id: opts.backend_id ?? cur.backend_id,
      dual_node: opts.dual_node !== undefined ? opts.dual_node : cur.dual_node,
      parent_job_id: opts.parent_job_id ?? null,
      init_checkpoint_id: opts.init_checkpoint_id ?? null,
      training_adapter: nextAdapter ?? '',
      training_adapter_strength: opts.training_adapter_strength ?? cur.training_adapter_strength,
      rank: opts.rank ?? cur.rank,
      alpha: opts.alpha ?? cur.alpha,
      learning_rate: opts.learning_rate ?? cur.learning_rate,
      lr_scheduler: opts.lr_scheduler ?? cur.lr_scheduler,
      timestep_weighting: opts.timestep_weighting ?? cur.timestep_weighting,
      epochs: opts.epochs ?? cur.epochs,
      gradient_accumulation_steps: opts.gradient_accumulation_steps ?? cur.gradient_accumulation_steps,
      save_every_steps: opts.save_every_steps ?? cur.save_every_steps,
      eval_every_steps: opts.eval_every_steps ?? cur.eval_every_steps,
      caption_dropout: opts.caption_dropout ?? cur.caption_dropout,
      val_width: opts.val_width ?? cur.val_width,
      val_height: opts.val_height ?? cur.val_height,
    }))
    setCustomAdapterMode(false)
    setShowAdapterPicker(false)
    refreshTrainingAdapters(nextAdapter || '')
    setShowCreate(true)
  }

  function cloneParamsToNewJob(job) {
    const p = extractJobParams(job)
    const canReuseTrainCache = readyTrainCaches.some((c) => c.id === job.train_cache_id)
    const canReuseValCache = job.val_cache_id && readyValCaches.some((c) => c.id === job.val_cache_id)
    setParamsJob(null)
    openNewJobDialog({
      display_name: `${job.display_name}_copy`,
      train_cache_id: canReuseTrainCache ? job.train_cache_id : (readyTrainCaches[0]?.id || ''),
      val_cache_id: canReuseValCache ? job.val_cache_id : '',
      backend_id: job.backend_id || jobForm.backend_id,
      dual_node: p.nodes.length > 1,
      parent_job_id: null,
      init_checkpoint_id: null,
      training_adapter: p.modelWeights.training_adapter || '',
      training_adapter_strength: p.training.training_adapter_strength ?? 1.0,
      rank: p.rank ?? 32,
      alpha: p.alpha ?? 16,
      learning_rate: p.training.learning_rate ?? 3e-5,
      lr_scheduler: p.training.lr_scheduler || 'cosine',
      timestep_weighting: p.training.timestep_weighting || 'pdd_balanced',
      epochs: p.training.epochs ?? 3,
      gradient_accumulation_steps: p.gradAccum || 4,
      save_every_steps: p.training.save_every_steps ?? 37,
      eval_every_steps: p.training.eval_every_steps ?? 37,
      caption_dropout: p.training.caption_dropout ?? 0.08,
      val_width: p.validation.width ?? 1920,
      val_height: p.validation.height ?? 1088,
    })
  }

  async function deleteTrainJob(job) {
    const linkedLoras = loraAssets.filter((a) => a.source_job_id === job.id)
    const nodesText = (job.target_nodes || []).length ? job.target_nodes.join(', ') : 'spark-0'
    const loraHint = linkedLoras.length
      ? `\n将同时级联删除 ${linkedLoras.length} 个关联的正式 LoRA 资产（含归档权重与 ComfyUI 链接）：\n` +
        linkedLoras.map((a) => `  • ${a.name} (${a.version}) [${a.id}]`).join('\n')
      : '\n当前无已发布的正式 LoRA 资产；将彻底删除本任务所有临时权重、快照、采样图与指标日志。'

    if (
      !window.confirm(
        `确认彻底删除训练任务「${job.display_name}」(${job.id})？\n` +
          `将级联清理节点（${nodesText}）上的 jobs/${job.id} 目录（含全部 Checkpoint、续训快照、验证图与日志）。` +
          `${loraHint}\n\n注：训练特征缓存与验证词缓存不会被删除，可继续复用。`,
      )
    ) {
      return
    }

    setDeletingJobId(job.id)
    setError('')
    setInfoMessage('')
    try {
      const res = await request(`/training/jobs/${encodeURIComponent(job.id)}`, { method: 'DELETE' })
      const cleanedNodes = (res.deleted_nodes || []).join(', ') || '—'
      const loraCount = (res.deleted_lora_assets || []).length
      const freedText = formatBytes(res.total_freed_bytes || 0)
      setInfoMessage(
        `已删除训练任务「${job.display_name}」（清理节点：${cleanedNodes}，级联删除 ${loraCount} 个正式 LoRA、${res.deleted_checkpoints_count || 0} 个 Checkpoint 与 ${res.deleted_samples_count || 0} 张采样图，共释放 ${freedText}）。`,
      )
      const failedEntries = Object.entries(res.failed_nodes || {})
      if (failedEntries.length) {
        const failedDetail = failedEntries.map(([nid, reason]) => `${nid}: ${reason}`).join('；')
        setError(`任务记录与主节点已删除，但部分离线节点暂未清理本地残留目录（${failedDetail}）。`)
      }
      if (paramsJob?.id === job.id) setParamsJob(null)
      if (selectedJobId === job.id) {
        const nextJob = trainJobs.find((item) => item.id !== job.id)
        setSelectedJobId(nextJob?.id || null)
        setDetail(null)
      }
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, `删除训练任务 ${job.id} 失败`))
    } finally {
      setDeletingJobId('')
    }
  }

  async function copySpecJson(job) {
    const text = JSON.stringify(sanitizeSpecForDisplay(job?.spec), null, 2)
    try {
      await navigator.clipboard.writeText(text)
      setCopiedSpec(true)
      window.setTimeout(() => setCopiedSpec(false), 1800)
    } catch {
      setError('复制到剪贴板失败，请手动展开原始 JSON 选中复制')
    }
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
          training_adapter: jobForm.training_adapter?.trim() || null,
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
            timestep_weighting: jobForm.timestep_weighting,
            training_adapter_strength: Number(jobForm.training_adapter_strength) || 1.0,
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
            eval_at_step_zero: true,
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
  const detailParams = detail?.job ? extractJobParams(detail.job) : null
  const detailLinkedLoras = detail?.job
    ? (detail.lora_assets || loraAssets.filter((a) => a.source_job_id === detail.job.id))
    : []
  const modalParams = paramsJob ? extractJobParams(paramsJob) : null
  const modalLinkedLoras = paramsJob ? loraAssets.filter((a) => a.source_job_id === paramsJob.id) : []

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
            <h2>纯 DiT 双机训练任务（单任务单分辨率 · 改超参秒开）</h2>
            <p className="field-help">显式选择 1 份就绪训练缓存 + 1 份主节点验证词缓存；支持查看任意历史任务完整参数，删除任务将级联清理多节点产物及对应 LoRA。</p>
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
                  <th style={{ textAlign: 'right' }}>操作</th>
                </tr>
              </thead>
              <tbody>
                {trainJobs.map((j) => {
                  const isActive = j.status === 'running' || j.status === 'queued'
                  const isDeleting = deletingJobId === j.id
                  const linkedCount = loraAssets.filter((a) => a.source_job_id === j.id).length
                  return (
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
                          {linkedCount > 0 && <span> · {linkedCount} 个正式 LoRA</span>}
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
                      <td onClick={(e) => e.stopPropagation()}>
                        <div className="row-actions">
                          <button
                            className="icon-button"
                            type="button"
                            title="查看训练参数快照"
                            aria-label={`查看 ${j.display_name} 的训练参数`}
                            onClick={() => {
                              setCopiedSpec(false)
                              setParamsJob(j)
                            }}
                          >
                            <SlidersHorizontal size={15} aria-hidden="true" />
                          </button>
                          <button
                            className="icon-button danger-icon"
                            type="button"
                            disabled={isActive || isDeleting}
                            title={
                              isActive
                                ? '训练任务运行或排队中，请先早停后再删除'
                                : '删除训练任务（级联删除所有 Checkpoint 与关联 LoRA）'
                            }
                            aria-label={`删除训练任务 ${j.display_name}`}
                            onClick={() => deleteTrainJob(j)}
                          >
                            {isDeleting ? (
                              <LoaderCircle size={15} className="spin" aria-hidden="true" />
                            ) : (
                              <Trash2 size={15} aria-hidden="true" />
                            )}
                          </button>
                        </div>
                      </td>
                    </tr>
                  )
                })}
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
              <button
                className="button secondary"
                type="button"
                onClick={() => {
                  setCopiedSpec(false)
                  setParamsJob(detail.job)
                }}
              >
                <SlidersHorizontal size={15} aria-hidden="true" />查看参数
              </button>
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
              <button
                className="button secondary training-danger-outline"
                type="button"
                disabled={detail.job.status === 'running' || detail.job.status === 'queued' || deletingJobId === detail.job.id}
                title={
                  detail.job.status === 'running' || detail.job.status === 'queued'
                    ? '任务运行中，请先早停后再删除'
                    : '彻底删除本任务及级联删除所有关联 LoRA'
                }
                onClick={() => deleteTrainJob(detail.job)}
              >
                {deletingJobId === detail.job.id ? (
                  <LoaderCircle size={15} className="spin" aria-hidden="true" />
                ) : (
                  <Trash2 size={15} aria-hidden="true" />
                )}
                删除任务
              </button>
            </div>
          </div>

          <div className="training-section-body training-stack">
            {detailParams && (
              <div className="training-param-chips" aria-label="关键训练参数速览">
                <span className="training-param-chip">
                  LoRA <strong>r{detailParams.rank ?? '—'} / α{detailParams.alpha ?? '—'}</strong>
                </span>
                <span className="training-param-chip">
                  LR <strong>{formatLearningRate(detailParams.training.learning_rate)}</strong>
                  <span>· {detailParams.training.lr_scheduler || '—'}</span>
                </span>
                <span className="training-param-chip">
                  Epochs <strong>{detailParams.training.epochs ?? '—'}</strong>
                </span>
                <span className="training-param-chip">
                  Global BS <strong>{detailParams.globalBatch}</strong>
                  <span>({detailParams.microBatch}×{detailParams.gradAccum}×{detailParams.nodes.length})</span>
                </span>
                <span className="training-param-chip">
                  Caption Dropout <strong>{detailParams.training.caption_dropout ?? '—'}</strong>
                </span>
                <span className="training-param-chip">
                  时间步权重 <strong>{detailParams.training.timestep_weighting || 'uniform'}</strong>
                </span>
                {detailParams.modelWeights.training_adapter && (
                  <span className="training-param-chip">
                    Training Adapter <strong>{basenameOfPath(detailParams.modelWeights.training_adapter)}</strong>
                  </span>
                )}
                <span className="training-param-chip">
                  节点 <strong>{detailParams.nodes.join(', ')}</strong>
                </span>
                {detailLinkedLoras.length > 0 && (
                  <span className="training-param-chip">
                    关联正式 LoRA <strong>{detailLinkedLoras.length} 个</strong>
                  </span>
                )}
              </div>
            )}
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
                        <th>Loss (EMA)</th>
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
                        {sampleSteps.map((st) => (
                          <th key={st}>
                            {st === 0
                              ? (detail.job.init_checkpoint_id ? 'Step 0 (起步对照)' : 'Step 0 (基座对照)')
                              : `Step ${st}`}
                          </th>
                        ))}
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
                <p className="field-help">开启验证词缓存后，开训前会先生成 Step 0 基座对照图，随后按 `eval_every_steps` 实时刷新 6-Step 对比矩阵。</p>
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
                  验证频率 (optimizer_step)
                  <input type="number" value={jobForm.eval_every_steps} onChange={(e) => setJobForm({ ...jobForm, eval_every_steps: e.target.value })} min={1} />
                </label>
                <label className="field">
                  Caption Dropout
                  <input type="number" step="0.01" min={0} max={0.5} value={jobForm.caption_dropout} onChange={(e) => setJobForm({ ...jobForm, caption_dropout: e.target.value })} />
                </label>
              </div>

              <div className="training-two-col">
                <label className="field">
                  时间步损失权重曲线
                  <select
                    value={jobForm.timestep_weighting}
                    onChange={(e) => setJobForm({ ...jobForm, timestep_weighting: e.target.value })}
                  >
                    {Object.entries(TIMESTEP_WEIGHTING_LABELS).map(([val, label]) => (
                      <option key={val} value={val}>{label}</option>
                    ))}
                  </select>
                </label>
                <div className="field">
                  <label htmlFor="training-adapter-select">去蒸馏 Training Adapter（可选 · 验证自动关闭）</label>
                  <div className="path-field">
                    <select
                      id="training-adapter-select"
                      value={
                        customAdapterMode
                          ? '__custom__'
                          : (trainingAdapters.items.some((it) => it.path === jobForm.training_adapter)
                            ? jobForm.training_adapter
                            : (jobForm.training_adapter ? '__custom__' : ''))
                      }
                      onChange={(e) => {
                        const val = e.target.value
                        if (val === '__custom__') {
                          setCustomAdapterMode(true)
                        } else {
                          setCustomAdapterMode(false)
                          setJobForm({ ...jobForm, training_adapter: val })
                        }
                      }}
                    >
                      <option value="">不启用（仅使用时间步权重保护）</option>
                      {trainingAdapters.items.map((it) => (
                        <option key={it.path} value={it.path}>
                          {it.name} ({formatBytes(it.file_size_bytes)})
                        </option>
                      ))}
                      <option value="__custom__">
                        {jobForm.training_adapter && !trainingAdapters.items.some((it) => it.path === jobForm.training_adapter)
                          ? `已选文件：${basenameOfPath(jobForm.training_adapter)}`
                          : '手动输入 / 浏览 Spark-0 文件…'}
                      </option>
                    </select>
                    <button
                      type="button"
                      className="button secondary"
                      disabled={busy}
                      title="浏览 Spark-0 服务器上的 .safetensors 文件"
                      onClick={() => setShowAdapterPicker(true)}
                    >
                      <FolderOpen size={16} aria-hidden="true" />选择文件
                    </button>
                  </div>
                </div>
              </div>

              {(customAdapterMode || jobForm.training_adapter) && (
                <div className="training-two-col">
                  <div className="field">
                    <label htmlFor="training-adapter-path">Training Adapter 路径（Spark-0 宿主机 `.safetensors`，自动同步双机）</label>
                    <div className="path-field">
                      <input
                        id="training-adapter-path"
                        value={jobForm.training_adapter}
                        placeholder={
                          trainingAdapters.recommended_dir
                            ? `${trainingAdapters.recommended_dir}/fizgig_minimax_h3_image_training_adapter.safetensors`
                            : '/srv/model/training_adapters/minimax_h3_training_adapter.safetensors'
                        }
                        spellCheck={false}
                        onChange={(e) => setJobForm({ ...jobForm, training_adapter: e.target.value })}
                      />
                      <button
                        type="button"
                        className="button secondary"
                        disabled={busy}
                        onClick={() => setShowAdapterPicker(true)}
                      >
                        <FolderOpen size={16} aria-hidden="true" />浏览
                      </button>
                    </div>
                  </div>
                  <label className="field">
                    Training Adapter 强度（训练期冻结挂载）
                    <input
                      type="number"
                      step="0.05"
                      min={0.05}
                      max={2.0}
                      value={jobForm.training_adapter_strength}
                      onChange={(e) => setJobForm({ ...jobForm, training_adapter_strength: e.target.value })}
                    />
                  </label>
                </div>
              )}

              {trainingAdapters.recommended_dir && (
                <p className="field-help">
                  将下载好的 Training Adapter `.safetensors` 放入 <code>{trainingAdapters.recommended_dir}</code>（或模型目录内）即可自动出现在下拉框，无需改动基座模型；训练时冻结加载、验证与导出时自动卸载。
                </p>
              )}

              <div className="training-two-col">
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

      {showCreate && showAdapterPicker && (
        <DirectoryPicker
          kind="input"
          mode="file"
          fileFilter="safetensors"
          title="选择 Training Adapter 权重文件 (.safetensors)"
          initialPath={jobForm.training_adapter?.trim() || trainingAdapters.recommended_dir || ''}
          onChoose={(pickedPath) => {
            const inList = trainingAdapters.items.some((it) => it.path === pickedPath)
            setCustomAdapterMode(!inList)
            setJobForm((cur) => ({ ...cur, training_adapter: pickedPath }))
            setShowAdapterPicker(false)
          }}
          onClose={() => setShowAdapterPicker(false)}
        />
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

      {paramsJob && modalParams && (
        <Dialog
          title={`历史训练参数快照：${paramsJob.display_name}`}
          className="training-wide-dialog"
          onClose={() => setParamsJob(null)}
        >
          <div className="dialog-body training-params-body">
            <div className="training-param-section">
              <h3>基础信息与资产绑定</h3>
              <div className="training-kv-grid">
                <div><span>任务 ID</span><code>{paramsJob.id}</code></div>
                <div><span>状态 / 阶段</span><strong>{paramsJob.status} · {paramsJob.current_stage}</strong></div>
                <div><span>训练节点</span><strong>{modalParams.nodes.join(', ')}</strong></div>
                <div><span>基座模型</span><code>{paramsJob.model_id}</code></div>
                <div><span>模型档位 / 后端</span><strong>{paramsJob.model_profile_id} · {paramsJob.backend_id}</strong></div>
                <div>
                  <span>权重 / 编码器精度</span>
                  <strong>{modalParams.modelWeights.precision || '—'} / {modalParams.modelWeights.text_encoder_precision || '—'}</strong>
                </div>
                <div>
                  <span>Training Adapter</span>
                  <code>
                    {modalParams.modelWeights.training_adapter
                      ? `${basenameOfPath(modalParams.modelWeights.training_adapter)} (×${modalParams.training.training_adapter_strength ?? 1.0})`
                      : '未启用'}
                  </code>
                </div>
                <div><span>训练特征缓存</span><code>{paramsJob.train_cache_id}</code></div>
                <div><span>验证词缓存</span><code>{paramsJob.val_cache_id || '未启用'}</code></div>
                <div><span>导出数据集</span><code>{paramsJob.dataset_id}</code></div>
                <div><span>训练镜像</span><code>{modalParams.trainerImage.image_ref || paramsJob.trainer_image_id}</code></div>
                <div><span>镜像 Digest</span><code>{paramsJob.image_digest ? `${paramsJob.image_digest.slice(0, 24)}…` : '—'}</code></div>
                <div><span>重试次数</span><strong>{paramsJob.retry_count ?? 0}</strong></div>
                <div><span>父任务 / 起步权重</span><code>{paramsJob.parent_job_id || paramsJob.init_checkpoint_id ? `${paramsJob.parent_job_id || '—'} / ${paramsJob.init_checkpoint_id || '—'}` : '从零开训'}</code></div>
                <div><span>创建时间</span><strong>{formatDate(paramsJob.created_at)}</strong></div>
                <div><span>起止时间</span><strong>{paramsJob.started_at ? formatDate(paramsJob.started_at) : '—'} → {paramsJob.finished_at ? formatDate(paramsJob.finished_at) : '—'}</strong></div>
              </div>
            </div>

            <div className="training-param-section">
              <h3>LoRA 结构参数</h3>
              <div className="training-kv-grid">
                <div><span>LoRA Rank</span><strong>{modalParams.rank ?? '—'}</strong></div>
                <div><span>LoRA Alpha</span><strong>{modalParams.alpha ?? '—'}</strong></div>
                <div><span>缩放系数 (α / r)</span><strong>{modalParams.scale != null ? modalParams.scale.toFixed(3) : '—'}</strong></div>
                <div style={{ gridColumn: '1 / -1' }}>
                  <span>目标模块 (target_modules)</span>
                  <code>{(modalParams.lora.target_modules || []).join(', ') || '—'}</code>
                </div>
                <div style={{ gridColumn: '1 / -1' }}>
                  <span>排除模块 (extra_exclude)</span>
                  <code>{(modalParams.lora.extra_exclude || []).join(', ') || '无'}</code>
                </div>
              </div>
            </div>

            <div className="training-param-section">
              <h3>优化器与训练超参</h3>
              <div className="training-kv-grid">
                <div><span>Epochs</span><strong>{modalParams.training.epochs ?? '—'}</strong></div>
                <div><span>Micro BS × 梯度累积</span><strong>{modalParams.microBatch} × {modalParams.gradAccum}</strong></div>
                <div><span>等效 Global Batch</span><strong>{modalParams.globalBatch}</strong></div>
                <div><span>学习率 (LR)</span><strong>{formatLearningRate(modalParams.training.learning_rate)}</strong></div>
                <div><span>LR 调度器</span><strong>{modalParams.training.lr_scheduler || '—'}</strong></div>
                <div>
                  <span>时间步权重曲线</span>
                  <strong>{modalParams.training.timestep_weighting || 'uniform (旧默认)'}</strong>
                </div>
                <div><span>Warmup 比例</span><strong>{modalParams.training.warmup_ratio ?? '—'}</strong></div>
                <div><span>优化器</span><strong>{modalParams.training.optimizer || '—'}</strong></div>
                <div><span>Weight Decay</span><strong>{modalParams.training.weight_decay ?? '—'}</strong></div>
                <div><span>Caption Dropout</span><strong>{modalParams.training.caption_dropout ?? '—'}</strong></div>
                <div><span>保存间隔 (save_every_steps)</span><strong>{modalParams.training.save_every_steps ?? '—'}</strong></div>
                <div><span>验证间隔 (eval_every_steps)</span><strong>{modalParams.training.eval_every_steps ?? '—'}</strong></div>
                <div><span>快照保留数</span><strong>{modalParams.training.keep_last_snapshots ?? '—'}</strong></div>
                <div><span>梯度裁剪 (max_grad_norm)</span><strong>{modalParams.training.max_grad_norm ?? '1.0 (默认)'}</strong></div>
                <div><span>随机种子 (seed)</span><strong>{modalParams.training.seed ?? '42 (默认)'}</strong></div>
                <div><span>优化总步数</span><strong>{digits.format(paramsJob.current_step)} / {digits.format(paramsJob.total_steps || 0)}</strong></div>
              </div>
            </div>

            <div className="training-param-section">
              <h3>中途验证出图与分布式容错</h3>
              <div className="training-kv-grid">
                <div><span>中途验证出图</span><strong>{modalParams.validation.enabled ? '已开启' : '已关闭'}</strong></div>
                <div><span>采样步数 / CFG</span><strong>{modalParams.validation.steps ?? '—'} steps / CFG {modalParams.validation.cfg_scale ?? '—'}</strong></div>
                <div>
                  <span>出图分辨率</span>
                  <strong>
                    {modalParams.validation.width && modalParams.validation.height
                      ? `${modalParams.validation.width} × ${modalParams.validation.height}`
                      : '—'}
                  </strong>
                </div>
                <div><span>ProcessGroup 超时</span><strong>{modalParams.runtime.pg_timeout_seconds ? `${modalParams.runtime.pg_timeout_seconds} s` : '—'}</strong></div>
                <div><span>停滞看门狗超时</span><strong>{modalParams.runtime.progress_stall_timeout_seconds ? `${modalParams.runtime.progress_stall_timeout_seconds} s` : '—'}</strong></div>
                <div><span>续训模式</span><strong>{modalParams.spec.resume_mode || 'none'}</strong></div>
              </div>
            </div>

            {modalLinkedLoras.length > 0 && (
              <div className="training-param-section">
                <h3>已发布的关联正式 LoRA（{modalLinkedLoras.length}）</h3>
                <div className="field-help">
                  {modalLinkedLoras.map((a) => `${a.name} (${a.version}) [${a.id}]`).join(' · ')}
                </div>
              </div>
            )}

            <details className="training-json-details">
              <summary>展开完整原始配置快照（JSON，已脱敏）</summary>
              <div style={{ marginTop: 8, display: 'flex', justifyContent: 'flex-end' }}>
                <button className="button secondary" type="button" onClick={() => copySpecJson(paramsJob)}>
                  <Copy size={14} aria-hidden="true" />{copiedSpec ? '已复制' : '复制 JSON'}
                </button>
              </div>
              <pre className="training-json-pre">{JSON.stringify(sanitizeSpecForDisplay(paramsJob.spec), null, 2)}</pre>
            </details>
          </div>
          <div className="dialog-actions">
            <button
              className="button secondary"
              type="button"
              disabled={!readyTrainCaches.length}
              title={readyTrainCaches.length ? '将此历史任务的全部超参填入新建训练弹窗' : '当前无就绪训练缓存'}
              onClick={() => cloneParamsToNewJob(paramsJob)}
            >
              <CopyPlus size={15} aria-hidden="true" />用此参数新建训练
            </button>
            <button className="button primary" type="button" onClick={() => setParamsJob(null)}>关闭</button>
          </div>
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
