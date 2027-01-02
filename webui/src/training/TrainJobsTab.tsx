import { serviceError, t } from '../i18n'
import { useEffect, useState } from 'react'
import { Activity, LoaderCircle, RotateCcw, SlidersHorizontal, Square, X } from 'lucide-react'
import { describeError, request } from '../api'
import { digits, formatBytes, Notice, useConfirm } from '../components'
import CreateJobDialog from './CreateJobDialog'
import JobTable from './JobTable'
import JobParamsDialog from './JobParamsDialog'
import DpoMetrics from './DpoMetrics'
import JobOutputs from './JobOutputs'
import LossChart from './LossChart'
import TrainingFinish from './TrainingFinish'
import PublishDialog from './PublishDialog'
import { availableTrainCaches, cachesForObjective, extractJobParams, formatLearningRate, isActive, jobDraft, jobObjective, reportedBatch, resumeWouldOverwrite } from './jobs'
import type { Checkpoint, JobDeletion, JobDetail, JobForm, TrainJob } from './jobs'
import type { TrainingTabProps } from './types'

interface JobsProps extends TrainingTabProps<'cluster' | 'caches' | 'datasets' | 'plugins' | 'loraAssets' | 'valPromptSets' | 'images'> {
  trainJobs: TrainJob[]
  jobTotal: number
  loading: boolean
  moreError: boolean
  onLoadMore: () => void
  draft: Partial<JobForm> | null
  onDraftChange: (draft: Partial<JobForm> | null) => void
}

function withPublishedCheckpoints(detail: JobDetail, publishedIds: Set<string>) {
  let last = detail.job.last_published_step
  const checkpoints = detail.checkpoints.map((c) => {
    if (!c.published_once && !publishedIds.has(c.id)) return c
    if (last == null || last < c.step) last = c.step
    return c.published_once ? c : { ...c, published_once: 1 as const }
  })
  return { ...detail, checkpoints, job: { ...detail.job, last_published_step: last } }
}

function Monitor({ detail, onInspect }: { detail: JobDetail; onInspect: () => void }) {
  const p = extractJobParams(detail.job)
  const plan = p.isDpo ? null : reportedBatch(detail.batch_plan)
  const accumulation = plan?.accumulation ?? p.gradAccum
  return (
    <div className="monitor">
      <LossChart metrics={detail.metrics} />
      <section className="param-summary">
        <header className="monitor-title">
          <h3>{t('训练参数')}</h3>
          <button type="button" className="text-link button-reset" onClick={onInspect}>
            <SlidersHorizontal size={15} />{t('查看全部')}
          </button>
        </header>
        <dl>
          <div><dt>LoRA Rank / α</dt><dd>{p.rank ?? '—'} / {p.alpha ?? '—'}</dd></div>
          <div><dt>{t('学习率')}</dt><dd>{formatLearningRate(p.training.learning_rate)}</dd></div>
          <div><dt>{t('调度器')}</dt><dd>{p.training.lr_scheduler ?? '—'}</dd></div>
          <div><dt>Epochs</dt><dd>{p.training.epochs ?? '—'}</dd></div>
          <div><dt>{p.isDpo ? t('每步偏好对数') : plan ? t('有效批量') : t('设定批量')}</dt><dd title={p.isDpo
            ? t('每机 {0} 对 × {1} 台 × 累积 {2} 次', p.microBatch, p.nodes.length, p.gradAccum)
            : t('每机 {0} 张 × {1} 台 × 累积 {2} 次', p.microBatch, p.nodes.length, accumulation)}>
            {p.microBatch} × {p.nodes.length} × {accumulation} = {plan?.effective ?? p.globalBatch}
          </dd></div>
          {plan && <div><dt>{t('每轮使用 / 舍弃')}</dt><dd>{digits.format(plan.used)} / {digits.format(plan.dropped)}</dd></div>}
          <div><dt>{t('训练节点')}</dt><dd>{p.nodes.join(', ')}</dd></div>
        </dl>
      </section>
      {p.isDpo && <DpoMetrics metrics={detail.metrics} />}
    </div>
  )
}

export default function TrainJobsTab({
  trainJobs, jobTotal, loading, moreError, onLoadMore, cluster, caches, datasets,
  valPromptSets, plugins, images, loraAssets, onRefresh, draft, onDraftChange,
}: JobsProps) {
  const { confirmAction, confirmDialog } = useConfirm()
  const [error, setError] = useState('')
  const [infoMessage, setInfoMessage] = useState('')
  const [deletingJobId, setDeletingJobId] = useState('')
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null)
  const [response, setResponse] = useState<JobDetail | null>(null)
  const [detailError, setDetailError] = useState('')
  const [paramsJob, setParamsJob] = useState<TrainJob | null>(null)
  const [publishTarget, setPublishTarget] = useState<{ job: TrainJob; checkpoint: Checkpoint } | null>(null)
  const [recentPublications, setRecentPublications] = useState<Set<string>>(() => new Set())
  const readyTrainCaches = availableTrainCaches(caches, plugins.models)
  const selected = trainJobs.find((j) => j.id === selectedJobId) ?? trainJobs[0]
  // A list or detail request issued before publication can still be in flight.
  const publishedIds = new Set(recentPublications)
  for (const asset of loraAssets) {
    if (asset.source_checkpoint_id) publishedIds.add(asset.source_checkpoint_id)
  }
  const detail = response && response.job.id === selected?.id ? withPublishedCheckpoints(response, publishedIds) : null
  const jobs = trainJobs.map((job) => job.id === detail?.job.id && detail.job.last_published_step != null
    ? { ...job, last_published_step: detail.job.last_published_step }
    : job)
  const resumeBlocked = detail && resumeWouldOverwrite(detail.job)
  const profileId = detail?.job.model_profile_id
  const profile = plugins.models.find(p => p.id === profileId)
  const canTrain = !profileId || profileId === 'minimax_h3_image' || !!profile?.capabilities?.tasks.includes('train_dit')

  useEffect(() => {
    if (!infoMessage) return
    const timer = window.setTimeout(() => setInfoMessage(''), 5000)
    return () => window.clearTimeout(timer)
  }, [infoMessage])

  useEffect(() => {
    if (!selected) return
    const controller = new AbortController()
    setDetailError('')
    request<JobDetail>(`/training/jobs/${encodeURIComponent(selected.id)}`, { signal: controller.signal })
      .then((result) => {
        if (!controller.signal.aborted) setResponse(result)
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setDetailError(describeError(failure, t('读取训练详情失败')))
      })
    return () => controller.abort()
  }, [selected])

  function cloneParamsToNewJob(job: TrainJob) {
    setParamsJob(null)
    onDraftChange(jobDraft(job))
  }

  async function deleteTrainJob(job: TrainJob) {
    if (job.last_published_step != null) return
    const linkedLoras = loraAssets.filter((a) => a.source_job_id === job.id)
    const nodesText = (job.target_nodes || []).length ? job.target_nodes.join(', ') : 'spark-0'
    const loraHint = linkedLoras.length
      ? t('\n将同时级联删除 {0} 个关联的正式 LoRA 资产（含归档权重与 ComfyUI 链接）：\n', linkedLoras.length) +
        linkedLoras.map((a) => `  • ${a.name} (${a.version}) [${a.id}]`).join('\n')
      : t('\n当前无已发布的正式 LoRA 资产；将彻底删除本任务所有临时权重、快照、采样图与指标日志。')

    if (!await confirmAction({
      title: t('永久删除训练任务'),
      subject: `${job.display_name} · ${job.id}`,
      message: t('将级联清理节点（{0}）上的 jobs/{1} 目录（含全部 Checkpoint、续训快照、验证图与日志）。', nodesText, job.id) +
        t('{0}\n\n训练特征缓存、验证词缓存和独立评测结果将保留。', loraHint),
      confirmLabel: t('确认删除'),
      danger: true,
    })) return

    setDeletingJobId(job.id)
    setError('')
    setInfoMessage('')
    try {
      const res = await request<JobDeletion>(`/training/jobs/${encodeURIComponent(job.id)}`, { method: 'DELETE' })
      const loraCount = res.deleted_lora_assets.length
      setInfoMessage(t('已删除「{0}」{1}，释放 {2}', job.display_name, loraCount ? t('及 {0} 个 LoRA', loraCount) : '', formatBytes(res.total_freed_bytes)))
      const failedEntries = Object.entries(res.failed_nodes || {})
      if (failedEntries.length) {
        const failedDetail = failedEntries.map(([nid, reason]) => `${nid}: ${reason}`).join(t('；'))
        setError(t('任务记录与主节点已删除，但部分离线节点暂未清理本地残留目录（{0}）。', failedDetail))
      }
      if (paramsJob?.id === job.id) setParamsJob(null)
      if (selectedJobId === job.id) {
        const nextJob = trainJobs.find((item) => item.id !== job.id)
        setSelectedJobId(nextJob?.id || null)
        setResponse(null)
      }
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('删除训练任务 {0} 失败', job.id)))
    } finally {
      setDeletingJobId('')
    }
  }

  async function cancelJob(job: TrainJob) {
    if (!await confirmAction({
      title: job.status === 'queued' ? t('取消排队') : t('停止训练'),
      subject: `${job.display_name} · ${job.id}`,
      message: job.status === 'queued' ? t('确认将此训练任务移出队列？') : t('确认提前停止当前训练任务？'),
      confirmLabel: job.status === 'queued' ? t('移出队列') : t('确认停止'),
      danger: true,
    })) return
    setError('')
    try {
      await request(`/training/jobs/${encodeURIComponent(job.id)}/cancel`, { method: 'POST' })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('早停训练失败')))
    }
  }

  async function resumeJob(job: TrainJob, checkpoint?: Checkpoint) {
    if (checkpoint && !await confirmAction({
      title: t('仅权重热启动'),
      subject: `${job.display_name} · ${job.id}`,
      message: job.spec?.training?.objective === 'flow_dpo'
        ? t('从本任务 Step {0} 的策略权重重新开始？将保留原参考权重，重置优化器和步数，并覆盖本任务的旧进度。', checkpoint.step)
        : t('从 Step {0} 的权重重新开始？将覆盖本任务的旧进度，重置步数、优化器和学习率调度器。', checkpoint.step),
      confirmLabel: t('重新开始'),
      danger: true,
    })) return
    setError('')
    try {
      await request(`/training/jobs/${encodeURIComponent(job.id)}/resume`, {
        method: 'POST',
        body: checkpoint
          ? { resume_mode: 'weights_only', weights_fallback_checkpoint_id: checkpoint.id }
          : { resume_mode: 'exact_state' },
      })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('续训提交失败')))
    }
  }

  async function pruneUnselected(job: TrainJob) {
    if (!await confirmAction({
      title: t('清理临时权重'),
      subject: `${job.display_name} · ${job.id}`,
      message: t('确认清理本任务所有未发布为正式 LoRA 的临时 Checkpoint 文件以释放 NVMe？采样图和历史记录会保留。'),
      confirmLabel: t('确认清理'),
      danger: true,
    })) return
    setError('')
    try {
      await request(`/loras/jobs/${encodeURIComponent(job.id)}/checkpoints/prune`, {
        method: 'POST',
        body: { keep_checkpoint_ids: [] },
      })
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('清理临时 Checkpoint 失败')))
    }
  }

  return (
    <div className="training-stack">
      {confirmDialog}
      {error && <Notice>{error}</Notice>}
      {infoMessage && (
        <div className="training-info-banner" role="status">
          <span>{infoMessage}</span>
          <button className="icon-button" type="button" aria-label={t('关闭提示')} onClick={() => setInfoMessage('')}>
            <X size={15} aria-hidden="true" />
          </button>
        </div>
      )}
      <JobTable jobs={jobs} selectedId={selected?.id} hasCache={!!readyTrainCaches.length}
        total={jobTotal} loading={loading} moreError={moreError} onLoadMore={onLoadMore}
        deletingId={deletingJobId} onSelect={setSelectedJobId} onInspect={(job) => {
          setSelectedJobId(job.id)
          setParamsJob(job)
        }} onDelete={deleteTrainJob} />

      {detailError && <Notice>{detailError}</Notice>}
      {selected && !detail && !detailError && <div className="inline-loading" role="status"><LoaderCircle className="spin" size={18} />{t('加载中…')}</div>}
      {detail && (
        <>
          <section className="panel job-detail">
            <header className="panel-heading">
              <h2 title={detail.job.display_name}><Activity size={19} /><span>{detail.job.display_name}</span></h2>
              <TrainingFinish key={detail.job.id} job={detail.job} metrics={detail.metrics} />
              {isActive(detail.job) && (
                <button className="button secondary stop-button" type="button" onClick={() => cancelJob(detail.job)}>
                  <Square size={13} fill="currentColor" />{detail.job.status === 'queued' ? t('取消排队') : t('停止训练')}
                </button>
              )}
              {(detail.job.status === 'failed' || detail.job.status === 'cancelled') && detail.job.latest_resume_step != null && (
                <button className="button secondary" type="button" disabled={!!resumeBlocked || !canTrain}
                  title={t('精确续训从原快照恢复权重、优化器、调度器、步数和随机状态。')}
                  onClick={() => resumeJob(detail.job)}>
                  <RotateCcw size={15} />{t('精确续训 (Step {0})', detail.job.latest_resume_step)}
                </button>
              )}
            </header>
            {!canTrain && <Notice>{t('当前模型不可用于所选任务，请检查模型插件和训练端版本。')}</Notice>}
            {resumeBlocked && (detail.job.status === 'failed' || detail.job.status === 'cancelled') && (
              <Notice>{t('续训会覆盖已发布的 Step {0}。请从下方 Checkpoint 新建子任务。', detail.job.last_published_step)}</Notice>
            )}
            {detail.job.status === 'failed' && detail.job.error_detail && <Notice>{detail.job.error_code} {serviceError(detail.job.error_detail)}</Notice>}
            <Monitor key={detail.job.id} detail={detail} onInspect={() => setParamsJob(detail.job)} />
          </section>
          <JobOutputs detail={detail} profile={profile} canTrain={canTrain} onPrune={() => pruneUnselected(detail.job)}
            onWarmStart={(checkpoint) => resumeJob(detail.job, checkpoint)}
            onPublish={(checkpoint) => setPublishTarget({ job: detail.job, checkpoint })} onDraftChange={onDraftChange} />
        </>
      )}
      {draft && (
        <CreateJobDialog draft={draft} cluster={cluster} images={images} caches={caches} datasets={datasets} valPromptSets={valPromptSets} plugins={plugins} onClose={() => onDraftChange(null)}
          onCreated={(id) => {
            onDraftChange(null)
            setSelectedJobId(id)
            onRefresh()
          }} />
      )}
      {paramsJob && (
        <JobParamsDialog job={paramsJob} loraAssets={loraAssets} onClose={() => setParamsJob(null)}
          batchPlan={detail?.job.id === paramsJob.id ? detail.batch_plan : null}
          canClone={!!cachesForObjective(readyTrainCaches, jobObjective(paramsJob.spec), datasets).length}
          onClone={() => cloneParamsToNewJob(paramsJob)} />
      )}
      {publishTarget && <PublishDialog
        profile={plugins.models.find(p => p.id === publishTarget.job.model_profile_id)}
        job={detail?.job.id === publishTarget.job.id ? detail.job : publishTarget.job}
        checkpoint={detail?.checkpoints.find((c) => c.id === publishTarget.checkpoint.id) ?? publishTarget.checkpoint}
        onClose={() => setPublishTarget(null)}
        onRefresh={onRefresh}
        onPublished={() => {
          setRecentPublications((prev) => new Set(prev).add(publishTarget.checkpoint.id))
          setInfoMessage(t('Step {0} 的 LoRA 已发布。', publishTarget.checkpoint.step))
          setPublishTarget(null)
          onRefresh()
        }}
      />}
    </div>
  )
}
