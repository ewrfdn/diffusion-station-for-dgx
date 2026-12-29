import { t } from '../i18n'
import { useEffect, useRef } from 'react'
import { LoaderCircle, SlidersHorizontal, Trash2, Workflow } from 'lucide-react'
import { digits, formatDate, StatePanel } from '../components'
import { isActive, jobObjective, objectiveLabels, type TrainJob } from './jobs'

const states = {
  get running() { return t('训练中') },
  get queued() { return t('排队中') },
  get succeeded() { return t('已完成') },
  get cancelled() { return t('已停止') },
  get failed() { return t('失败') },
}

const stages: Record<string, string> = {
  get T_PREFLIGHT() { return t('预检中') },
  get T_SYNC_ASSETS() { return t('同步中') },
  get T_PUBLISHING() { return t('发布中') },
}

function trainingDuration(seconds?: number | null) {
  if (seconds == null || !Number.isFinite(seconds) || seconds <= 0) return '—'
  if (seconds < 1) return t('不足 1 秒')
  const total = Math.round(seconds)
  return [Math.floor(total / 3600), Math.floor(total / 60) % 60, total % 60]
    .map(value => String(value).padStart(2, '0')).join(':')
}

function averageStepTime(seconds?: number | null) {
  if (seconds == null || !Number.isFinite(seconds) || seconds <= 0) return '—'
  return t('平均 {0} 秒/步', seconds < 0.01 ? '<0.01' : seconds.toFixed(2))
}

interface JobTableProps {
  jobs: TrainJob[]
  total: number
  loading: boolean
  moreError: boolean
  onLoadMore: () => void
  selectedId?: string
  deletingId: string
  hasCache: boolean
  onSelect: (id: string) => void
  onInspect: (job: TrainJob) => void
  onDelete: (job: TrainJob) => void
}

export default function JobTable({
  jobs, total, loading, moreError, onLoadMore, selectedId, deletingId, hasCache, onSelect, onInspect, onDelete,
}: JobTableProps) {
  const scroller = useRef<HTMLDivElement>(null)
  const next = useRef<HTMLButtonElement>(null)
  const hasMore = jobs.length < total
  const firstId = jobs[0]?.id
  useEffect(() => {
    if (selectedId === firstId && scroller.current) scroller.current.scrollTop = 0
  }, [firstId, selectedId])
  useEffect(() => {
    if (!hasMore || loading || moreError || !next.current || typeof IntersectionObserver === 'undefined') return
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) onLoadMore()
    }, { root: scroller.current, rootMargin: '0px 0px 110px' })
    observer.observe(next.current)
    return () => observer.disconnect()
  }, [hasMore, loading, moreError, jobs.length, onLoadMore])

  if (!jobs.length) return (
    <section className="panel">
      <StatePanel icon={Workflow} title={t('暂无训练任务')}>
        {!hasCache && <a className="text-link" href="#/training-data">{t('前往训练数据集创建缓存')}</a>}
      </StatePanel>
    </section>
  )

  const timingInfo = t('按有耗时记录的训练步统计总时长和平均耗时，不含保存、验证和暂停时间。')
  return (
    <section className="panel job-list" aria-label={t('训练任务')}>
      <div ref={scroller} className="table-scroll">
        <table className="task-table jobs">
          <thead>
            <tr>
              <th>{t('实验名称')}</th>
              <th className="job-status">{t('状态')}</th>
              <th className="job-progress">{t('训练进度')}</th>
              <th className="job-step-time" title={timingInfo}>{t('总训练时长')}</th>
              <th className="job-loss">{t('最新 Loss')}</th>
              <th className="job-cache">{t('训练缓存')}</th>
              <th className="job-date">{t('创建时间')}</th>
              <th className="job-actions">{t('操作')}</th>
            </tr>
          </thead>
          <tbody>
            {jobs.map((job) => {
              const selected = job.id === selectedId
              const protectedJob = job.last_published_step != null
              const percent = job.total_steps > 0 ? Math.min(100, job.current_step / job.total_steps * 100) : 0
              const status = (job.status === 'running' && stages[job.current_stage]) || states[job.status]
              return (
                <tr key={job.id} className={selected ? 'selected' : ''} onClick={() => onSelect(job.id)}>
                  <td className="job-name">
                    <button type="button" title={job.display_name} aria-pressed={selected}>
                      <strong>{job.display_name}</strong>
                      <code>{objectiveLabels[jobObjective(job.spec)]} · {job.id}</code>
                    </button>
                  </td>
                  <td className="job-status">
                    <span className={`status status-${job.status}`} title={job.current_stage}><i />{status}</span>
                  </td>
                  <td className="job-progress">
                    <div className="job-steps">
                      <span>{digits.format(job.current_step)} / {digits.format(job.total_steps)}</span>
                      <b>{Number(percent.toFixed(1))}%</b>
                    </div>
                    <div className={`step-track ${job.status}`}><span style={{ width: `${percent}%` }} /></div>
                  </td>
                  <td className="job-step-time" title={timingInfo}>
                    <span className="job-total" data-label={t('总训练时长')}>{trainingDuration(job.training_time_sec)}</span>
                    <small>{averageStepTime(job.avg_step_time_sec)}</small>
                  </td>
                  <td className="job-loss">{job.latest_loss?.toFixed(4) ?? '—'}</td>
                  <td className="job-cache" title={job.train_cache_id}><code>{job.train_cache_id}</code></td>
                  <td className="job-date"><time dateTime={job.created_at}>{formatDate(job.created_at)}</time></td>
                  <td className="job-actions" onClick={(event) => event.stopPropagation()}>
                    <div className="row-actions">
                      <button className="icon-button" type="button" title={t('查看参数')}
                        aria-label={t('查看 {0} 的训练参数', job.display_name)} onClick={() => onInspect(job)}>
                        <SlidersHorizontal size={16} />
                      </button>
                      <button className="icon-button danger-icon" type="button"
                        disabled={protectedJob || isActive(job) || !!deletingId}
                        title={protectedJob ? t('任务包含已发布的 Checkpoint，无法删除。') : isActive(job) ? t('请先停止训练') : t('删除任务和关联 LoRA')}
                        aria-label={t('删除训练任务 {0}', job.display_name)} onClick={() => onDelete(job)}>
                        {deletingId === job.id ? <LoaderCircle size={16} className="spin" /> : <Trash2 size={16} />}
                      </button>
                    </div>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
        {hasMore && (
          <button ref={next} className="job-load-more" type="button" disabled={loading} onClick={onLoadMore}>
            {loading && <LoaderCircle size={14} className="spin" aria-hidden="true" />}
            {loading ? t('加载中…') : moreError ? t('加载失败，点击重试') : t('加载更多训练任务')}
            <span>{digits.format(jobs.length)} / {digits.format(total)}</span>
          </button>
        )}
      </div>
    </section>
  )
}
