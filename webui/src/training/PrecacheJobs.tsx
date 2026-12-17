import { serviceError, t } from '../i18n'
import { LoaderCircle, Pause, Play } from 'lucide-react'
import { digits, Status } from '../components'
import type { PrecacheJob } from './types'

const stages: Record<string, string> = {
  get P_QUEUED() { return t('等待调度') },
  get P_PREFLIGHT() { return t('预检') },
  get P_SYNC() { return t('同步数据') },
  get P_CHECKING() { return t('核对已有缓存') },
  get P_ENCODING() { return t('图片编码') },
  get P_VAL_ENCODING() { return t('验证词编码') },
  get P_VERIFYING() { return t('校验完整性') },
  get P_MERGING() { return t('合并分片') },
  get P_READY() { return t('缓存就绪') },
}

export function isActivePrecache(job: PrecacheJob) {
  return job.status === 'queued' || job.status === 'running' || job.status === 'pausing'
}

function priority(job: PrecacheJob) {
  if (isActivePrecache(job)) return 0
  if (job.can_resume || job.status === 'paused') return 1
  return 2
}

function formatRemaining(seconds: number) {
  const s = Math.ceil(seconds)
  if (s < 60) return t('{0} 秒', s)
  if (s < 3600) return t('{0} 分 {1} 秒', Math.floor(s / 60), s % 60)
  return t('{0} 小时 {1} 分', Math.floor(s / 3600), Math.floor(s / 60) % 60)
}

function Progress({ job }: { job: PrecacheJob }) {
  const { total_count: total, processed_count: done, samples_per_sec: speed, eta_seconds: eta } = job
  if (job.status === 'running' && job.current_stage === 'P_CHECKING') {
    // These counts are from the previous attempt until the disk scan finishes.
    return <>{done ? t('上次记录 {0} 张', digits.format(done)) : t('正在扫描')}{total > 0 && t('，共 {0} 张', digits.format(total))}</>
  }
  // Interrupted jobs from older agents have no counters until the first scan.
  if (!done && job.can_resume) return <>{t('继续后核验已有缓存')}{total > 0 && t('（共 {0} 张）', digits.format(total))}</>
  if (!total) return <>—</>
  const percent = done >= total ? 100 : Math.min(99.9, Number((100 * done / total).toFixed(1)))
  const encoding = job.status === 'running' && job.current_stage === 'P_ENCODING' && done < total
  return (
    <>
      <div className="job-steps">
        <span>{digits.format(done)} / {digits.format(total)}</span>
        <b>{percent}%</b>
      </div>
      <div className={`step-track ${job.status}`} role="progressbar" aria-label={t('{0} 编码进度', job.feature_cache_id)}
        aria-valuemin={0} aria-valuemax={total} aria-valuenow={done}>
        <span style={{ width: `${percent}%` }} />
      </div>
      {encoding && (
        <div className="precache-speed">
          {speed != null && speed > 0 && <span>{t('{0} 张/秒', speed.toFixed(2))}</span>}
          <span>{eta != null && eta > 0 ? t('预计剩余 {0}', formatRemaining(eta)) : t('估算中…')}</span>
        </div>
      )}
    </>
  )
}

interface PrecacheJobsProps {
  jobs: PrecacheJob[]
  sourceName?: (job: PrecacheJob) => string
  busyId: string
  deletingCacheId: string
  onControl: (job: PrecacheJob, action: 'pause' | 'resume') => void
}

export default function PrecacheJobs({ jobs, sourceName, busyId, deletingCacheId, onControl }: PrecacheJobsProps) {
  if (!jobs.length) return (
    <section className="panel precache-list">
      <div className="panel-heading">
        <h2>{t('缓存构建记录')}</h2>
        <span className="field-help">{t('暂无构建记录')}</span>
      </div>
    </section>
  )
  const visible = jobs.filter((job, index) => index < 12 || priority(job) < 2)
    .sort((a, b) => priority(a) - priority(b))
  const hasControls = visible.some((job) => job.can_pause || job.can_resume || job.status === 'pausing')
  return (
    <section className="panel precache-list">
      <div className="panel-heading">
        <h2>{t('缓存构建记录')}</h2>
        {hasControls && (
          <p className="field-help">{t('暂停会保留进度。中断后点击「继续」，只补齐缺失或损坏的缓存。')}</p>
        )}
      </div>
      <div className="table-scroll">
        <table className="task-table">
          <thead>
            <tr>
              <th>{t('目标缓存 / 任务 ID')}</th>
              <th>{t('状态')}</th>
              <th>{t('阶段 / 节点')}</th>
              <th>{t('编码进度')}</th>
              {hasControls && <th className="precache-action">{t('操作')}</th>}
            </tr>
          </thead>
          <tbody>
            {visible.map((job) => {
              const source = sourceName?.(job)
              const action = job.can_pause ? 'pause' : job.can_resume ? 'resume' : null
              const label = action === 'pause' ? t('暂停') : t('继续')
              const Icon = action === 'pause' ? Pause : Play
              return (
                <tr key={job.id}>
                  <td className="precache-name">
                    <strong className="training-ink">{job.feature_cache_id}</strong>
                    {source && <span className="cache-source" title={source}>{source}</span>}
                    <code>{job.id}</code>
                    {job.error_detail && <div className="precache-error">{serviceError(job.error_detail)}</div>}
                  </td>
                  <td><Status status={job.status} /></td>
                  <td className="precache-stage">
                    <span title={job.current_stage}>
                      {job.status === 'running' && ['P_CHECKING', 'P_VERIFYING'].includes(job.current_stage) && (
                        <LoaderCircle className="spin" size={13} aria-hidden="true" />
                      )}
                      {stages[job.current_stage] ?? job.current_stage}
                    </span>
                    <code>{job.target_nodes.join(', ')}</code>
                  </td>
                  <td className="precache-progress"><Progress job={job} /></td>
                  {hasControls && (
                    <td className="precache-action">
                      {action && (
                        <button type="button" className={`button ${action === 'pause' ? 'secondary' : 'primary'}`}
                          aria-label={t('{0}构建 {1}', label, job.feature_cache_id)}
                          disabled={!!busyId || deletingCacheId === job.feature_cache_id}
                          onClick={() => onControl(job, action)}>
                          {busyId === job.id ? <LoaderCircle className="spin" size={15} /> : <Icon size={15} />}
                          {label}
                        </button>
                      )}
                    </td>
                  )}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
