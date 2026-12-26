import { useEffect, useMemo, useState } from 'react'
import { Clock3 } from 'lucide-react'
import { formatDate, t } from '../i18n'
import type { JobDetail } from './jobs'
import { estimateTrainingFinish } from './trainingTiming'

function remaining(ms: number) {
  if (ms < 60_000) return t('剩余不足 1 分钟')
  const minutes = Math.round(ms / 60_000)
  return minutes < 60
    ? t('约剩 {0} 分钟', minutes)
    : t('约剩 {0} 小时 {1} 分', Math.floor(minutes / 60), minutes % 60)
}

export default function TrainingFinish({ job, metrics }: Pick<JobDetail, 'job' | 'metrics'>) {
  const estimate = useMemo(() => estimateTrainingFinish(job, metrics), [job, metrics])
  const [now, setNow] = useState(Date.now)
  const running = job.status === 'running'
  useEffect(() => {
    if (!running) return
    const timer = window.setInterval(() => setNow(Date.now()), 5_000)
    return () => window.clearInterval(timer)
  }, [running])

  if (job.status === 'succeeded' && job.finished_at && Number.isFinite(Date.parse(job.finished_at))) {
    return <div className="job-timing">
      <span><Clock3 size={15} />{t('完成于')} <time dateTime={job.finished_at}>{formatDate(job.finished_at)}</time></span>
    </div>
  }
  if (!running) return null
  const finishing = job.current_stage === 'T_PUBLISHING' || (job.total_steps > 0 && job.current_step >= job.total_steps)
  if (!estimate || now >= estimate.finish || now > estimate.staleAfter) {
    const text = finishing ? t('训练收尾中…') : estimate ? t('等待新的训练数据') : t('估算中…')
    return <div className="job-timing"><span><Clock3 size={15} />{text}</span></div>
  }
  const date = new Date(estimate.finish).toISOString()
  const missing = estimate.missingValidation && estimate.missingSave ? t('暂未计入保存和验证')
    : estimate.missingValidation ? t('暂未计入验证') : estimate.missingSave ? t('暂未计入保存') : null
  return (
    <div className="job-timing" title={t('最近 {0} 步的中位耗时为 {1} 秒。根据已观测到的保存和验证耗时修正预估。',
      estimate.sampleCount, estimate.stepSeconds.toFixed(2))}>
      <span><Clock3 size={15} />{t('预计完成')} <time dateTime={date}>{formatDate(date)}</time></span>
      <span>{remaining(estimate.finish - now)}</span>
      {missing && <span>{missing}</span>}
    </div>
  )
}
