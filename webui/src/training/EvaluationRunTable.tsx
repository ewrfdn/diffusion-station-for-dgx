import { useEffect, useState } from 'react'
import { Filter, Layers, LoaderCircle, Maximize2, Pause, Play, RotateCcw, Square, Trash2 } from 'lucide-react'
import { formatDate, Status } from '../components'
import { serviceError, t } from '../i18n'
import { evaluationTiming } from './evaluationTiming'
import { requiresImageProbe } from './modelProfiles'
import {
  canRetryRun, isDeletedAsset, isUnfinishedRun, maxWeights, runTitle, type EvaluationAction, type EvaluationRun,
} from './evaluations'

function RunState({ run }: { run: EvaluationRun }) {
  if (run.status === 'partial') return <span className="status status-paused"><i />{t('部分成功')}</span>
  if (run.status === 'queued' && run.stage === 'waiting_cache') {
    return <span className="status status-running"><i />{t('等待缓存')}</span>
  }
  return <Status status={run.status} />
}

function RunTiming({ run, inline = false }: { run: EvaluationRun; inline?: boolean }) {
  const [now, setNow] = useState(Date.now)
  useEffect(() => {
    if ((run.status !== 'running' && run.status !== 'pausing') || !run.started_at || run.finished_at) return
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [run.status, run.started_at, run.finished_at])

  const { duration, speed, perImage } = evaluationTiming(run, now)
  if (inline) return (
    <>
      <span>{t('运行时长')} {duration}</span>
      <span>{speed}</span>
    </>
  )
  return (
    <>
      <td className="eval-runtime" data-label={t('运行时长')} title={t('从本次运行开始计时，不含暂停、排队和等待缓存的时间。')}>
        <span>{duration}</span>
      </td>
      <td className="eval-rate" data-label={t('平均生成速度')}
        title={run.retry_count && run.attempt_generated != null ? t('本次重试已生成 {0} 张', run.attempt_generated) :
          t('按本次运行成功生成的图片数和运行时长计算。')}>
        <span>{speed}</span>
        {perImage && <small>{perImage}</small>}
      </td>
    </>
  )
}

export function PreviewStats({ run }: { run: EvaluationRun }) {
  return (
    <span className="eval-preview-stats">
      <RunState run={run} />
      <span>{run.generated} / {run.total}</span>
      <RunTiming run={run} inline />
    </span>
  )
}

interface Props {
  runs: EvaluationRun[]
  selectedIds: string[]
  busy: { id: string; action: EvaluationAction } | null
  onToggle: (id: string) => void
  onView: (id: string) => void
  onFilter?: (source: EvaluationRun['asset_snapshot']) => void
  onChangeRun: (run: EvaluationRun, action: EvaluationAction) => void
}

export default function EvaluationRunTable({ runs, selectedIds, busy, onToggle, onView, onFilter, onChangeRun }: Props) {
  return (
    <table className="eval-table" aria-label={t('验证任务')}>
      <thead>
        <tr>
          <th scope="col" className="eval-pick"><span className="sr-only">{t('对比')}</span></th>
          <th scope="col">{t('模型 / 批次')}</th>
          <th scope="col" className="eval-state">{t('状态')}</th>
          <th scope="col" className="eval-progress">{t('生成进度')}</th>
          <th scope="col" className="eval-runtime" title={t('从本次运行开始计时，不含暂停、排队和等待缓存的时间。')}>{t('运行时长')}</th>
          <th scope="col" className="eval-rate" title={t('按本次运行成功生成的图片数和运行时长计算。')}>{t('平均生成速度')}</th>
          <th scope="col" className="eval-created">{t('创建时间')}</th>
          <th scope="col" className="eval-actions">{t('操作')}</th>
        </tr>
      </thead>
      <tbody>
        {runs.map((run) => {
          const included = selectedIds.includes(run.id)
          const atLimit = !included && selectedIds.length >= maxWeights
          const unfinished = isUnfinishedRun(run)
          const pending = busy?.id === run.id ? busy.action : null
          const pausing = run.status === 'pausing' || pending === 'pause'
          const paused = run.status === 'paused'
          const grouped = run.type === 'batch'
          const baseOnly = run.asset_snapshot.source_type === 'base'
          const action = unfinished ? t('停止') : grouped ? t('删除整组') : t('删除')
          const created = formatDate(run.created_at)
          const progress = run.total > 0 ? Math.floor(100 * run.generated / run.total) : 0
          return (
            <tr key={run.id} data-status={run.status} className={included ? 'selected' : undefined}>
              <td className="eval-pick">
                {grouped ? <Layers className="eval-group-icon" size={17} aria-label={t('DPO 素材组')} /> : (
                  <input type="checkbox" checked={included} disabled={atLimit} onChange={() => onToggle(run.id)}
                    title={atLimit ? t('最多对比 {0} 个批次', maxWeights) : t('加入或移出对比')}
                    aria-label={t('对比批次 {0}', run.id)} />
                )}
              </td>
              <th className="eval-source" scope="row">
                <button type="button" className="eval-job-name" title={runTitle(run) + ' · ' + run.id}
                  aria-haspopup="dialog" onClick={() => onView(run.id)}>
                  <strong>
                    <span>{run.asset_snapshot.name}</span>
                    <span>{baseOnly ? t('仅基模') : run.asset_snapshot.version}{isDeletedAsset(run) && t('（已删除）')}</span>
                  </strong>
                  <span title={run.set_name}>{grouped && <b>DPO ×{run.runtime.images_per_prompt} · </b>}
                    {baseOnly ? run.asset_snapshot.base_model_id : `${t('权重')} ${run.lora_weight}`} · {run.set_name}</span>
                </button>
                <time dateTime={run.created_at}>{created}</time>
                {run.error_detail && <p className="precache-error">{serviceError(run.error_detail)}</p>}
              </th>
              <td className="eval-state">
                {pausing ? <Status status="pausing" /> : <RunState run={run} />}
                {run.retry_count > 0 && <small>{t('第 {0} 次重试', run.retry_count)}</small>}
              </td>
              <td className="eval-progress" data-label={t('生成进度')}>
                <div><span>{run.generated} / {run.total}</span><small>{progress}%</small></div>
                <progress value={run.generated} max={run.total || 1} aria-label={t('已生成')} />
              </td>
              <RunTiming key={run.started_at} run={run} />
              <td className="eval-created"><time dateTime={run.created_at}>{created}</time></td>
              <td className="eval-actions">
                <div className="row-actions">
                  <button type="button" className="button secondary eval-view-button" onClick={() => onView(run.id)}
                    aria-label={t('查看任务 {0}', run.id)} aria-haspopup="dialog">
                    <Maximize2 size={14} />{t('查看')}
                  </button>
                  {onFilter && <button type="button" className="icon-button"
                    title={baseOnly ? t('仅查看此基模的独立评测') : t('仅查看此 LoRA 的评测')}
                    aria-label={baseOnly ? t('仅查看此基模的独立评测') : t('按 LoRA 筛选')}
                    onClick={() => onFilter(run.asset_snapshot)}><Filter size={15} /></button>}
                  {unfinished && (
                    <button className="icon-button eval-pause" type="button" disabled={!!busy || pausing}
                      title={pausing ? t('暂停中') : paused ? t('继续生成未完成的图片') : t('暂停并保留已生成的图片')}
                      aria-label={t('{0}批次 {1}', paused ? t('继续') : t('暂停'), run.id)}
                      onClick={() => onChangeRun(run, paused ? 'resume' : 'pause')}>
                      {pausing || pending === 'resume' ? <LoaderCircle className="spin" size={16} /> :
                        paused ? <Play size={16} /> : <Pause size={16} />}
                    </button>
                  )}
                  {canRetryRun(run) && (
                    <button className="icon-button" type="button" disabled={!!busy}
                      title={t('重试未生成的 {0} 张图片，保留已有图片和评价。', run.total - run.generated) +
                        (requiresImageProbe(run.runtime?.model_profile_id) ? ' ' + t('沿用原镜像、种子和采样参数。') : '')}
                      aria-label={t('重试未完成项')} onClick={() => onChangeRun(run, 'retry')}>
                      {pending === 'retry' ? <LoaderCircle className="spin" size={15} /> : <RotateCcw size={15} />}
                    </button>
                  )}
                  <button className="icon-button danger-icon" type="button" disabled={!!busy || pausing}
                    onClick={() => onChangeRun(run, unfinished ? 'cancel' : 'delete')} title={action}
                    aria-haspopup={grouped && !unfinished ? 'dialog' : undefined}
                    aria-label={grouped && !unfinished ? t('删除整组素材 {0}', run.id) : t('{0}批次 {1}', action, run.id)}>
                    {pending === 'cancel' || pending === 'delete' ? <LoaderCircle className="spin" size={15} /> :
                      unfinished ? <Square size={15} /> : <Trash2 size={15} />}
                  </button>
                </div>
              </td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}
