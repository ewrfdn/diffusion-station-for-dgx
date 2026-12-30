import { t } from '../i18n'
import { Award, GitBranch, RotateCcw, Trash2 } from 'lucide-react'
import { formatBytes } from '../components'
import { canPublishJob, isResuming, jobDraft, type Checkpoint, type JobDetail, type JobForm } from './jobs'
import type { ModelProfile } from './types'
import { mossProfile } from './modelProfiles'
import SampleMatrix from './SampleMatrix'

interface OutputProps {
  detail: JobDetail
  canTrain?: boolean
  profile?: ModelProfile
  onPrune: () => void
  onPublish: (checkpoint: Checkpoint) => void
  onWarmStart: (checkpoint: Checkpoint) => void
  onDraftChange: (draft: Partial<JobForm>) => void
}

export default function JobOutputs({ detail, profile, canTrain = true, onPrune, onPublish, onDraftChange, onWarmStart }: OutputProps) {
  const resuming = isResuming(detail.job)
  const isDpo = detail.job.spec?.training?.objective === 'flow_dpo'
  const canPublish = canPublishJob(detail.job, profile)
  const moss = detail.job.model_profile_id === mossProfile
  const canWarmStart = canTrain && (isDpo || detail.job.model_profile_id === 'qwen_image_21' || moss)
    && (detail.job.status === 'failed' || detail.job.status === 'cancelled')
    && detail.job.last_published_step == null && !detail.checkpoints.some(c => c.published_once)
  return (
    <>
      <section className="panel job-output">
        <header className="panel-heading">
          <h3>Checkpoint</h3>
          {detail.checkpoints.some((c) => !c.is_pruned && !c.published_once) && (
            <button className="button secondary row-retry" onClick={onPrune}>
              <Trash2 size={15} />{t('清理临时权重')}
            </button>
          )}
        </header>
        {!canPublish && <p className="field-help">{moss
          ? t('可在验证任务中直接选择原生 Checkpoint。暂不支持发布到 ComfyUI。')
          : t('当前插件或原任务的权重格式不支持发布。')}</p>}
        {canWarmStart && !isDpo && <p className="field-help">{t('仅权重热启动会从选中的 Checkpoint 重新训练，重置步数、优化器和学习率调度器。')}</p>}
        {detail.checkpoints?.length ? (
          <div className="table-scroll">
            <table className="task-table">
              <thead>
                <tr>
                  <th>Step</th>
                  <th>Epoch</th>
                  <th>Loss (EMA)</th>
                  <th>{t('体积')}</th>
                  <th>{t('状态')}</th>
                  <th style={{ textAlign: 'right' }}>{t('操作')}</th>
                </tr>
              </thead>
              <tbody>
                {detail.checkpoints.map((c) => (
                  <tr key={c.id}>
                    <td><strong>Step {c.step}</strong></td>
                    <td>{Number(c.epoch).toFixed(2)}</td>
                    <td>{c.loss != null ? Number(c.loss).toFixed(4) : '—'}</td>
                    <td>{formatBytes(c.file_size_bytes)}</td>
                    <td>
                      {c.published_once ? <span className="status status-succeeded">{t('已发布')}</span> : null}
                      {c.is_pruned || c.is_final ? <span className="field-help"> {c.is_pruned ? t('已清理') : t('最终步')}</span>
                        : !c.published_once && t('可用')}
                    </td>
                    <td>
                      <div className="row-actions">
                        {!c.is_pruned && (
                          <>
                            {canWarmStart && (
                              <button className="button secondary row-retry" type="button" onClick={() => onWarmStart(c)}>
                                <RotateCcw size={14} aria-hidden="true" />{t('仅权重热启动')}
                              </button>
                            )}
                            {canTrain && <button
                              className="button secondary row-retry"
                              type="button"
                              onClick={() => onDraftChange(jobDraft(detail.job, c))}
                            >
                              <GitBranch size={14} aria-hidden="true" />{isDpo ? t('新建 SFT 子任务') : t('新建子任务')}
                            </button>}
                            {canPublish && <button
                              className="button primary row-retry"
                              type="button"
                              disabled={!!c.published_once || resuming}
                              title={c.published_once ? t('每个 Checkpoint 只能发布一次。') : resuming ? t('原地续训结束后可发布。') : undefined}
                              onClick={() => onPublish(c)}
                            >
                              <Award size={14} aria-hidden="true" />{t('发布 LoRA')}
                            </button>}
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
          <p className="field-help">{t('暂无 Checkpoint')}</p>
        )}
      </section>

      <SampleMatrix
        key={detail.job.id}
        samples={detail.samples}
        rgba={detail.job.model_profile_id === 'qwen_image_21'}
        fromCheckpoint={!!detail.job.init_checkpoint_id}
      />
    </>
  )
}
