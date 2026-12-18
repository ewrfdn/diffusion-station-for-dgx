import { t } from '../i18n'
import { Award, GitBranch, Trash2 } from 'lucide-react'
import { formatBytes } from '../components'
import { isResuming, type Checkpoint, type JobDetail, type JobForm } from './jobs'
import SampleMatrix from './SampleMatrix'

interface OutputProps {
  detail: JobDetail
  onPrune: () => void
  onPublish: (checkpoint: Checkpoint) => void
  onDraftChange: (draft: Partial<JobForm>) => void
}

export default function JobOutputs({ detail, onPrune, onPublish, onDraftChange }: OutputProps) {
  const resuming = isResuming(detail.job)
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
                            <button
                              className="button secondary row-retry"
                              type="button"
                              onClick={() => onDraftChange({
                                display_name: `${detail.job.display_name}_from_s${c.step}`,
                                parent_job_id: detail.job.id,
                                init_checkpoint_id: c.id,
                                learning_rate: 4e-5,
                              })}
                            >
                              <GitBranch size={14} aria-hidden="true" />{t('新建子任务')}
                            </button>
                            <button
                              className="button primary row-retry"
                              type="button"
                              disabled={!!c.published_once || resuming}
                              title={c.published_once ? t('每个 Checkpoint 只能发布一次。') : resuming ? t('原地续训结束后可发布。') : undefined}
                              onClick={() => onPublish(c)}
                            >
                              <Award size={14} aria-hidden="true" />{t('发布 LoRA')}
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
          <p className="field-help">{t('暂无 Checkpoint')}</p>
        )}
      </section>

      <SampleMatrix
        key={detail.job.id}
        samples={detail.samples}
        fromCheckpoint={!!detail.job.init_checkpoint_id}
      />
    </>
  )
}
