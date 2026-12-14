import { useState } from 'react'
import { Award, GitBranch, Trash2 } from 'lucide-react'
import { Dialog, formatBytes } from '../components'
import type { Checkpoint, JobDetail, JobForm } from './jobs'

interface OutputProps {
  detail: JobDetail
  onPrune: () => void
  onPublish: (checkpoint: Checkpoint) => void
  onDraftChange: (draft: Partial<JobForm>) => void
}

export default function JobOutputs({ detail, onPrune, onPublish, onDraftChange }: OutputProps) {
  const [lightboxUrl, setLightboxUrl] = useState('')
  const samples = detail?.samples || []
  const sampleSteps = [...new Set(samples.map((s) => s.step))].sort((a, b) => a - b)
  const promptRows = [...new Map(samples.map((s) => [s.prompt_index, s.prompt_text])).entries()].sort((a, b) => a[0] - b[0])
  const sampleLookup = new Map(samples.map((s) => [`${s.step}:${s.prompt_index}`, s]))

  return (
    <>
      <section className="panel job-output">
        <header className="panel-heading">
          <h3>Checkpoint</h3>
          {detail.checkpoints.some((c) => !c.is_pruned) && (
            <button className="button secondary row-retry" onClick={onPrune}>
              <Trash2 size={15} />清理临时权重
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
                  <th>体积</th>
                  <th>状态</th>
                  <th style={{ textAlign: 'right' }}>操作</th>
                </tr>
              </thead>
              <tbody>
                {detail.checkpoints.map((c) => (
                  <tr key={c.id}>
                    <td><strong>Step {c.step}</strong></td>
                    <td>{Number(c.epoch).toFixed(2)}</td>
                    <td>{c.loss != null ? Number(c.loss).toFixed(4) : '—'}</td>
                    <td>{formatBytes(c.file_size_bytes)}</td>
                    <td>{c.is_pruned ? '已清理' : c.is_final ? '最终步' : '可用'}</td>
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
                              <GitBranch size={14} aria-hidden="true" />新建子任务
                            </button>
                            <button
                              className="button primary row-retry"
                              type="button"
                              onClick={() => onPublish(c)}
                            >
                              <Award size={14} aria-hidden="true" />发布 LoRA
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
          <p className="field-help">暂无 Checkpoint</p>
        )}
      </section>

      <section className="panel job-output">
        <header className="panel-heading"><h3>验证采样</h3></header>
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
          <p className="field-help">暂无验证图</p>
        )}
      </section>
      {lightboxUrl && (
        <Dialog title="验证采样" className="training-wide-dialog" onClose={() => setLightboxUrl('')}>
          <div className="dialog-body">
            <img src={lightboxUrl} alt="验证图预览" style={{ width: '100%', borderRadius: 8 }} />
          </div>
        </Dialog>
      )}
    </>
  )
}
