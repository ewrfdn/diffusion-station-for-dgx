import { LoaderCircle, SlidersHorizontal, Trash2, Workflow } from 'lucide-react'
import { digits, formatDate, StatePanel } from '../components'
import { isActive, type TrainJob } from './jobs'

const states = {
  running: '训练中',
  queued: '排队中',
  succeeded: '已完成',
  cancelled: '已停止',
  failed: '失败',
}

const stages: Record<string, string> = {
  T_PREFLIGHT: '预检中',
  T_SYNC_ASSETS: '同步中',
  T_PUBLISHING: '发布中',
}

interface JobTableProps {
  jobs: TrainJob[]
  selectedId?: string
  deletingId: string
  hasCache: boolean
  onSelect: (id: string) => void
  onInspect: (job: TrainJob) => void
  onDelete: (job: TrainJob) => void
}

export default function JobTable({ jobs, selectedId, deletingId, hasCache, onSelect, onInspect, onDelete }: JobTableProps) {
  if (!jobs.length) return (
    <section className="panel">
      <StatePanel icon={Workflow} title="暂无训练任务">
        {!hasCache && <a className="text-link" href="#/training-data">前往训练数据集创建缓存</a>}
      </StatePanel>
    </section>
  )

  return (
    <section className="panel job-list" aria-label="训练任务">
      <div className="table-scroll">
        <table className="task-table jobs">
          <thead>
            <tr>
              <th>实验名称</th>
              <th>状态</th>
              <th>训练进度</th>
              <th>最新 Loss</th>
              <th className="job-cache">训练缓存</th>
              <th className="job-date">创建时间</th>
              <th className="job-actions">操作</th>
            </tr>
          </thead>
          <tbody>
            {jobs.map((job) => {
              const selected = job.id === selectedId
              const percent = job.total_steps > 0 ? Math.min(100, job.current_step / job.total_steps * 100) : 0
              const status = (job.status === 'running' && stages[job.current_stage]) || states[job.status]
              return (
                <tr key={job.id} className={selected ? 'selected' : ''} onClick={() => onSelect(job.id)}>
                  <td className="job-name">
                    <button type="button" title={job.display_name} aria-pressed={selected}>
                      <strong>{job.display_name}</strong>
                      <code>{job.id}</code>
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
                  <td className="job-loss">{job.latest_loss?.toFixed(4) ?? '—'}</td>
                  <td className="job-cache" title={job.train_cache_id}><code>{job.train_cache_id}</code></td>
                  <td className="job-date"><time dateTime={job.created_at}>{formatDate(job.created_at)}</time></td>
                  <td className="job-actions" onClick={(event) => event.stopPropagation()}>
                    <div className="row-actions">
                      <button className="icon-button" type="button" title="查看参数"
                        aria-label={`查看 ${job.display_name} 的训练参数`} onClick={() => onInspect(job)}>
                        <SlidersHorizontal size={16} />
                      </button>
                      <button className="icon-button danger-icon" type="button"
                        disabled={isActive(job) || !!deletingId}
                        title={isActive(job) ? '请先停止训练' : '删除任务和关联 LoRA'}
                        aria-label={`删除训练任务 ${job.display_name}`} onClick={() => onDelete(job)}>
                        {deletingId === job.id ? <LoaderCircle size={16} className="spin" /> : <Trash2 size={16} />}
                      </button>
                    </div>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
