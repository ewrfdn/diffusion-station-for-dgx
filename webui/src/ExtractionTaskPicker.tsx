import { t } from './i18n'
import { useState } from 'react'
import { Check, ChevronRight, Clock3, Film, Images, LoaderCircle, Search } from 'lucide-react'
import { basename, Dialog, digits, formatDate, Notice, StatePanel } from './components'
import type { ExtractionTask, Task } from './tasks.types'
import './extraction-task-picker.css'

type CompletedExtraction = ExtractionTask & { result_dir: string }

interface ExtractionTaskPickerProps {
  tasks: Task[] | null
  error?: string
  selectedId?: string
  onChoose: (task: CompletedExtraction) => void
  onClose: () => void
}

export function filterExtractionTasks(tasks: Task[], query: string) {
  const search = query.trim().toLowerCase()
  return tasks.filter((task): task is CompletedExtraction =>
    task.task_type === 'video_extract' && task.status === 'succeeded' &&
    !task.deletion_pending && !!task.result_dir?.trim() &&
    (!search || [task.input_dir, task.result_dir, task.id].some(value => value.toLowerCase().includes(search))),
  )
}

export default function ExtractionTaskPicker({ tasks, error, selectedId, onChoose, onClose }: ExtractionTaskPickerProps) {
  const [query, setQuery] = useState('')
  const visible = filterExtractionTasks(tasks ?? [], query)

  return (
    <Dialog title={t('选择抽帧任务')} titleIcon={Film} className="extraction-task-picker" onClose={onClose}>
      <label className="extraction-task-search">
        <Search size={16} aria-hidden="true" />
        <input type="search" aria-label={t('搜索抽帧任务')} placeholder={t('搜索文件夹、结果路径或任务 ID')}
          value={query} onChange={event => setQuery(event.target.value)} />
      </label>
      <div className="extraction-task-list">
        {error && <Notice>{error}</Notice>}
        {!tasks && !error && (
          <p className="inline-loading" role="status">
            <LoaderCircle className="spin" size={17} aria-hidden="true" />{t('正在读取抽帧任务…')}
          </p>
        )}
        {tasks && !visible.length && !error && (
          query.trim()
            ? <StatePanel icon={Search} title={t('没有匹配的抽帧任务')} description={t('请换个关键词或清空搜索框。')} />
            : <StatePanel icon={Film} title={t('暂无可选的抽帧任务')} description={t('抽帧完成后，可以在这里选择结果目录。')} />
        )}
        {visible.map(task => {
          const selected = selectedId === task.id
          const count = task.summary?.images_total
          const Icon = selected ? Check : ChevronRight
          return (
            <button key={task.id} className="extraction-task-row" type="button" aria-current={selected || undefined}
              onClick={() => onChoose(task)}>
              <strong title={task.input_dir}>{basename(task.input_dir)}</strong>
              <span className="extraction-task-meta">
                <Images size={14} aria-hidden="true" />{count == null ? t('数量未知') : t('{0} 张', digits.format(count))}
                <Clock3 size={14} aria-hidden="true" />
                <time dateTime={task.created_at}><span className="sr-only">{t('创建时间')}</span>{formatDate(task.created_at)}</time>
              </span>
              <code title={task.result_dir}>{task.result_dir}</code>
              <Icon className="extraction-task-arrow" size={17} aria-hidden="true" />
            </button>
          )
        })}
      </div>
    </Dialog>
  )
}
