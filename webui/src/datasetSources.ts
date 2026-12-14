import type { Task } from './tasks.types'

export function canExportCollection(task: Task) {
  return task.task_type === 'image_caption' && !task.deletion_pending && (
    task.status === 'succeeded' ||
    (task.status === 'failed' && (task.summary?.has_manual_caption ||
      (task.summary?.succeeded ?? 0) + (task.summary?.skipped ?? 0) > 0))
  )
}
