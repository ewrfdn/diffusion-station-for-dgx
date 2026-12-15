import type { Task, TaskAction } from './tasks.types'

export function isProcessing(task: Task) {
  return task.status === 'running' || task.status === 'pausing'
}

export function isActive(task: Task) {
  return !task.deletion_pending && (task.status === 'pending' || isProcessing(task))
}

export function taskActions(task: Task): TaskAction[] {
  if (task.deletion_pending) return []
  if (task.task_type === 'video_extract') return task.status === 'failed' ? ['retry'] : []
  switch (task.status) {
    case 'pending':
    case 'running': return ['pause']
    case 'paused':
    case 'failed': return ['resume', 'retry', 'relabel']
    case 'succeeded': return ['relabel']
    default: return []
  }
}
