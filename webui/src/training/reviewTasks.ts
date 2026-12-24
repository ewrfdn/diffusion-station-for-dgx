import { useEffect, useEffectEvent, useState } from 'react'
import { describeError, request } from '../api'
import { t } from '../i18n'
import { activeGenerationRefreshMs, trainingRefreshMs } from './polling'
import { groupPath, type Kind } from './preferences'
import type { ReviewChoice } from './ReviewSettings'

export interface BatchRequest extends ReviewChoice {
  kind: 'rewards'
  concurrency: number
  skip_annotated: boolean
  prompt_item_ids?: string[]
  exclude_prompt_item_ids?: string[]
}

export interface BatchPreview {
  preview_token: string
  total: number
  eligible: number
  skipped: number
  image_count: number
  skip_reasons: Record<string, number>
  template_name: string
  model_name: string
}

interface ReviewItem {
  prompt_item_id: string
  prompt_index: number
  status: 'pending' | 'running' | 'succeeded' | 'failed' | 'skipped' | 'unknown'
  attempts: number
  call_ids: number[]
  error?: string | null
  reason?: string | null
}

export interface ReviewTask {
  id: string
  group_id: string
  model_id: number
  model_name: string
  template_id: number | null
  template_name: string
  kind: Kind
  concurrency: number
  skip_annotated: boolean
  status: 'pending' | 'running' | 'pausing' | 'paused' | 'succeeded' | 'failed' | 'cancelled'
  created_at: string
  started_at: string | null
  finished_at: string | null
  total: number
  pending: number
  running: number
  succeeded: number
  failed: number
  skipped: number
  unknown: number
  skip_reasons: Record<string, number>
  total_tokens: number | null
  call_count: number
  items: ReviewItem[]
}

export type TaskAction = 'pause' | 'resume' | 'retry' | 'cancel'

export function batchTemplateName(task: Pick<ReviewTask, 'template_id' | 'template_name'>) {
  if (task.template_id) return task.template_name
  return task.template_name === 'DPO · hands-v1' ? t('内置 · 手部与接触') : t('内置 · 仅约束 JSON 格式')
}

export function batchRequest(
  choice: ReviewChoice | null, concurrency: number, skip: boolean,
  selection: ReadonlySet<string> | null, drafts: ReadonlySet<string>,
): BatchRequest | null {
  if (!choice || !Number.isSafeInteger(concurrency) || concurrency < 1 || selection?.size === 0) return null
  const excluded = [...drafts].filter(id => !selection || selection.has(id))
  return {
    ...choice, kind: 'rewards', concurrency, skip_annotated: skip,
    ...(selection && { prompt_item_ids: [...selection] }),
    ...(excluded.length > 0 && { exclude_prompt_item_ids: excluded }),
  }
}

export const activeReview = (task: ReviewTask) => ['pending', 'running', 'pausing', 'paused'].includes(task.status)

// While group details are being refreshed, the faster review poll may already show a terminal state.
export function reviewState(tasks: ReviewTask[], activeId?: string | null) {
  const active = tasks.find(activeReview)
  return { active, reserved: !!active || (!!activeId && !tasks.some(task => task.id === activeId)) }
}

const taskPath = (groupId: string) => groupPath(groupId) + '/review-tasks'

export function previewTask(groupId: string, body: BatchRequest) {
  return request<BatchPreview>(taskPath(groupId) + '/preview', { method: 'POST', body })
}

export function createTask(groupId: string, body: BatchRequest, preview: BatchPreview) {
  return request<ReviewTask>(taskPath(groupId), {
    method: 'POST', body: { ...body, preview_token: preview.preview_token },
  })
}

export function changeTask(task: ReviewTask, action: TaskAction, retryUnknown = false) {
  const path = taskPath(task.group_id) + '/' + encodeURIComponent(task.id) + '/' + action
  return request<ReviewTask>(path, {
    method: 'POST', body: action === 'retry' ? { retry_unknown: retryUnknown } : undefined,
  })
}

// Never replace a newer control response with the result of an older interval poll.
export function useReviewTasks(groupId: string, activeId: string | null | undefined, changing: boolean, onSaved: () => void) {
  const [tasks, setTasks] = useState<ReviewTask[]>([])
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  const refresh = () => setRevision(n => n + 1)
  const { active, reserved } = reviewState(tasks, activeId)
  const notifyProgress = useEffectEvent((next: ReviewTask[]) => {
    const current = next.find(task => task.id === (active?.id ?? activeId))
    if (current && (!activeReview(current) || current.succeeded !== active?.succeeded)) onSaved()
  })
  useEffect(() => {
    if (changing) return
    const controller = new AbortController()
    const { signal } = controller
    let timer: number
    async function load() {
      let delay = trainingRefreshMs
      try {
        const result = await request<{ items: ReviewTask[] }>(taskPath(groupId), { signal })
        if (signal.aborted) return
        notifyProgress(result.items)
        setTasks(result.items)
        setError('')
        if (result.items.some(activeReview)) delay = activeGenerationRefreshMs
      } catch (failure) {
        if (!signal.aborted) setError(describeError(failure, t('加载批量标注任务失败')))
      }
      if (!signal.aborted) timer = window.setTimeout(load, delay)
    }
    load()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [groupId, activeId, changing, revision])
  function update(task: ReviewTask) {
    setTasks(current => [task, ...current.filter(item => item.id !== task.id)])
    refresh()
  }
  return { tasks, active, reserved, error, refresh, update }
}
