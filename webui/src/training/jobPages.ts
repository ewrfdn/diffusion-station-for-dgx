import { request } from '../api'
import { isActive, type TrainJob } from './jobs'

export interface JobPage {
  items: TrainJob[]
  total: number
  active: number
}

export const emptyJobs: JobPage = { items: [], total: 0, active: 0 }
const size = 10

function fetchPage(offset: number, limit: number, signal: AbortSignal) {
  return request<JobPage>(`/training/jobs?offset=${offset}&limit=${limit}`, { signal })
}

// Only revisit older pages on explicit refresh, changed membership, or active training.
export async function refreshJobs(previous: JobPage, signal: AbortSignal, polling: boolean) {
  const first = await fetchPage(0, size, signal)
  const tail = previous.items.slice(size)
  if (!tail.length || first.items.length >= first.total) return first
  if (polling && first.total === previous.total && first.active === previous.active &&
      first.items.every((job, index) => job.id === previous.items[index]?.id) && !tail.some(isActive) &&
      first.active === first.items.filter(isActive).length) {
    return { ...first, items: first.items.concat(tail) }
  }
  // Keep the loaded window visible across creates, deletes and manual refreshes.
  const added = Math.min(size, Math.max(0, first.total - previous.total))
  const target = Math.min(first.total, previous.items.length + added)
  const rows = new Map(first.items.map(job => [job.id, job]))
  for (let offset = size; offset < target; offset += 100) {
    const page = await fetchPage(offset, Math.min(target - offset, 100), signal)
    for (const job of page.items) rows.set(job.id, job)
    if (!page.items.length) break
  }
  return { ...first, items: [...rows.values()] }
}

export async function appendJobs(previous: JobPage, signal: AbortSignal) {
  const page = await fetchPage(previous.items.length, size, signal)
  const ids = new Set(previous.items.map(job => job.id))
  // An insert or deletion can shift offset boundaries between requests.
  if (page.total !== previous.total || page.items.some(job => ids.has(job.id))) {
    return refreshJobs(previous, signal, false)
  }
  return { ...page, items: previous.items.concat(page.items) }
}
