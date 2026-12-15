import { request } from './api'
import type { CaptionCollection } from './tasks.types'

export async function listCollections(signal: AbortSignal) {
  const result = await request<{ items: CaptionCollection[] }>('/caption-collections', { signal })
  return result.items
}

export function canExportCollection(collection: CaptionCollection) {
  return collection.status === 'active' && !collection.busy && collection.active_total > 0
}

export function collectionRows(items: CaptionCollection[], status: CaptionCollection['status'], query: string) {
  const search = query.trim().toLowerCase()
  return items.filter(item => item.status === status && (!search ||
    [item.name, item.description, item.id].some(value => value?.toLowerCase().includes(search))))
}

export function collectionUrl(id: string) {
  return `#/captions/${encodeURIComponent(id)}`
}
