import { request } from '../api'
import type { ExportedDataset } from './types'

export interface PreferenceSource {
  id: string
  group_type: string
  set_name: string
  lora_weight: number
  pair_count: number
  created_at: string
}

export interface PreferencePreview {
  group_id: string
  prompt_count: number
  pair_count: number
  sample_count: number
  selection_sha256: string
}

export interface PreferenceExport {
  dataset: ExportedDataset
  version_id: string
  reused: boolean
}

export function datasetsForTab(datasets: ExportedDataset[], preference: boolean) {
  return datasets.filter((ds) => (ds.purpose === 'preference') === preference)
}

export async function listPreferenceSources(signal: AbortSignal) {
  const groups = new Map<string, PreferenceSource>()
  let offset = 0
  while (true) {
    const page = await request<{ items: PreferenceSource[]; total: number }>(
      `/training/preference/groups?limit=200&offset=${offset}`, { signal },
    )
    for (const group of page.items) {
      if (group.group_type === 'DPO' && group.pair_count > 0) groups.set(group.id, group)
    }
    offset += page.items.length
    if (!page.items.length || offset >= page.total) return [...groups.values()]
  }
}

export function previewPreferenceDataset(groupId: string, signal: AbortSignal) {
  return request<PreferencePreview>('/training/preference/datasets/preview', {
    method: 'POST', body: { group_id: groupId }, signal,
  })
}

export function exportPreferenceDataset(preview: PreferencePreview, name: string, shardMB: number) {
  return request<PreferenceExport>('/training/preference/datasets/export', {
    method: 'POST',
    body: {
      group_id: preview.group_id, selection_sha256: preview.selection_sha256,
      display_name: name.trim(), target_shard_mb: shardMB,
    },
  })
}
