import { request } from '../api'
import { t } from '../i18n'
import type { ExportedDataset } from './types'

interface ScoreSummary {
  pair_count: number
  scored_count: number
  incomplete_count: number
  tied_count: number
  legacy_count: number
}

export interface PreferenceSource extends ScoreSummary {
  id: string
  group_type: string
  set_name: string
  model_id: string
  model_revision_sha256: string
  lora_name: string
  lora_sha256: string
  lora_weight: number
  created_at: string
}

export interface PreferencePreview extends ScoreSummary {
  group_id: string
  group_ids?: string[]
  prompt_count: number
  sample_count: number
  selection_sha256: string
}

export interface PreferenceExport {
  dataset: ExportedDataset
  version_id: string
  reused: boolean
}

export type PreferenceTab = boolean | 'mask'

export function datasetLabel(dataset: ExportedDataset) {
  if (!dataset.mask_revision) return dataset.display_name
  const name = dataset.display_name + ' · v' + dataset.mask_revision
  return dataset.mask_is_latest === false ? t('{0}（历史版本）', name) : name
}

export function isMaskDataset(dataset: ExportedDataset) {
  return dataset.rl_export_type ? dataset.rl_export_type === 'mask_dpo' : !!dataset.mask_count
}

export function datasetsForTab(datasets: ExportedDataset[], preference: PreferenceTab) {
  return datasets.filter(ds => {
    if (!preference) return ds.purpose !== 'preference'
    return ds.purpose === 'preference' && isMaskDataset(ds) === (preference === 'mask')
  })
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

export const maxPreferenceGroups = 32

export function samePreferenceModel(a: PreferenceSource, b: PreferenceSource) {
  return !!a.model_id && !!a.model_revision_sha256 &&
    a.model_id === b.model_id && a.model_revision_sha256 === b.model_revision_sha256
}

export function matchesPreferencePreview(preview: PreferencePreview, selected: string[]) {
  const ids = preview.group_ids ?? [preview.group_id]
  return selected.length > 0 && selected.length === ids.length && selected.every(id => ids.includes(id))
}

function groupRequest(ids: string[]) {
  return ids.length === 1 ? { group_id: ids[0] } : { group_ids: ids }
}

export function previewPreferenceDataset(groups: string[] | string, signal: AbortSignal) {
  return request<PreferencePreview>('/training/preference/datasets/preview', {
    method: 'POST', body: groupRequest(typeof groups === 'string' ? [groups] : groups), signal,
  })
}

export function exportPreferenceDataset(preview: PreferencePreview, name: string, shardMB: number) {
  return request<PreferenceExport>('/training/preference/datasets/export', {
    method: 'POST',
    body: {
      ...groupRequest(preview.group_ids ?? [preview.group_id]),
      selection_sha256: preview.selection_sha256,
      display_name: name.trim(), target_shard_mb: shardMB,
    },
  })
}
