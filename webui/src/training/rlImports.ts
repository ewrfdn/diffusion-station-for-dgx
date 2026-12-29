export const rlRoot = '/training/rl-collections'
export const importRoot = rlRoot + '/imports'

export interface RlCollection {
  id: string
  display_name: string
  description: string
  data_format: string
  revision: number
  export_count: number
  pair_count: number
  mask_count: number
  trash_count: number
  updated_at: string
  deleted_at: string | null
}

export interface UploadedPart {
  id: string
  filename: string
  size: number
  pair_count: number
  mask_count: number
  skipped: number
}

export interface RlDraft {
  revision: number | null
  id: string
  display_name: string
  description: string
  collection_id: string | null
  base_count: number
  pair_count: number
  mask_count: number
  skipped: number
  parts: UploadedPart[]
  result?: RlCollection
}

export function savedDraft(key: string) {
  try {
    const id = localStorage.getItem(key) ?? ''
    return /^[a-f0-9]{32}$/.test(id) ? id : ''
  } catch { return '' }
}

export function rememberDraft(key: string, id?: string) {
  try {
    if (id) localStorage.setItem(key, id)
    else localStorage.removeItem(key)
  } catch { /* Private browsing can disable local storage. The current dialog still works. */ }
}

const partNumber = /^(.*)-part-(\d+)-of-(\d+)\.zip$/i
const collator = new Intl.Collator('en', { numeric: true, sensitivity: 'base' })

export function sortZips<T extends { name: string }>(files: T[]) {
  return [...files].sort((a, b) => collator.compare(a.name, b.name))
}

function numberedGroups(files: UploadedPart[]) {
  const sets = new Map<string, { prefix: string; total: number; slots: number[]; numbers: Set<number> }>()
  for (const [index, file] of files.entries()) {
    const hit = partNumber.exec(file.filename)
    if (!hit) continue
    const prefix = hit[1]
    const part = Number(hit[2])
    const total = Number(hit[3])
    if (total < 2 || total > 4096 || part < 1 || part > total) continue
    const key = prefix + '-' + total
    if (!sets.has(key)) sets.set(key, { prefix, total, slots: [], numbers: new Set() })
    const set = sets.get(key)!
    set.numbers.add(part)
    set.slots.push(index)
  }
  return sets
}

// A missing numbered part is a warning, since partial imports can be intentional.
export function missingParts(files: UploadedPart[]) {
  const sets = numberedGroups(files)
  const missing: string[] = []
  for (const { prefix, total, numbers } of sets.values()) {
    for (let i = 1; i <= total && missing.length < 10; i++) {
      if (!numbers.has(i)) missing.push((sets.size > 1 ? prefix + ' ' : '') + i + '/' + total)
    }
  }
  return missing
}

export function orderedParts(parts: UploadedPart[]) {
  // Reorder each series within its own slots, preserving unrelated ZIPs in the queue.
  const result = [...parts]
  for (const { slots } of numberedGroups(parts).values()) {
    const series = slots.map(i => parts[i]).sort((a, b) => collator.compare(a.filename, b.filename))
    slots.forEach((slot, i) => { result[slot] = series[i] })
  }
  return result
}
