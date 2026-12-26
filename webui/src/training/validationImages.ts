import { t } from '../i18n'
import type { ImageMode, ValPromptSet } from './types'

export const collectionPath = '/training/val-prompt-sets'

export type DraftImage = {
  name: string
  thumbnail: string
  src: string
} & ({ file: File; imageId?: never } | { imageId: number; file?: never })

export interface ImageRow {
  id?: string
  label: string
  prompt_text: string
  use_trigger: boolean
  mode: ImageMode
  seed: string
  inputs: DraftImage[]
}

export function modeLabel(mode: ImageMode | 't2i', count: number) {
  if (mode === 'edit') return t('图片编辑')
  if (mode === 'reference') return count > 1 ? t('多图参考') : t('单图参考')
  return 'T2I'
}

export function imageSource(type: 'validation' | 'generated' | 'val_cache', id: string, position: number, index = 0) {
  const src = `/api/images/${encodeURIComponent(id)}/inputs/${position}?type=${type}&prompt_index=${index}`
  return { src, thumbnail: `${src}&variant=thumbnail` }
}

export function newRow(): ImageRow {
  return { label: '', prompt_text: '', use_trigger: true, mode: 'edit', seed: '42', inputs: [] }
}

export function draftRows(set?: ValPromptSet): ImageRow[] {
  return set?.items.map(row => ({
    id: row.id, label: row.label, prompt_text: row.prompt_text, seed: row.seed_text ?? String(row.seed),
    use_trigger: !!row.use_trigger,
    mode: row.mode === 'reference' ? 'reference' : 'edit',
    inputs: row.images?.map(ref => ({
      name: ref.original_name, imageId: ref.image_id, ...imageSource('validation', row.id, ref.position),
    })) ?? [],
  })) ?? [newRow()]
}

export function moved<T>(values: T[], index: number, to: number) {
  const copy = [...values]
  copy.splice(to, 0, ...copy.splice(index, 1))
  return copy
}

export function imageForm(name: string, description: string, rows: ImageRow[], revision?: string) {
  const form = new FormData()
  const uploads = new Map<File, number>()
  const items = rows.map(({ inputs, ...row }, i) => {
    if (!inputs.length) throw new Error(t('请为第 {0} 条添加图片。', i + 1))
    if (row.mode === 'edit' && inputs.length !== 1) throw new Error(t('图片编辑只允许一张源图。'))
    if (!row.prompt_text.trim()) throw new Error(t('请填写第 {0} 条提示词。', i + 1))
    const seed = row.seed.trim() || '42'
    if (!/^[0-9]{1,19}$/.test(seed) || BigInt(seed) > 9223372036854775807n) {
      throw new Error(t('第 {0} 条的种子必须在 0 到 9223372036854775807 之间。', i + 1))
    }
    const images = inputs.map(ref => {
      if (!ref.file) return { image_id: ref.imageId }
      if (!uploads.has(ref.file)) {
        uploads.set(ref.file, uploads.size)
        form.append('files', ref.file)
      }
      return { upload: uploads.get(ref.file) }
    })
    return { ...row, seed: BigInt(seed).toString(), images }
  })
  form.append('data', JSON.stringify({ name, description, items, revision }))
  return form
}
