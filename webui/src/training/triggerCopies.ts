import type { ValPromptSet } from './types'
import { collectionPath } from './validationImages'

// Match a literal, comma-delimited prefix only. Never replace inside the scene description.
export function triggerCopyItems(set: ValPromptSet, input: string) {
  const word = input.trim().replace(/[,，]$/, '').trimEnd()
  return set.items.map(row => {
    const start = row.prompt_text.trimStart()
    const rest = word && start.startsWith(word) ? start.slice(word.length).trimStart() : ''
    const matched = /^[,，]/.test(rest)
    return {
      label: row.label,
      seed: row.seed_text ?? String(row.seed),
      prompt_text: matched ? rest.slice(1).trimStart() : row.prompt_text,
      use_trigger: matched || !!row.use_trigger,
      ...(row.aspect_ratio && row.aspect_ratio !== 'auto' && { aspect_ratio: row.aspect_ratio }),
      ...(set.kind === 'image' ? {
        mode: row.mode, images: row.images?.map(({ image_id }) => ({ image_id })),
      } : {}),
    }
  })
}

export function triggerCopyRequest(set: ValPromptSet, name: string, items: ReturnType<typeof triggerCopyItems>) {
  const copy = { name: name.trim(), description: set.description, items }
  if (set.kind !== 'image') return { path: collectionPath, body: copy }
  const body = new FormData()
  body.append('data', JSON.stringify({ ...copy, source_set_id: set.id, source_revision: set.revision }))
  return { path: `${collectionPath}/image`, body }
}
