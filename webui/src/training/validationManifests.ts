import { t } from '../i18n'
import { ApiError, describeError, request } from '../api'
import type { TrainerImage, TrainingCache, ValPrompt, ValPromptSet } from './types'

export const maxValidationPrompts = 4096

type PromptInput = Pick<ValPrompt, 'label' | 'prompt_text' | 'use_trigger' | 'aspect_ratio'> & { seed: string | number }
export type PromptDraft = PromptInput & { id?: string }
type PromptForm = { name: string; description: string; items: PromptDraft[] }

export class PromptRowError extends Error {
  readonly index: number

  constructor(index: number, message: string) {
    super(message)
    this.index = index
  }
}

// Native form constraints only cover the currently mounted page.
export function validatePromptRows(rows: Pick<PromptInput, 'prompt_text' | 'seed'>[]) {
  if (!rows.length || rows.length > maxValidationPrompts) {
    throw new PromptRowError(0, t('每个集合需包含 1 至 {0} 条用例。', maxValidationPrompts))
  }
  rows.forEach((row, i) => {
    if (!row.prompt_text.trim()) throw new PromptRowError(i, t('请填写第 {0} 条提示词。', i + 1))
    const seed = String(row.seed) || '42'
    if (!/^[0-9]{1,19}$/.test(seed) || BigInt(seed) > 9223372036854775807n) {
      throw new PromptRowError(i, t('第 {0} 条的种子必须在 0 到 9223372036854775807 之间。', i + 1))
    }
  })
}

export function promptDraft({ id, label, prompt_text, seed, seed_text, use_trigger, aspect_ratio }: ValPrompt): PromptDraft {
  return { id, label, prompt_text, seed: seed_text ?? seed, use_trigger, aspect_ratio }
}

export async function savePromptForm(set: ValPromptSet | undefined, form: PromptForm, caches: TrainingCache[], images: TrainerImage[] = []) {
  validatePromptRows(form.items)
  const path = '/training/val-prompt-sets'
  const { name, description } = form
  // Omit the optional default on legacy sets. On replacement, explicitly reset
  // a prior ratio so the server's backward-compatible merge cannot restore it.
  const hasRatios = set?.items.some(row => row.aspect_ratio && row.aspect_ratio !== 'auto')
  const items = form.items.map(({ label, prompt_text, seed, use_trigger, aspect_ratio }) => ({
    label, prompt_text, seed: seed === '' ? 42 : seed, use_trigger,
    aspect_ratio: hasRatios || (aspect_ratio && aspect_ratio !== 'auto') ? aspect_ratio ?? 'auto' : undefined,
  }))
  if (!set) {
    await request(path, { method: 'POST', body: { name, description, items } })
    return ''
  }

  const endpoint = `${path}/${encodeURIComponent(set.id)}`
  // Item patches can append rows, but cannot remove, reorder or insert between saved rows.
  const sameOrder = set.items.every((row, i) => row.id && row.id === form.items[i]?.id)
  if (name !== set.name || description !== set.description || !sameOrder) {
    await request(endpoint, { method: 'PUT', body: { name, description, items } })
  } else {
    const changes: Partial<PromptDraft>[] = []
    items.forEach((item, i) => {
      const original = set.items[i]
      if (!original) {
        changes.push(item)
        return
      }
      const fields: Partial<PromptInput> = {}
      if (item.label !== original.label) fields.label = item.label
      if (item.prompt_text !== original.prompt_text) fields.prompt_text = item.prompt_text
      if (!!item.use_trigger !== !!original.use_trigger) fields.use_trigger = !!item.use_trigger
      if ((item.aspect_ratio ?? 'auto') !== (original.aspect_ratio ?? 'auto')) fields.aspect_ratio = item.aspect_ratio ?? 'auto'
      if (String(item.seed) !== String(original.seed_text ?? original.seed)) fields.seed = item.seed
      if (Object.keys(fields).length) changes.push({ id: original.id, ...fields })
    })
    if (!changes.length) return ''
    await request(`${endpoint}/items`, { method: 'PATCH', body: { revision: set.revision, items: changes } })
  }
  return refreshPromptManifests(set, items, caches, images)
}

function matchesPrompts(set: ValPromptSet, items: PromptInput[]) {
  return items.length === set.items.length && items.every((item, index) => {
    const row = set.items[index]
    return row.label === item.label && row.prompt_text === item.prompt_text && !!row.use_trigger === !!item.use_trigger &&
      (row.aspect_ratio ?? 'auto') === (item.aspect_ratio ?? 'auto') && String(row.seed_text ?? row.seed) === String(item.seed)
  })
}

export function isCurrentManifest(cache: TrainingCache, set?: ValPromptSet) {
  return !!set && cache.val_prompt_set_id === set.id && cache.id.startsWith('vc2_') &&
    !!cache.prompts_snapshot && cache.prompts_snapshot.every((item, i) => {
      const row = set.items[i]
      const refs = row?.images ?? []
      return (row?.mode ?? 't2i') === (item.mode ?? 't2i') && refs.length === (item.image_sha256s?.length ?? 0)
        && refs.every((ref, pos) => ref.file_sha256 === item.image_sha256s?.[pos])
    }) && matchesPrompts(set, cache.prompts_snapshot.map((item) => ({
      aspect_ratio: item.aspect_ratio, label: item.label, prompt_text: item.source_text ?? item.text, seed: item.seed_text ?? item.seed, use_trigger: item.use_trigger,
    })))
}

// Saving a set may reconstruct a manifest from existing embeddings, but must
// never request GPU work. Multiple old snapshots can share the same encoder.
export async function refreshPromptManifests(set: ValPromptSet, items: PromptInput[], caches: TrainingCache[], images: TrainerImage[] = []) {
  if (matchesPrompts(set, items)) return ''
  const previous = caches.filter((cache) => cache.cache_type === 'val_prompt' && cache.status === 'ready' &&
    cache.val_prompt_set_id === set.id && cache.id.startsWith('vc2_'))
  if (!previous.length) return t('尚无可更新的单条清单。旧版整组缓存仍使用原有快照。')
  const configs = new Map(previous.map(cache => {
    const { model_id, backend_id, text_encoder_precision, encoder_image_digest, cache_schema_version } = cache
    const image = images.find(i => i.status === 'active' && i.backend_id === backend_id &&
      i.image_digest === encoder_image_digest && (i.cache_schema_version ?? 'v1') === (cache_schema_version ?? 'v1'))
    const config = { model_id, backend_id, text_encoder_precision, trainer_image_id: image?.id,
      trigger_word: items.some(item => item.use_trigger) ? cache.trigger_word || undefined : undefined }
    return [JSON.stringify([config, encoder_image_digest, cache_schema_version]), { config, encoder_image_digest }]
  }))
  const messages = await Promise.all(Array.from(configs.values(), async ({ config, encoder_image_digest }) => {
    if (encoder_image_digest && !config.trainer_image_id) return t('模型 {0} 的原编码镜像已不可用，请手动生成新缓存。', config.model_id)
    try {
      const { feature_cache: cache } = await request<{ feature_cache: TrainingCache }>('/training/caches/val', {
        method: 'POST', body: { ...config, val_prompt_set_id: set.id, reuse_only: true },
      })
      return t('清单 {0} {1}，复用已有编码。', cache.id, cache.status === 'ready' ? t('已就绪') : t('正在更新'))
    } catch (failure) {
      const reason = failure instanceof ApiError && failure.status === 409
        ? t('缺少可复用编码，请点击「生成验证词缓存」补算。')
        : describeError(failure, t('未能更新清单，请稍后重试。'))
      return `${config.model_id} (${config.text_encoder_precision}) · ${reason}`
    }
  }))
  return messages.join(' ')
}
