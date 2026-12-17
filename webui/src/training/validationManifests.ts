import { t } from '../i18n'
import { ApiError, describeError, request } from '../api'
import type { TrainingCache, ValPromptSet } from './types'

type PromptInput = { label: string; prompt_text: string; seed: string | number }

function matchesPrompts(set: ValPromptSet, items: PromptInput[]) {
  return items.length === set.items.length && items.every((item, index) => {
    const row = set.items[index]
    return row.label === item.label && row.prompt_text === item.prompt_text &&
      String(row.seed_text ?? row.seed) === String(item.seed)
  })
}

export function isCurrentManifest(cache: TrainingCache, set?: ValPromptSet) {
  return !!set && cache.val_prompt_set_id === set.id && cache.id.startsWith('vc2_') &&
    !!cache.prompts_snapshot && matchesPrompts(set, cache.prompts_snapshot.map((item) => ({
      label: item.label, prompt_text: item.text, seed: item.seed_text ?? item.seed,
    })))
}

// Saving a set may reconstruct a manifest from existing embeddings, but must
// never request GPU work. Multiple old snapshots can share the same encoder.
export async function refreshPromptManifests(set: ValPromptSet, items: PromptInput[], caches: TrainingCache[]) {
  if (matchesPrompts(set, items)) return ''
  const previous = caches.filter((cache) => cache.cache_type === 'val_prompt' && cache.status === 'ready' &&
    cache.val_prompt_set_id === set.id && cache.id.startsWith('vc2_'))
  if (!previous.length) return t('尚无可更新的单条清单。旧版整组缓存仍使用原有快照。')
  const configs = new Map(previous.map(({ model_id, backend_id, text_encoder_precision }) => {
    const config = { model_id, backend_id, text_encoder_precision }
    return [JSON.stringify(config), config]
  }))
  const messages = await Promise.all(Array.from(configs.values(), async (config) => {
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
