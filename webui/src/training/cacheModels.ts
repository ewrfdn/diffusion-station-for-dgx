import { t } from '../i18n'
import { mossProfile } from './modelProfiles'
import type { LocalModel, ModelProfile, Plugins, ResolutionPreset, TrainerImage } from './types'

export function profileName(name: string, previous: ModelProfile | undefined, next: ModelProfile) {
  return !name.trim() || name === previous?.display_name ? next.display_name : name
}

export function cacheOnly(profile?: ModelProfile) {
  const tasks = profile?.capabilities?.tasks
  return !!tasks && tasks.includes('precache_train') && tasks.includes('precache_val') && !tasks.includes('train_dit')
}

export function cacheModels(models: LocalModel[], plugins: Plugins, training: boolean, preference: boolean, masked = false) {
  const task = training ? 'precache_train' : 'precache_val'
  return models.flatMap(model => {
    const profile = plugins.models?.find(p => p.id === model.model_profile_id)
    if (!profile) return []
    const caps = profile.capabilities
    // The legacy H3 agent predates per-model capabilities.
    if (!caps && profile.id !== 'minimax_h3_image') return []
    if (caps && (!caps.tasks.includes(task) || (preference && !caps.objectives.includes('flow_dpo')))) return []
    if (masked && profile.id !== 'minimax_h3_image' && profile.id !== mossProfile) return []
    const backend = plugins.backends?.find(b => profile.compatible_backends?.includes(b.id) !== false)
    if (!backend || (training && !profile.resolution_presets?.length)) return []
    const precisions = caps?.text_encoder_precisions ?? ['bf16']
    if (!precisions.includes('bf16')) return []
    return [{ ...model, profile, backend, precision: 'bf16' }]
  })
}

export function cacheEncoder(selected: ReturnType<typeof cacheModels>[number] | undefined, images: TrainerImage[],
  choice: { model: string; image: string }) {
  const imageId = choice.model === selected?.id ? choice.image : ''
  const activeImages = images.filter(i => i.status === 'active' && i.backend_id === selected?.backend.id)
  // Avoid silently submitting the default if a refresh removed the user's explicit choice.
  const staleImage = !!imageId && !activeImages.some(i => i.id === imageId)
  const encoder = selected && !staleImage ? {
    model_id: selected.id,
    backend_id: selected.backend.id,
    text_encoder_precision: selected.precision,
    trainer_image_id: imageId || undefined,
  } : undefined
  return { imageId, activeImages, staleImage, encoder }
}

export function resolutionLabel(preset: ResolutionPreset) {
  if (preset.mode === 'max_pixels' && preset.label === '1024² · Dynamic') return t('1024² · 动态长宽比')
  if (preset.mode === 'max_pixels' && preset.label === '1080p · Dynamic') {
    if (preset.align_multiple === 16) return t('1080p · 动态长宽比 (1920×1080 → 1920×1072)')
    return t('1080p · 动态长宽比 (1920×1080 → 1920×1056)')
  }
  // Older agents included a batch-size restriction in the H3 preset label.
  if (preset.name === '4k_ar' && preset.mode === 'max_pixels' && preset.max_pixels === 8294400 &&
      (preset.label === '4K 动态长宽比 (16:9 -> 3840x2144, 8040 Token)' ||
       preset.label === '4K 动态长宽比 (16:9 -> 3840x2144, 8040 Token, 4K 多尺度·仅 B=1)')) {
    return t('4K · 动态长宽比 (3840×2160 → 3840×2144, 8040 Token)')
  }
  return preset.label || preset.name
}
