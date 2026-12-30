import type { TrainingCache, ValPromptSet } from './types'

export const mossProfile = 'moss_image_base'

// Only the legacy H3 path can use an image without checking its encoder identity.
export function requiresImageProbe(profileId?: string) {
  return !!profileId && profileId !== 'minimax_h3_image'
}

// Image conditioning is not advertised separately in the v1 plugin contract.
export function supportsPromptSet(profileId?: string, set?: ValPromptSet, cache?: TrainingCache) {
  if (profileId !== mossProfile) return true
  return set?.kind !== 'image' && !set?.items?.some(p => p.mode === 'edit' || p.mode === 'reference' || p.images?.length) &&
    !cache?.image_conditioning && !cache?.prompts_snapshot?.some(p => p.mode || p.image_sha256s?.length)
}
