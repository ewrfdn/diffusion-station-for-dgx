import type { ModelProfile, PromptRatio } from './types'

export const resolutionTiers = { '720p': 720, '1080p': 1088, '4k': 2160 } as const
export type ResolutionTier = keyof typeof resolutionTiers

export const defaultRatio = '4:3'
export function effectiveRatio(ratio?: PromptRatio) {
  return !ratio || ratio === 'auto' ? defaultRatio : ratio
}

export function closestTier(width: number, height: number): ResolutionTier {
  const short = Math.min(width, height)
  return (Object.keys(resolutionTiers) as ResolutionTier[]).reduce((best, tier) =>
    Math.abs(resolutionTiers[tier] - short) < Math.abs(resolutionTiers[best] - short) ? tier : best, '1080p')
}

// Keep previews in sync with generation_sizes.py. Ties use the smaller aligned size.
export function outputSize(ratio: Exclude<PromptRatio, 'auto'>, tier: ResolutionTier, multiple = 32) {
  const [x, y] = ratio.split(':').map(Number)
  const divisor = Math.min(x, y) * multiple
  const align = (side: number) =>
    Math.floor((2 * resolutionTiers[tier] * side + divisor - 1) / (2 * divisor)) * multiple
  return [align(x), align(y)] as const
}

export function previewSizes(
  tier: ResolutionTier, profile?: ModelProfile, prompts?: { aspect_ratio?: PromptRatio }[] | null,
) {
  const ratios = new Set((prompts ?? []).map(p => effectiveRatio(p.aspect_ratio)))
  if (!ratios.size) ratios.add(defaultRatio)
  return Array.from(ratios, ratio => ({
    ratio, size: outputSize(ratio, tier, profile?.capabilities?.resolution_multiple),
  }))
}

export function formatSizes(sizes: number[][]) {
  return [...new Set(sizes.map(([width, height]) => width + ' × ' + height))].join(' / ')
}
