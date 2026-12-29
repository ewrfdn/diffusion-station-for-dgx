import { LockKeyhole } from 'lucide-react'
import { t } from '../i18n'
import { previewSizes, resolutionTiers, type ResolutionTier } from './generationSizes'
import type { ModelProfile, PromptRatio, TrainingCache } from './types'
import './generation-resolution.css'

interface Props {
  tier: ResolutionTier
  onChange: (tier: ResolutionTier) => void
  condition?: TrainingCache['image_conditioning']
  profile?: ModelProfile
  prompts?: { aspect_ratio?: PromptRatio }[] | null
}

export default function GenerationResolution({ tier, onChange, condition, profile, prompts }: Props) {
  if (condition) return <div className="field generation-resolution">
    {t('出图分辨率')}
    <span className="generation-fixed"><LockKeyhole size={14} />{condition.width} × {condition.height}</span>
  </div>

  return <>
    <div className="field generation-resolution">
      <div>{t('出图分辨率')}<span>{t('短边约 {0} px', resolutionTiers[tier])}</span></div>
      <div role="radiogroup" aria-label={t('出图分辨率')} className="generation-tiers">
        {(Object.keys(resolutionTiers) as ResolutionTier[]).map(value => (
          <label key={value}>
            <input type="radio" name="resolution_tier" value={value} checked={tier === value} onChange={() => onChange(value)} />
            <span>{value === '4k' ? '4K' : value}</span>
          </label>
        ))}
      </div>
    </div>
    <div className="generation-size-preview" role="status" aria-label={t('生成尺寸')}
      title={t('按提示词比例换算，宽高对齐到 {0} 的倍数。', profile?.capabilities?.resolution_multiple ?? 32)}>
      {previewSizes(tier, profile, prompts).map(({ ratio, size: [width, height] }) =>
        <span key={ratio}>
          <i aria-hidden="true" style={{ width: 15 * width / Math.max(width, height), height: 15 * height / Math.max(width, height) }} />
          {ratio}<strong>{width} × {height}</strong>
        </span>
      )}
    </div>
  </>
}
