import { useEffect, useMemo, useState } from 'react'
import { describeError, request } from '../api'
import { t } from '../i18n'
import { evaluationSizes, type EvaluationRun } from './evaluations'
import { requiresImageProbe } from './modelProfiles'
import type { ModelProfile, TrainerImage } from './types'

type GenerationTask = 'train_dit' | 'evaluation' | 'batch'
export type GenerationMode = 'auto' | 'single' | 'dual'
export interface GenerationImage {
  image_digest: string
  encoder_image_digest: string
  cache_schema_version: string
}

export function generationImagePath(profile: ModelProfile, image: TrainerImage, task: GenerationTask, mode: GenerationMode) {
  const params = new URLSearchParams({
    trainer_image_id: image.id, model_profile_id: profile.id, task, node_mode: mode,
  })
  return `/training/generation-image?${params}`
}

export function verifiedGenerationImage(image: TrainerImage, result?: GenerationImage) {
  return image.status === 'active' && !!result?.image_digest && !!result.encoder_image_digest &&
    result.image_digest === image.image_digest && result.cache_schema_version === (image.cache_schema_version ?? 'v1')
}

// Probe just the selected image. Changing model, task or node mode invalidates an in-flight reply.
export function useGenerationImage(profile: ModelProfile | undefined, image: TrainerImage | undefined,
  task: GenerationTask | undefined, mode: GenerationMode) {
  const required = !!profile && requiresImageProbe(profile.id) && !!task
  const path = required && image ? generationImagePath(profile, image, task, mode) : ''
  const probe = useMemo(() => ({ path, digest: image?.image_digest, schema: image?.cache_schema_version }),
    [path, image?.image_digest, image?.cache_schema_version])
  const [reply, setReply] = useState<{ probe: typeof probe; result?: GenerationImage; error?: string }>()
  useEffect(() => {
    if (!probe.path) return
    const controller = new AbortController()
    const { signal } = controller
    request<GenerationImage>(probe.path, { signal }).then(result => {
      if (!signal.aborted) setReply({ probe, result })
    }).catch(failure => {
      if (!signal.aborted) setReply({ probe, error: describeError(failure, t('无法确认训练镜像兼容性，请稍后重试。')) })
    })
    return () => controller.abort()
  }, [probe])
  if (!required) return { blocked: false }
  if (!image) return { blocked: true, message: t('缺少兼容镜像') }
  if (reply?.probe !== probe) return { blocked: true, message: t('正在检查镜像和训练节点…') }
  if (!verifiedGenerationImage(image, reply.result)) {
    return { blocked: true, message: reply.error || t('训练镜像与基座、缓存或节点不兼容，请更换镜像。') }
  }
  return { blocked: false, encoderDigest: reply.result?.encoder_image_digest }
}

export function guidanceParams(scale: number | string, prompt: string, profile?: ModelProfile) {
  const cfg_scale = Number(scale)
  const caps = profile?.capabilities
  const range = caps?.cfg_scale_range
  if (!Number.isFinite(cfg_scale) || (range ? cfg_scale < range[0] || cfg_scale > range[1] :
    !(caps?.cfg_scale ?? [profile?.defaults?.validation_cfg ?? 1]).includes(cfg_scale))) return null
  const negative = caps?.negative_prompt && cfg_scale > 1 && prompt.trim() ? prompt : undefined
  if (negative && negative.length > 4000) return null
  return { cfg_scale, ...(negative && { negative_prompt: negative }) }
}

interface GuidanceProps {
  profile: ModelProfile
  scale: string | number
  negative: string
  cachedNegative?: string | null
  onScale: (scale: string) => void
  onNegative: (negative: string) => void
}

export function GuidanceFields({ profile, scale, negative, cachedNegative, onScale, onNegative }: GuidanceProps) {
  const range = profile.capabilities?.cfg_scale_range
  if (!range) return null
  const enabled = Number(scale) > 1
  return (
    <>
      <label className="field">
        CFG ({range[0]}–{range[1]})
        <input type="number" name="cfg_scale" min={range[0]} max={range[1]} step="any" value={scale} required
          readOnly={cachedNegative === null}
          onChange={e => onScale(e.target.value)} />
      </label>
      {profile.capabilities?.negative_prompt && (
        <label className="field generation-negative">
          {t('负向提示词')}
          <textarea name="negative_prompt" rows={2} maxLength={4000} disabled={!enabled}
            readOnly={cachedNegative !== undefined} value={enabled ? negative : ''} onChange={e => onNegative(e.target.value)} />
          <span className="field-help">{cachedNegative !== undefined ? (cachedNegative === null
            ? t('此缓存使用 CFG 1。') : t('此缓存要求 CFG 大于 1。')) : enabled ? t('可选，最多 4000 个字符。留空时使用模型的空条件。') :
            t('CFG 大于 1 时才会使用负向提示词。')}</span>
        </label>
      )}
    </>
  )
}

export function QwenLicense({ compact = false }: { compact?: boolean }) {
  return (
    <span className="field-help">
      <a className="text-link" href="https://huggingface.co/Qwen/Qwen-Image-2.1" target="_blank" rel="noreferrer">Qwen-Image-2.1</a>
      {' · '}
      <a className="text-link" href="https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE" target="_blank" rel="noreferrer">{t('权重许可')}</a>
      {!compact && <> {t('商用前请确认已获得授权，分发时请核对许可与署名要求。')}</>}
    </span>
  )
}

export function GenerationHistory({ run }: { run: EvaluationRun }) {
  const runtime = run.runtime
  if (!requiresImageProbe(runtime?.model_profile_id) && !runtime?.negative_prompt) return null
  return (
    <details className="field-help">
      <summary>{t('完整生成参数')}</summary>
      <p>{t('生成参数 · {0} · {1} 步 · CFG {2}', evaluationSizes(run), run.inference_steps, run.cfg_scale)}</p>
      <p>{t('基模 {0}', run.asset_snapshot.base_model_id)} · {runtime.model_profile_id}</p>
      <p>{t('推理镜像')} · {runtime.trainer_image?.image_ref}</p>
      <p>{t('验证词缓存 {0}', runtime.val_cache_id)}</p>
      {runtime.negative_prompt && <p className="eval-text">{t('负向提示词')}{' · '}{runtime.negative_prompt}</p>}
    </details>
  )
}
