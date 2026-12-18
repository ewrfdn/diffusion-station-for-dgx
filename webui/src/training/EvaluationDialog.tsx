import { t } from '../i18n'
import { useEffect, useState, type SubmitEvent } from 'react'
import { Columns2, LoaderCircle } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, formatDate, Notice } from '../components'
import { evaluationPath, legacySnapshots, maxWeights, parseWeights, type EvaluationRun } from './evaluations'
import type { LoraAsset, TrainerImage, TrainingCache, ValPromptSet } from './types'

type Options = { assets: LoraAsset[]; sets: ValPromptSet[]; images: TrainerImage[]; caches: TrainingCache[] }

interface Props {
  assetId: string
  onClose: () => void
  onCreated: (runs: EvaluationRun[]) => void
}

function suggestedWeight(asset?: LoraAsset) {
  return String(Math.min(1, Math.max(0, asset?.recommended_weight ?? 1)))
}

export default function EvaluationDialog({ assetId, onClose, onCreated }: Props) {
  const [options, setOptions] = useState<Options | null>(null)
  const [asset, setAsset] = useState<LoraAsset>()
  const [setId, setSetId] = useState('')
  const [snapshotId, setSnapshotId] = useState('')
  const [weightText, setWeightText] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const weights = parseWeights(weightText)
  const snapshots = legacySnapshots(options?.caches ?? [], asset?.base_model_id, setId)
  const snapshot = snapshots.find((cache) => cache.id === snapshotId)
  const count = snapshot?.item_count ?? options?.sets.find((item) => item.id === setId)?.items.length ?? 0

  useEffect(() => {
    const controller = new AbortController()
    const list = <T,>(path: string) => request<{ items: T[] }>(path, { signal: controller.signal })
    Promise.all([
      list<LoraAsset>('/loras/assets'), list<ValPromptSet>('/training/val-prompt-sets'), list<TrainerImage>('/training/images'),
      list<TrainingCache>('/training/caches?cache_type=val_prompt'),
    ]).then(([loras, prompts, trainers, caches]) => {
      if (controller.signal.aborted) return
      const assets = loras.items.filter((item) => item.status === 'active')
      const images = trainers.items.filter((item) => item.status === 'active' && item.backend_id === 'diffsynth_studio')
      const initial = assetId ? assets.find((item) => item.id === assetId) : assets[0]
      setOptions({ assets, sets: prompts.items, images, caches: caches.items })
      setAsset(initial)
      setWeightText(suggestedWeight(initial))
      setSetId(prompts.items[0]?.id ?? '')
    }).catch((failure) => {
      if (!controller.signal.aborted) setError(describeError(failure, t('加载评测选项失败')))
    })
    return () => controller.abort()
  }, [assetId])

  async function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || !asset || !weights || !count) return
    const data = new FormData(event.currentTarget)
    setBusy(true)
    setError('')
    try {
      const result = await request<{ items: EvaluationRun[] }>(evaluationPath, {
        method: 'POST',
        body: {
          lora_asset_id: asset.id,
          val_prompt_set_id: setId,
          val_cache_id: snapshot?.id,
          weights,
          width: Number(data.get('width')),
          height: Number(data.get('height')),
          inference_steps: 6,
          cfg_scale: 1,
          trainer_image_id: data.get('image') || undefined,
          node_mode: data.get('node_mode') || 'auto',
        },
      })
      onCreated(result.items)
    } catch (failure) {
      setError(describeError(failure, t('提交评测失败')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('新建 LoRA 独立评测')} titleIcon={Columns2} className="eval-create" busy={busy} onClose={onClose}>
      <form onSubmit={submit}>
        <fieldset className="dialog-body" disabled={busy}>
          {!options && !error && <div className="inline-loading"><LoaderCircle className="spin" size={18} />{t('加载中…')}</div>}
          {options && (
            <>
              <label className="field">
                {t('LoRA 资产')}
                <select required value={asset?.id ?? ''} onChange={(event) => {
                  const next = options.assets.find((item) => item.id === event.target.value)
                  setAsset(next)
                  setSnapshotId('')
                  setWeightText(suggestedWeight(next))
                }}>
                  {!asset && <option value="">{t('请选择可用的 LoRA')}</option>}
                  {options.assets.map((item) => (
                    <option key={item.id} value={item.id}>{item.name} · {item.version} · {item.sha256.slice(0, 8)}</option>
                  ))}
                </select>
                {asset?.trigger_word && <span className="field-help">{t('触发词「{0}」需包含在验证词中。', asset.trigger_word)}</span>}
              </label>
              {!options.assets.length && <a className="text-link" href="#/training/loras" onClick={onClose}>{t('暂无可用资产，前往 LoRA 管理')}</a>}
              <label className="field">
                {t('验证词集合')}
                <select required value={setId} onChange={(event) => {
                  setSetId(event.target.value)
                  setSnapshotId('')
                }}>
                  {options.sets.map((set) => <option key={set.id} value={set.id}>{t('{0} · {1} 条', set.name, set.items.length)}</option>)}
                </select>
              </label>
              {snapshots.length > 0 && (
                <label className="field">
                  {t('验证词来源')}
                  <select value={snapshotId} onChange={(event) => setSnapshotId(event.target.value)}>
                    <option value="">{t('当前集合 · 自动复用单条缓存')}</option>
                    {snapshots.map((cache) => (
                      <option key={cache.id} value={cache.id}>
                        {t('旧版整组 · {0} 条 · {1} · {2}', cache.item_count, formatDate(cache.created_at), cache.id)}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {snapshot ? (
                <p className="field-help scan-warning">{t('使用旧缓存保存的 {0} 条提示词和当时的 Seed，不包含集合后续修改。', count)}</p>
              ) : (
                <p className="field-help">{t('沿用集合中的 Seed。相同提示词复用已有编码，缺失的编码会自动补齐。')}</p>
              )}
              {!options.sets.length && <a className="text-link" href="#/training-data/validation" onClick={onClose}>{t('前往新建验证词集合')}</a>}

              <div className="field">
                <div className="field-label-row">
                  <label htmlFor="eval-weights">{t('LoRA 权重')}</label>
                  <button type="button" className="button-reset text-link" onClick={() => setWeightText('0, 0.5, 1')}>{t('对比 0 / 0.5 / 1')}</button>
                </div>
                <input id="eval-weights" required placeholder={t('例如 0, 0.7, 0.9')} value={weightText}
                  onChange={(event) => setWeightText(event.target.value)} aria-invalid={!weights} />
                <span className={weights ? 'field-help' : 'field-help scan-warning'}>
                  {t('权重范围 0 到 1，0 为基模。用逗号分隔，最多 {0} 个不同的权重。', maxWeights)}
                </span>
              </div>
              <div className="eval-dimensions">
                <label className="field">{t('宽度（px）')}<input name="width" type="number" min="256" max="4096" step="32" defaultValue="1920" required /></label>
                <label className="field">{t('高度（px）')}<input name="height" type="number" min="256" max="4096" step="32" defaultValue="1088" required /></label>
              </div>
              <p className="field-help">{t('宽高为 32 的倍数。MiniMax H3 使用 6 步采样，CFG 固定为 1。')}</p>
              <label className="field">
                {t('生成节点')}
                <select name="node_mode" defaultValue="auto">
                  <option value="auto">{t('自动（优先双机）')}</option>
                  <option value="single">{t('单机（仅 Master）')}</option>
                  <option value="dual">{t('双机（需要在线 Worker）')}</option>
                </select>
                <span className="field-help">{t('每张图由一个节点独立生成。仅一张时使用 Master。')}</span>
              </label>
              <label className="field">
                {t('推理镜像')}
                <select name="image" defaultValue="">
                  <option value="">{t('使用默认镜像')}</option>
                  {options.images.map((item) => <option value={item.id} key={item.id}>{item.image_ref}</option>)}
                </select>
              </label>
            </>
          )}
          {error && <Notice>{error}</Notice>}
        </fieldset>
        <footer className="dialog-actions">
          {weights && count > 0 && <span className="field-help eval-estimate">{t('{0} 批 · 共 {1} 张', weights.length, count * weights.length)}</span>}
          <button type="button" className="button secondary" onClick={onClose} disabled={busy}>{t('取消')}</button>
          <button type="submit" className="button primary" disabled={busy || !asset || !count || !weights}>
            {busy ? t('提交中…') : t('开始评测')}
          </button>
        </footer>
      </form>
    </Dialog>
  )
}
