import { t } from '../i18n'
import { useCallback, useEffect, useState, type SubmitEvent } from 'react'
import { Database, Images, LoaderCircle, SlidersHorizontal } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, formatDate, Notice } from '../components'
import {
  evaluationCaches, evaluationInput, evaluationModels, evaluationPath, evaluationSeed, evaluationSources, groupOptions,
  matchesBase, maxSeed, maxWeights,
  type EvaluationCheckpoint, type EvaluationRun, type SeedMode, type WeightSource,
} from './evaluations'
import type { LocalModel, LoraAsset, Plugins, TrainerImage, TrainingCache, ValPromptSet } from './types'
import { isCurrentManifest } from './validationManifests'
import { FrozenTrigger, triggerLabel, triggerRequest, ValidationTrigger } from './CacheTrigger'
import { modeLabel } from './validationImages'
import { GuidanceFields, guidanceParams, useGenerationImage, type GenerationMode } from './GenerationFields'
import './evaluation-form.css'

type Options = {
  models: ReturnType<typeof evaluationModels>
  published: WeightSource[]
  training: WeightSource[]
  sets: ValPromptSet[]
  images: TrainerImage[]
  caches: TrainingCache[]
}

interface Props {
  assetId: string
  onClose: () => void
  onCreated: (runs: EvaluationRun[]) => void
}

interface WeightSourceFieldProps {
  options: Pick<Options, 'published' | 'training'>
  source?: WeightSource
  batch?: boolean
  onChange: (source?: WeightSource) => void
}

export function WeightSourceField({ options: { published, training }, source, batch, onChange }: WeightSourceFieldProps) {
  const empty = !published.length && !training.length
  const checkpoint = !!source && 'checkpoint_id' in source.input
  const choices = checkpoint ? training : published
  return (
    <div className="field">
      <span id="eval-weight-type">{batch ? t('权重类型') : t('LoRA（可选）')}</span>
      <div className={`eval-seed-modes eval-weight-modes${batch ? ' eval-job-modes' : ''}`} role="radiogroup" aria-labelledby="eval-weight-type">
        {!batch && (
          <label>
            <input type="radio" name="weight_type" value="base" checked={!source} onChange={() => onChange()} />
            <span>{t('仅基模')}</span>
          </label>
        )}
        <label>
          <input type="radio" name="weight_type" value="asset" disabled={!published.length}
            checked={!!source && !checkpoint} onChange={() => onChange(published[0])} />
          <span>{t('已发布的 LoRA')}</span>
        </label>
        <label>
          <input type="radio" name="weight_type" value="checkpoint" disabled={!training.length}
            checked={checkpoint} onChange={() => onChange(training[0])} />
          <span>{t('训练 Checkpoint')}</span>
        </label>
      </div>
      {source ? (
        <select name="weight_source" required title={source.label} value={source.key}
          aria-label={checkpoint ? t('训练 Checkpoint') : t('LoRA 资产')}
          aria-describedby={checkpoint ? 'eval-checkpoint-help' : undefined}
          onChange={(event) => {
            const next = choices.find((item) => item.key === event.target.value)
            if (next) onChange(next)
          }}>
          {choices.map((item) => <option key={item.key} value={item.key}>{item.label}</option>)}
        </select>
      ) : (
        <span className="field-help">{batch
          ? empty ? t('暂无可用权重') : t('DPO 素材组需要选择 LoRA 或训练 Checkpoint。')
          : t('使用基座模型直接生成，不加载 LoRA。')}</span>
      )}
      {checkpoint && <span id="eval-checkpoint-help" className="field-help">
        {t('直接读取原始训练权重，不生成转换文件。重试时需保留原文件。')}
      </span>}
      {source?.triggerWord && <span className="field-help">{t('权重触发词「{0}」', source.triggerWord)}</span>}
    </div>
  )
}

type SeedDraft = { mode: SeedMode; text: string }

export function SeedField({ value, onChange, perPrompt }: {
  value: SeedDraft
  onChange: (next: SeedDraft) => void
  perPrompt?: string
}) {
  const batch = perPrompt !== undefined
  if (batch && Number(perPrompt) !== 1) return null
  const modes: SeedMode[] = batch ? ['random', 'fixed'] : ['cached', 'fixed', 'random']
  const valid = !!evaluationSeed(value.mode, value.text)
  return (
    <div className="field">
      <span id="eval-seed-label">{t('种子模式')}</span>
      <div className={batch ? 'eval-seed-modes eval-job-modes' : 'eval-seed-modes'} role="radiogroup" aria-labelledby="eval-seed-label">
        {modes.map(mode => (
          <label key={mode}>
            <input type="radio" name="seed_mode" value={mode} checked={value.mode === mode}
              onChange={() => onChange({ ...value, mode })} />
            <span>{mode === 'cached' ? t('沿用原值') : mode === 'fixed' ? t('固定种子') : t('随机种子')}</span>
          </label>
        ))}
      </div>
      {value.mode === 'fixed' && (
        <input name="seed" type="text" inputMode="numeric" required value={value.text}
          onChange={event => onChange({ ...value, text: event.target.value })}
          aria-label={t('固定种子')} aria-describedby="eval-seed-help" aria-invalid={!valid} />
      )}
      <span id="eval-seed-help" className={valid ? 'field-help' : 'field-help scan-warning'}>
        {!valid ? t('请输入 0 到 {0} 之间的整数。', maxSeed)
          : value.mode === 'fixed' ? t('所有提示词使用同一个种子。')
          : value.mode === 'random' ? t('每条提示词随机取值。对比不同权重或重试时，沿用同一组种子。')
          : t('沿用每条提示词保存的种子。')}
      </span>
    </div>
  )
}

function cacheName(cache: TrainingCache, set: ValPromptSet) {
  const shape = cache.image_conditioning
  const kind = cache.id.startsWith('vc_') ? t('旧版整组')
    : isCurrentManifest(cache, set) ? t('当前清单') : t('历史清单')
  return [
    t('{0} · {1} 条', set.name, cache.prompts_snapshot?.length),
    triggerLabel(cache.trigger_word),
    ...(shape ? [`${t('图像验证')} ${shape.width}×${shape.height}`] : []), kind, cache.text_encoder_precision,
    formatDate(cache.created_at), cache.id,
  ].join(' · ')
}

export default function EvaluationDialog({ assetId, onClose, onCreated }: Props) {
  const [options, setOptions] = useState<Options | null>(null)
  const [modelId, setModelId] = useState('')
  const [source, setSource] = useState<WeightSource>()
  const [promptSourceId, setPromptSourceId] = useState('')
  const [imageId, setImageId] = useState('')
  const [weightText, setWeightText] = useState('')
  const [batch, setBatch] = useState(false)
  const [mode, setMode] = useState<GenerationMode>('auto')
  const [scale, setScale] = useState<string>()
  const [negative, setNegative] = useState('')
  const [perPrompt, setPerPrompt] = useState('4')
  const [seed, setSeed] = useState<SeedDraft>({ mode: 'cached', text: '42' })
  const [batchSeed, setBatchSeed] = useState<SeedDraft>({ mode: 'random', text: '42' })
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const model = options?.models.find(item => item.id === modelId)
  const published = options?.published.filter(item => matchesBase(item, model)) ?? []
  const training = options?.training.filter(item => matchesBase(item, model)) ?? []
  const input = evaluationInput(model, source, weightText, batch)
  const weights = input?.weights
  const profile = model?.profile
  const defaults = profile?.defaults
  const cfg = scale ?? defaults?.validation_cfg ?? 1
  const guidance = guidanceParams(cfg, negative, profile)
  const qwen = profile?.id === 'qwen_image_21'
  const active = options?.images ?? []
  const pinned = active.find(i => i.id === imageId) ?? active.find(i => i.is_default)
  const probe = useGenerationImage(profile, pinned, batch ? 'batch' : 'evaluation', mode)
  const verified = qwen ? { profileId: profile.id, imageId: pinned?.id, encoderDigest: probe.encoderDigest } : undefined
  const choices = options ? evaluationCaches(options.caches, model?.id, options.sets, active, batch, verified) : []
  const selection = choices.find(({ cache }) => cache.id === promptSourceId)
  const condition = selection?.cache.image_conditioning
  const incompatibleGuidance = !!condition && condition.negative_prompt !==
    (Number(cfg) > 1 ? guidance?.negative_prompt ?? '' : null)
  const set = selection?.set ?? options?.sets.find((item) => `set:${item.id}` === promptSourceId)
  const count = selection?.cache.prompts_snapshot?.length ?? set?.items.length ?? 0
  const images = qwen ? active : selection?.images ?? active
  const image = qwen ? pinned : images.find((item) => item.id === imageId) ?? images.find((item) => item.is_default) ?? images[0]
  const mismatched = !!selection && !selection.images.some(i => i.id === image?.id)
  const group = batch ? groupOptions(promptSourceId, perPrompt, batchSeed.mode, batchSeed.text) : null
  const generation = batch ? group : evaluationSeed(seed.mode, seed.text)
  const align = profile?.capabilities?.resolution_multiple ?? 32
  const supported = profile?.capabilities?.tasks.includes(batch ? 'batch' : 'evaluation') !== false
  const canSubmit = supported && !busy && !!input && !!set && count > 0 && !!image && !!generation &&
    !!guidance && !incompatibleGuidance && !probe.blocked && !mismatched && (!batch || !!selection)

  function selectPrompts(id: string) {
    setPromptSourceId(id)
    const next = choices.find(c => c.cache.id === id)?.cache.image_conditioning
    if (next) {
      setNegative(next.negative_prompt ?? '')
      setScale(next.negative_prompt === null ? '1' : String(Number(cfg) > 1 ? cfg : Math.max(2, defaults?.validation_cfg ?? 1)))
    }
  }

  const selectWeight = useCallback((next?: WeightSource) => {
    setSource(next)
    setWeightText(next?.weight ?? '')
    setError('')
  }, [])

  const selectModel = useCallback((id: string, next?: WeightSource) => {
    setModelId(id)
    selectWeight(next)
    setPromptSourceId('')
    setImageId('')
    setScale(undefined)
    setNegative('')
  }, [selectWeight])

  useEffect(() => {
    const controller = new AbortController()
    const list = <T,>(path: string) => request<{ items: T[] }>(path, { signal: controller.signal })
    Promise.all([
      list<LoraAsset>('/loras/assets'), list<ValPromptSet>('/training/val-prompt-sets'), list<TrainerImage>('/training/images'),
      list<TrainingCache>('/training/caches?cache_type=val_prompt'),
      list<EvaluationCheckpoint>(`${evaluationPath}/checkpoints`),
      request<Plugins>('/training/plugins', { signal: controller.signal }),
      list<LocalModel>('/training/models'),
    ]).then(([loras, prompts, trainers, caches, checkpoints, plugins, local]) => {
      if (controller.signal.aborted) return
      const images = trainers.items.filter((item) => item.status === 'active' && item.backend_id === 'diffsynth_studio')
      const { published, training, initial } = evaluationSources(loras.items, checkpoints.items, assetId, plugins.models)
      const models = evaluationModels(local.items, plugins.models)
      const linked = initial && models.find(item => matchesBase(initial, item))
      setOptions({ published, training, sets: prompts.items, images, caches: caches.items, models })
      selectModel(linked?.id ?? '', linked ? initial : undefined)
      if (assetId && !linked) setError(t('所选 LoRA 或其基座模型不可用，请重新选择。'))
    }).catch((failure) => {
      if (!controller.signal.aborted) setError(describeError(failure, t('加载评测选项失败')))
    })
    return () => controller.abort()
  }, [assetId, selectModel])

  async function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!canSubmit) return
    const data = new FormData(event.currentTarget)
    setBusy(true)
    setError('')
    try {
      const result = await request<{ items: EvaluationRun[] }>(evaluationPath, {
        method: 'POST',
        body: {
          ...input,
          val_prompt_set_id: set.id,
          val_cache_id: selection?.cache.id,
          ...(!selection && triggerRequest(data)),
          ...generation,
          width: Number(data.get('width')),
          height: Number(data.get('height')),
          inference_steps: Number(data.get('inference_steps')),
          ...guidance,
          trainer_image_id: image.id,
          node_mode: mode,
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
    <Dialog title={t('新建验证任务')} titleIcon={Images} className="eval-create" busy={busy} onClose={onClose}>
      <form onSubmit={submit}>
        <div className="eval-fields">
          <fieldset className="dialog-body" disabled={busy}>
            {!options && !error && <div className="inline-loading"><LoaderCircle className="spin" size={18} />{t('加载中…')}</div>}
            {options && (
              <div className="eval-seed-modes eval-job-modes" role="radiogroup" aria-label={t('任务类型')}>
                <label>
                  <input type="radio" name="type" value="evaluation" checked={!batch} onChange={() => setBatch(false)} />
                  <span>{t('普通验证')}</span>
                </label>
                <label>
                  <input type="radio" name="type" value="batch" checked={batch} onChange={() => {
                    if (!promptSourceId.startsWith('vc2_')) setPromptSourceId('')
                    setBatch(true)
                  }} />
                  <span>{t('批量生成 · DPO 素材组')}</span>
                </label>
              </div>
            )}
            {options && (
              <div className="eval-form-columns">
                <section className="eval-form-group">
                  <h3><Database size={16} aria-hidden="true" />{t('验证资源')}</h3>
                  <label className="field">
                    {t('基座模型')}
                    <select name="base_model_id" required disabled={!options.models.length}
                      value={modelId} title={model && `${model.display_name} · ${model.profile.display_name} · ${model.id}`}
                      onChange={event => selectModel(event.target.value)}>
                      <option disabled value="">{options.models.length ? t('请选择基座模型') : t('暂无可用的基座模型')}</option>
                      {options.models.map(item => (
                        <option key={item.id} value={item.id}>
                          {item.display_name}{item.display_name !== item.profile.display_name && ` · ${item.profile.display_name}`} · {item.id}
                        </option>
                      ))}
                    </select>
                  </label>
                  {!options.models.length && (
                    <a className="text-link" href="#/training-models" onClick={onClose}>{t('去绑定本地模型')}</a>
                  )}
                  {model && <WeightSourceField options={{ published, training }} source={source} batch={batch} onChange={selectWeight} />}
                  {batch && model && !published.length && !training.length && (
                    <a className="text-link" href="#/training" onClick={onClose}>{t('前往训练任务')}</a>
                  )}
                  <label className="field">
                    {t('提示词缓存')}
                    <select name="prompt_source" required disabled={!model || !options.sets.length} value={promptSourceId}
                      title={selection && cacheName(selection.cache, selection.set)} onChange={(event) => selectPrompts(event.target.value)}>
                      <option value="" disabled>{t('请选择提示词缓存')}</option>
                      {choices.length > 0 && (
                        <optgroup label={t('已就绪')}>
                          {choices.map(({ cache, set, images }) => (
                            <option key={cache.id} value={cache.id} disabled={!images.length}>
                              {!images.length && `${t('缺少兼容镜像')} · `}{cacheName(cache, set)}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {!batch && options.sets.length > 0 && (
                        <optgroup label={t('按集合自动准备')}>
                          {options.sets.map((item) => (
                            <option key={item.id} value={`set:${item.id}`}>{t('{0} · {1} 条', item.name, item.items.length)}
                              {item.kind === 'image' ? ` · ${t('图像验证')}` : ' · T2I'}</option>
                          ))}
                        </optgroup>
                      )}
                    </select>
                    {set && <span className="field-help">{selection
                      ? t('使用缓存保存的提示词，集合的后续修改不会生效。') : t('复用已有编码，自动补齐缺失的提示词缓存。')}</span>}
                    {mismatched && !probe.blocked && <span className="field-help scan-warning">{t('当前镜像无法读取此清单，请更换镜像或验证词缓存。')}</span>}
                    {set?.kind === 'image' && <span className="field-help">
                      {[...new Set(selection
                        ? selection.cache.prompts_snapshot?.map(p => modeLabel(p.mode!, p.image_sha256s?.length ?? 0))
                        : set.items.map(p => modeLabel(p.mode!, p.images?.length ?? 0)))].join(' · ')}
                      {condition && <> · {t('使用缓存时固定尺寸和负向条件。')}</>}
                    </span>}
                    {batch && condition && <span className="field-help scan-warning">{t('图像候选可供评测，暂不支持导出为 DPO 训练集。')}</span>}
                    {incompatibleGuidance && <span className="field-help scan-warning">{t('负向条件与缓存不匹配，请重新选择缓存或按集合自动准备。')}</span>}
                  </label>
                  {selection ? <FrozenTrigger cache={selection.cache} expected={source?.triggerWord ?? ''} />
                    : set && <ValidationTrigger set={set} automatic={source?.triggerWord ?? ''} />}
                  {batch && !selection && options.sets.length > 0 && (
                    <a className="text-link" href="#/training-data/validation" onClick={onClose}>
                      {t('仅支持已就绪的 v2 清单，前往验证集合准备缓存')}
                    </a>
                  )}
                  {!options.sets.length && <a className="text-link" href="#/training-data/validation" onClick={onClose}>{t('前往新建验证词集合')}</a>}
                  <label className="field">
                    {t('生成节点')}
                    <select name="node_mode" value={mode} onChange={e => setMode(e.target.value as GenerationMode)}>
                      <option value="auto">{t('自动（优先双机）')}</option>
                      <option value="single">{t('单机（仅 Master）')}</option>
                      <option value="dual">{t('双机（需要在线 Worker）')}</option>
                    </select>
                    <span className="field-help">{t('每张图由一个节点独立生成。仅一张时使用 Master。')}</span>
                  </label>
                  <label className="field">
                    {t('推理镜像')}
                    <select name="image" required value={image?.id ?? ''} title={image?.image_ref}
                      disabled={!model || !images.length} onChange={(event) => setImageId(event.target.value)}>
                      {!image && <option value="" disabled>{images.length ? t('请选择可用的训练镜像。') : t('缺少兼容镜像')}</option>}
                      {images.map((item) => <option value={item.id} key={item.id}>
                        {item.is_default ? `${t('默认')} · ` : ''}{item.image_ref}
                      </option>)}
                    </select>
                    {qwen && <span className="field-help" role="status">{probe.message ?? t('已核验节点镜像和验证词编码版本。')}</span>}
                    {!qwen && selection?.cache.id.startsWith('vc2_') && <span className="field-help">{t('推理镜像将自动匹配此缓存的编码环境。')}</span>}
                  </label>
                  {(!images.length || (!probe.blocked && choices.some((item) => !item.images.length))) && (
                    <a className="text-link" href="#/training-cluster" onClick={onClose}>{t('前往集群镜像管理')}</a>
                  )}
                </section>

                <section className="eval-form-group">
                  <h3><SlidersHorizontal size={16} aria-hidden="true" />{t('通用参数')}</h3>
                  {source && (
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
                  )}
                  {batch && (
                    <label className="field">
                      {t('每条提示词生成张数')}
                      <input type="number" name="images_per_prompt" min="1" max="32" step="1" required value={perPrompt}
                        onChange={(event) => setPerPrompt(event.target.value)} />
                      <span className="field-help">{t('每词 1–32 张，每个权重创建一组。每词 1 张时可固定种子，多张时使用不同的随机种子。重试沿用原种子。')}</span>
                      {Number(perPrompt) === 1 && <span className="field-help" role="status">
                        {t('只生成 1 张时，需添加修复图并给原图和修复图打不同的分数，才能导出偏好对。')}
                      </span>}
                    </label>
                  )}
                  {batch ? <SeedField value={batchSeed} onChange={setBatchSeed} perPrompt={perPrompt} />
                    : <SeedField value={seed} onChange={setSeed} />}
                  <div key={modelId} className="eval-dimensions">
                    <label className="field">{t('宽度（px）')}<input key={condition?.width ?? 'free'} name="width" type="number" min="256" max="4096" step={align}
                      readOnly={!!condition} defaultValue={condition?.width ?? defaults?.validation_width ?? 1920} required /></label>
                    <label className="field">{t('高度（px）')}<input key={condition?.height ?? 'free'} name="height" type="number" min="256" max="4096" step={align}
                      readOnly={!!condition} defaultValue={condition?.height ?? defaults?.validation_height ?? 1088} required /></label>
                    <label className="field">{t('推理步数')}<input name="inference_steps" type="number" min="1" max="100" step="1" defaultValue={defaults?.validation_steps ?? 6} required /></label>
                    <span className="field-help">{supported
                      ? t('宽高为 {0} 的倍数。默认 CFG 为 {1}。', align, defaults?.validation_cfg ?? 1)
                      : t('当前模型不可用于所选任务，请检查模型插件和训练端版本。')}</span>
                  </div>
                  {profile && <GuidanceFields profile={profile} scale={cfg} negative={negative}
                    onScale={setScale} onNegative={setNegative} />}
                </section>
              </div>
            )}
            {error && <Notice>{error}</Notice>}
          </fieldset>
        </div>
        <footer className="dialog-actions">
          {weights && count > 0 && (!batch || group) && <span className="field-help eval-estimate">
            {batch && group
              ? t('{0} 组 × {1} 条词 × {2} 张 · 共 {3} 张', weights.length, count, group.images_per_prompt, weights.length * count * group.images_per_prompt)
              : t('{0} 批 · 共 {1} 张', weights.length, count * weights.length)}
          </span>}
          <button type="button" className="button secondary" onClick={onClose} disabled={busy}>{t('取消')}</button>
          <button type="submit" className="button primary" disabled={!canSubmit}>
            {busy ? t('提交中…') : t('开始生成')}
          </button>
        </footer>
      </form>
    </Dialog>
  )
}
