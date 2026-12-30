import { t } from '../i18n'
import { useEffect, useState, type SubmitEvent } from 'react'
import { Database, FolderOpen, Image, Server, SlidersHorizontal } from 'lucide-react'
import { describeError, request } from '../api'
import { basename, Dialog, formatBytes, formatDate, Notice } from '../components'
import DirectoryPicker from '../DirectoryPicker'
import BatchFields, { useTrainingBatch } from './BatchFields'
import DpoFields, { DpoInputs, useDpoCheckpoints } from './DpoFields'
import {
  availableTrainCaches, cachesForObjective, dpoBatchDefaults, dpoBatchPlan, matchingValidationCaches, modelFormDefaults,
  defaultMaskRatio, defaultValidationCache, trainingJobRequest, validationForm, versionsForCache,
  type Adapters, type JobForm, type TrainJob, type FormObjective,
} from './jobs'
import type { TrainingCache, TrainingData } from './types'
import { datasetLabel } from './preferenceDatasets'
import { isCurrentManifest } from './validationManifests'
import { FrozenTrigger, triggerLabel } from './CacheTrigger'
import { ValidationInputs } from './ValidationInputs'
import { modeLabel } from './validationImages'
import { mossProfile, requiresImageProbe } from './modelProfiles'
import { GuidanceFields, guidanceParams, useGenerationImage } from './GenerationFields'
import GenerationResolution from './GenerationResolution'
import { closestTier } from './generationSizes'
import './create-job.css'

const TIMESTEP_WEIGHTING_LABELS: Record<string, string> = {
  get pdd_balanced() { return t('pdd_balanced（推荐）') },
  get uniform() { return t('uniform（等权）') },
  get bell() { return t('bell（钟形）') },
  get detail_focus() { return t('detail_focus（细节）') },
}

interface CreateJobProps extends Pick<TrainingData, 'cluster' | 'caches' | 'datasets' | 'plugins' | 'valPromptSets' | 'images'> {
  draft: Partial<JobForm>
  onClose: () => void
  onCreated: (id: string) => void
}

export default function CreateJobDialog({ draft, cluster, caches, datasets = [], valPromptSets, plugins, images = [], onClose, onCreated }: CreateJobProps) {
  const readyValCaches = caches.filter((c) => c.cache_type === 'val_prompt' && c.status === 'ready')
  const sets = new Map(valPromptSets.map((set) => [set.id, set]))
  const current = new Set(readyValCaches.filter((c) => isCurrentManifest(c, sets.get(c.val_prompt_set_id ?? ''))).map((c) => c.id))
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [trainingAdapters, setTrainingAdapters] = useState<Adapters>({ recommended_dir: '', items: [] })
  const [customAdapterMode, setCustomAdapterMode] = useState(false)
  const [showAdapterPicker, setShowAdapterPicker] = useState(false)
  const profileFor = (cache?: TrainingCache) => plugins.models?.find(m => m.id === cache?.model_profile_id)
  const trainable = availableTrainCaches(caches, plugins.models)
  function supportedCaches(objective: FormObjective) {
    const children = draft.init_checkpoint_id && draft.source_model_id
    return cachesForObjective(trainable, objective, datasets).filter(c => !children || c.model_id === draft.source_model_id)
  }
  const activeImages = images.filter(i => i.status === 'active')
  function makeForm(objective: FormObjective, initial: Partial<JobForm> = {}): JobForm {
    const readyTrainCaches = supportedCaches(objective)
    const initialCache = initial.train_cache_id
      ? readyTrainCaches.find((c) => c.id === initial.train_cache_id)
      : readyTrainCaches[0]
    const dpo = objective !== 'sft'
    const profile = profileFor(initialCache)
    const defaults = modelFormDefaults(profile)
    const versions = versionsForCache(initialCache, datasets)
    const version = initial.preference_version_id != null
      ? versions.find(v => v.id === initial.preference_version_id) : versions[0]
    const multiNode = plugins.backends.find((b) => b.id === initialCache?.backend_id)?.capabilities?.supports_multi_node !== false
    const workerReady = !cluster?.agent_online || cluster.nodes.some(n => n.node_id === 'spark-1' && n.online)
    const batchDefaults = dpoBatchDefaults(version?.pair_count ?? 0, initial.dual_node ?? (multiNode && workerReady))
    const pinImage = !!profile && requiresImageProbe(profile.id)
    const dpoName = `${pinImage ? profile.display_name : 'H3'}_${objective === 'mask_dpo' ? 'Mask-DPO' : 'Flow-DPO'}`
    return {
      objective,
      preference_version_id: version?.id ?? '',
      dpo_mode: 'low_memory',
      dpo_beta: 1000,
      dpo_timestep_sampling: 'uniform',
      dpo_anchor_ratio: 0,
      ...(objective === 'mask_dpo' ? { dpo_mask_ratio: defaultMaskRatio } : {}),
      display_name: dpo ? dpoName : pinImage
        ? `${profile.display_name} LoRA` : t('H3二次元_720p_r32'),
      train_cache_id: initialCache?.id ?? '',
      trainer_image_id: pinImage ? activeImages.find(i => i.backend_id === initialCache?.backend_id && i.is_default)?.id : undefined,
      auto_validation: initial.val_cache_id == null,
      val_cache_id: '',
      backend_id: initialCache?.backend_id || plugins.backends?.[0]?.id || 'diffsynth_studio',
      dual_node: dpo ? batchDefaults.dual_node : multiNode && (!pinImage || (workerReady && (initialCache?.item_count ?? 0) >= 2)),
      parallel_generation: false,
      parent_job_id: null,
      init_checkpoint_id: null,
      training_adapter: '',
      training_adapter_strength: 1,
      ...defaults,
      learning_rate: dpo ? 1e-6 : defaults.learning_rate,
      lr_scheduler: 'cosine',
      timestep_weighting: dpo ? 'uniform' : defaults.timestep_weighting,
      epochs: dpo ? 1 : 3,
      micro_batch_size: 1,
      gradient_accumulation_steps: dpo ? batchDefaults.gradient_accumulation_steps : 4,
      save_every_steps: dpo ? 16 : 37,
      eval_every_steps: dpo ? 32 : 37,
      caption_dropout: dpo ? 0 : 0.08,
      ...initial,
    }
  }

  const [jobForm, setJobForm] = useState(() => makeForm(draft.objective ?? 'sft', draft))
  const [forms, setForms] = useState<Partial<Record<FormObjective, JobForm>>>({})
  const isDpo = jobForm.objective !== 'sft'
  const masked = jobForm.objective === 'mask_dpo'
  const readyTrainCaches = supportedCaches(jobForm.objective)
  function selectObjective(objective: FormObjective) {
    // Keep explicit edits and immutable version selections isolated across objectives.
    setForms(prev => ({ ...prev, [jobForm.objective]: jobForm }))
    const sameModel = supportedCaches(objective).find(c => c.model_id === trainCache?.model_id)
    setJobForm(forms[objective] ?? makeForm(objective, sameModel ? { train_cache_id: sameModel.id } : {}))
    setCustomAdapterMode(false)
    setError('')
  }

  // Refreshes can invalidate either cache while this dialog is open.
  const trainCache = readyTrainCaches.find((c) => c.id === jobForm.train_cache_id)
  const profile = profileFor(trainCache)
  const capabilities = profile?.capabilities
  const weightingOptions = capabilities?.timestep_weightings ?? Object.keys(TIMESTEP_WEIGHTING_LABELS)
  const alignment = capabilities?.resolution_multiple ?? 32
  const showAdapter = !isDpo && capabilities?.training_adapter !== false
  const strict = !!profile && requiresImageProbe(profile.id)
  const targets = strict && !capabilities?.custom_target_modules ? profile.defaults?.target_modules : undefined
  const selectedTargets = jobForm.target_modules ?? targets ?? []
  const badTargets = !isDpo && !!targets && (!selectedTargets.length || selectedTargets.some(m => !targets.includes(m)))
  const inherited = !!jobForm.init_checkpoint_id
  const trainingImages = activeImages.filter(i => i.backend_id === jobForm.backend_id &&
    (!trainCache?.cache_schema_version || (i.cache_schema_version ?? 'v1') === trainCache.cache_schema_version))
  const image = trainingImages.find(i => i.id === jobForm.trainer_image_id)
  const staleImage = !!jobForm.trainer_image_id && !image
  const activeBackend = plugins.backends.find((b) => b.id === jobForm.backend_id)
  const supportsMultiNode = activeBackend?.capabilities?.supports_multi_node !== false
  // Versioned DPO jobs still need the image probe to match validation encodings.
  // Pair counts and accumulation windows are checked separately below.
  const batchImage = strict || jobForm.trainer_image_id ? image : trainingImages.find(i => i.is_default)
  const batch = useTrainingBatch(jobForm, isDpo && !strict ? undefined : trainCache, cluster, supportsMultiNode, batchImage,
    isDpo ? [1] : capabilities?.micro_batch_sizes)
  const encoderDigest = strict ? batch.encoderDigest : batchImage?.image_digest
  const valCaches = matchingValidationCaches(readyValCaches, trainCache, encoderDigest)
  const versions = versionsForCache(trainCache, datasets)
  const version = versions.find(v => v.id === jobForm.preference_version_id)
  const checkpoints = useDpoCheckpoints(isDpo ? trainCache?.model_id : undefined)
  const referenceId = jobForm.dpo_checkpoint_id || version?.source_checkpoint_id
  const expectedTrigger = (isDpo ? checkpoints.items?.find(c => c.id === referenceId)
    : datasets.find(d => d.id === trainCache?.dataset_id))?.trigger_word ?? ''
  const valCacheId = jobForm.auto_validation ? defaultValidationCache(valCaches, current, expectedTrigger)?.id ?? '' : jobForm.val_cache_id
  const valCache = valCaches.find(c => c.id === valCacheId)
  const condition = valCache?.image_conditioning
  const staleValidation = !!valCacheId && !valCache
  function trainCacheLabel(c: TrainingCache) {
    const dataset = isDpo && datasets.find(d => d.id === c.dataset_id)
    const name = dataset ? datasetLabel(dataset) : undefined
    return [name, profileFor(c)?.display_name, t('{0} ({1} · {2} 张)', c.id, c.resolution_profile, c.item_count)].filter(Boolean).join(' ')
  }
  function valCacheLabel(c: TrainingCache) {
    const name = sets.get(c.val_prompt_set_id ?? '')?.name ?? c.val_prompt_set_id
    const status = current.has(c.id) ? t('当前清单') : c.cache_key?.startsWith('vpm2_') ? t('历史清单') : t('旧版整组')
    const cfg = c.image_conditioning
    const prefix = cfg ? `${t('图像验证')} ${cfg.width}×${cfg.height}${cfg.negative_prompt === null ? '' : ' CFG>1'}` : 'T2I'
    return `${prefix} · ${triggerLabel(c.trigger_word)} · ${t('{0} · {1} 条 · {2} · {3} · {4}', name, c.item_count, status, formatDate(c.created_at), c.id)}`
  }
  function selectValidationCache(id: string) {
    setJobForm({ ...jobForm, auto_validation: false, val_cache_id: id, image_cfg: undefined })
  }
  const sampling = validationForm(jobForm, valCache)
  const tier = jobForm.val_resolution_tier ?? closestTier(Number(jobForm.val_width), Number(jobForm.val_height))
  const scale = sampling.val_cfg ?? profile?.defaults?.validation_cfg ?? 1
  const guidance = guidanceParams(scale, sampling.negative_prompt ?? '', profile)
  const parallel = !!valCacheId && sampling.parallel_generation
  const needsProbe = !!valCacheId && (profile?.id === mossProfile || parallel || Number(scale) > 1 || !!condition)
  const conditionMismatch = !!condition && condition.negative_prompt !== null && !(Number(scale) > 1)
  const generation = useGenerationImage(profile, image, needsProbe ? 'train_dit' : undefined,
    parallel && jobForm.dual_node ? 'dual' : 'single')
  const imageMismatch = !!generation.encoderDigest && generation.encoderDigest !== batch.encoderDigest
  const invalidParallel = parallel && (capabilities?.parallel_generation === false || (!!capabilities?.parallel_steps?.length &&
    !capabilities.parallel_steps.includes(Number(jobForm.val_steps ?? profile?.defaults?.validation_steps))))
  const plan = dpoBatchPlan(version?.pair_count ?? 0, jobForm.dual_node, batch.gradAccum)
  const beta = Number(jobForm.dpo_beta)
  let dpoError = ''
  if (isDpo) {
    const ratio = Number(jobForm.dpo_anchor_ratio)
    const maskRatio = Number(jobForm.dpo_mask_ratio)
    if (!version || !!version.mask_count !== masked) dpoError = masked
      ? t('请先从「RL 训练集」导出 Mask DPO 数据集，再构建缓存。') : t('请选择就绪的 RL 缓存和对应的配对版本。')
    else if (masked && (jobForm.dpo_mask_ratio === '' || !Number.isFinite(maskRatio) || maskRatio < 0 || maskRatio > 1)) {
      dpoError = t('局部损失比例须在 0 至 1 之间。')
    }
    else if (!referenceId && (strict || version.source_checkpoint_id === null || (version.group_ids?.length ?? 0) > 1)) {
      dpoError = t('请选择用于 DPO 训练的原生 LoRA 检查点。')
    } else if (strict && !checkpoints.items) {
      dpoError = checkpoints.error || t('加载中…')
    } else if (referenceId && checkpoints.items && !checkpoints.items.some(c => c.id === referenceId)) {
      dpoError = t('所选检查点不可用，请重新选择。')
    } else if (batch.error) dpoError = batch.error
    else if (jobForm.dpo_anchor_ratio === '' || !Number.isFinite(ratio) || ratio < 0 || ratio > 1) {
      dpoError = t('正例锚定比例须在 0 至 1 之间。')
    }
    else if (!plan) dpoError = t('偏好对不足一次更新，请减少梯度累积步数或切换为单机。')
    else if (!Number.isFinite(beta) || beta <= 0) dpoError = t('DPO β 必须是大于 0 的有限数。')
  }
  const blocked = busy || !trainCache || batch.blocked || !!dpoError || badTargets || staleImage || staleValidation ||
    generation.blocked || imageMismatch || conditionMismatch || invalidParallel || (!!capabilities?.cfg_scale_range && !guidance)
  const adapterPath = jobForm.training_adapter.trim()
  const knownAdapter = trainingAdapters.items.some((it) => it.path === jobForm.training_adapter)
  const customAdapter = customAdapterMode || (!!jobForm.training_adapter && !knownAdapter)

  function selectTrainCache(id: string) {
    const nextCache = readyTrainCaches.find((c) => c.id === id)
    if (!nextCache) return
    const versions = versionsForCache(nextCache, datasets)
    const nextVersion = versions.find(v => v.id === version?.id) ?? versions[0]
    const changedBase = nextCache.model_id !== (trainCache?.model_id ?? jobForm.source_model_id)
    const priorProfile = trainCache?.model_profile_id ?? jobForm.source_profile_id
    const updates: Partial<JobForm> = { source_model_id: nextCache.model_id, source_profile_id: nextCache.model_profile_id }
    if (changedBase) {
      // Never carry a parent checkpoint, a training adapter or validation inputs to another base.
      updates.parent_job_id = updates.init_checkpoint_id = null
      updates.dpo_checkpoint_id = undefined
      updates.training_adapter = ''
      setCustomAdapterMode(false)
    }
    if (nextCache.model_profile_id !== priorProfile) {
      const next = makeForm(jobForm.objective, { train_cache_id: id })
      const previous = modelFormDefaults(plugins.models?.find(p => p.id === priorProfile))
      for (const key of ['rank', 'alpha', 'learning_rate', 'val_width', 'val_height'] as const) {
        if (jobForm[key] === previous[key]) updates[key] = next[key]
      }
      if (jobForm.display_name === makeForm(jobForm.objective, { train_cache_id: trainCache?.id }).display_name) updates.display_name = next.display_name
      updates.trainer_image_id = next.trainer_image_id
      updates.timestep_weighting = next.timestep_weighting
      updates.target_modules = next.target_modules
      updates.extra_exclude = undefined
      updates.val_steps = next.val_steps
      updates.val_cfg = next.val_cfg
      updates.negative_prompt = undefined
      updates.image_cfg = undefined
      if (nextCache.item_count < 2 && !next.dual_node) updates.dual_node = false
      if (!profileFor(nextCache)?.capabilities?.micro_batch_sizes?.includes(Number(jobForm.micro_batch_size))) updates.micro_batch_size = 1
      updates.parallel_generation = false
    }
    setError('')
    setJobForm({
      ...jobForm,
      ...updates,
      ...(isDpo ? {
        preference_version_id: nextVersion?.id ?? '',
        ...dpoBatchDefaults(nextVersion?.pair_count ?? 0, jobForm.dual_node),
      } : {}),
      train_cache_id: id,
      backend_id: nextCache?.backend_id || jobForm.backend_id,
      val_cache_id: changedBase ? '' : jobForm.val_cache_id,
      auto_validation: jobForm.auto_validation || (changedBase && !!jobForm.val_cache_id),
    })
  }

  useEffect(() => {
    if (!showAdapter) return
    const controller = new AbortController()
    request<Adapters>('/training/training-adapters', { signal: controller.signal })
      .then(setTrainingAdapters)
      .catch(() => { /* A manual path is still usable if discovery fails. */ })
    return () => controller.abort()
  }, [showAdapter])

  async function submitTrainJob(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (blocked) return
    const name = jobForm.display_name.trim()
    const learningRate = Number(jobForm.learning_rate)
    if (!name || name.length > 160) {
      setError(t('实验名称需为 1 到 160 个字符。'))
      return
    }
    if (!(learningRate > 0 && learningRate <= 0.1)) {
      setError(t('学习率需大于 0 且不超过 0.1。'))
      return
    }
    setBusy(true)
    setError('')
    try {
      const created = await request<TrainJob>('/training/jobs', {
        method: 'POST',
        body: trainingJobRequest({ ...sampling, val_resolution_tier: condition ? undefined : tier },
          valCacheId, batch.nodes, profile?.id),
      })
      onCreated(created.id)
    } catch (failure) {
      setError(describeError(failure, t('提交训练任务失败')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <Dialog title={t('新建 DiT 训练')} className="create-job-dialog" onClose={onClose} busy={busy}>
        <form onSubmit={submitTrainJob}>
          <div className="job-scroll" onFocus={event => {
            if (event.target.matches(':focus-visible')) {
              const field = event.target.closest('label') ?? event.target
              field.scrollIntoView({ block: 'nearest', inline: 'nearest' })
            }
          }}>
            <fieldset disabled={busy} className="dialog-body">
              <div className="job-column">
                <h3><Database size={16} aria-hidden="true" />{t('任务与数据')}</h3>
                <div className="training-two-col">
                  <label className="field">
                    {t('训练目标')}
                    <select value={jobForm.objective} onChange={e => selectObjective(e.target.value as FormObjective)}>
                      <option value="sft">{t('SFT · 监督微调')}</option>
                      {!inherited && (isDpo || !strict || supportedCaches('flow_dpo').length > 0) &&
                        <option value="flow_dpo">{t('Flow-DPO · 成对偏好训练')}</option>}
                      {!inherited && (masked || !strict || supportedCaches('mask_dpo').length > 0) &&
                        <option value="mask_dpo">{t('Mask DPO · 局部偏好训练')}</option>}
                    </select>
                  </label>
                  <label className="field">
                    {t('实验名称')}
                    <input
                      value={jobForm.display_name}
                      onChange={(e) => setJobForm({ ...jobForm, display_name: e.target.value })}
                      maxLength={160}
                      required
                    />
                  </label>
                </div>

                {jobForm.init_checkpoint_id && (
                  <div className="task-retry-feedback">
                    <span>{t('继承权重 ')}<code>{jobForm.init_checkpoint_id}</code></span>
                    <span className="field-help">{t('子任务沿用原基座和 LoRA 结构，重新计算步数并初始化优化器。')}</span>
                  </div>
                )}

                <div className="job-caches">
                  <label className="field">
                    {masked ? t('Mask DPO 缓存') : isDpo ? t('RL 缓存') : t('训练缓存')}
                    <select title={trainCache && trainCacheLabel(trainCache)} value={trainCache?.id ?? ''}
                      onChange={(e) => selectTrainCache(e.target.value)} required>
                      {!trainCache && <option value="">{t('请选择就绪缓存')}</option>}
                      {readyTrainCaches.map((c) => (
                        <option key={c.id} value={c.id}>{trainCacheLabel(c)}</option>
                      ))}
                    </select>
                  </label>
                  {isDpo && <DpoInputs form={jobForm} versions={versions} version={version}
                    checkpoints={checkpoints} onChange={setJobForm} />}
                  <label className="field">
                    {t('中途验证集合（可选）')}
                    <select
                      title={valCache && valCacheLabel(valCache)}
                      value={valCacheId}
                      onChange={e => selectValidationCache(e.target.value)}
                      disabled={!valCaches.length && !staleValidation}
                    >
                      <option value="">{valCaches.length || staleValidation ? t('关闭中途验证') : t('暂无匹配的缓存')}</option>
                      {staleValidation && <option value={valCacheId} disabled>{t('验证缓存不可用，请重新选择')}</option>}
                      {valCaches.map((c) => (
                        <option key={c.id} value={c.id}>{valCacheLabel(c)}</option>
                      ))}
                    </select>
                    {valCache && <FrozenTrigger cache={valCache} expected={expectedTrigger} />}
                    {jobForm.auto_validation && !valCache && valCaches.some(c => !c.image_conditioning) &&
                      <span className="field-help scan-warning">{t('没有与触发词匹配的验证缓存。可手选缓存，或先生成一份。')}</span>}
                  </label>
                  {condition && valCache ? (
                    <details className="job-validation-preview">
                      <summary>{[...new Set(valCache.prompts_snapshot?.map(p =>
                        modeLabel(p.mode!, p.image_sha256s!.length)))].join(' · ')} · {t('查看输入图和提示词')}</summary>
                      <ol className="validation-case-list">
                        {valCache.prompts_snapshot?.map((item, i) => <li key={i}>
                          <div><strong>#{i + 1} {item.label}</strong><span>Seed {item.seed_text ?? item.seed}</span></div>
                          <ValidationInputs type="val_cache" id={valCache.id} mode={item.mode} digests={item.image_sha256s} index={i} />
                          <p>{item.text}</p>
                        </li>)}
                      </ol>
                    </details>
                  ) : <a className="text-link" href="#/training-data/validation" target="_blank" rel="noreferrer">
                    {profile?.id === mossProfile ? t('前往验证集合准备文本缓存') : t('前往验证集合准备图像缓存')}
                  </a>}
                </div>

                {(!isDpo || strict) && (strict || trainingImages.length > 0 || staleImage) && (
                  <div className="job-image">
                    <label className="field">
                      {t('训练镜像')}
                      <select title={image && `${image.image_ref} · ${image.image_digest}`} value={jobForm.trainer_image_id ?? ''} required={strict}
                        onChange={e => {
                          setError('')
                          setJobForm({ ...jobForm, trainer_image_id: e.target.value })
                        }}>
                        {!strict && <option value="">{t('使用默认镜像')}</option>}
                        {strict && !image && !staleImage && <option value="" disabled>{t('请选择可用的训练镜像。')}</option>}
                        {staleImage && <option value={jobForm.trainer_image_id} disabled>{t('镜像已不可用，请重新选择')}</option>}
                        {trainingImages.map(i => <option key={i.id} value={i.id}>
                          {i.image_ref} · {i.image_digest.replace(/^sha256:/, '').slice(0, 12)}
                        </option>)}
                      </select>
                    </label>
                    <div className="job-model field-help">
                      <strong>{profile?.display_name ?? t('基座模型')} · BF16</strong>
                      <span>{trainCache?.model_id} · {trainCache?.backend_id}</span>
                      {isDpo && strict && batch.blocked && batch.message && <span role="status">{batch.message}</span>}
                    </div>
                  </div>
                )}

                <h3><Server size={16} aria-hidden="true" />{t('节点与批量')}</h3>
                {isDpo ? (
                  <DpoFields form={jobForm} version={version} singleOnly={!!batch.singleOnly}
                    plan={plan} error={dpoError} onChange={setJobForm} />
                ) : (
                  <BatchFields key={jobForm.train_cache_id} form={jobForm} batch={batch} onChange={setJobForm} />
                )}
              </div>

              <div className="job-column">
                <h3><SlidersHorizontal size={16} aria-hidden="true" />{t('训练参数')}</h3>
                <div className={isDpo ? 'training-two-col' : 'training-three-col'}>
                  {isDpo ? (
                    <label className="field">
                      DPO β
                      <input type="number" required min={0} step="any" value={jobForm.dpo_beta}
                        onChange={e => setJobForm({ ...jobForm, dpo_beta: e.target.value })} />
                    </label>
                  ) : (
                    <>
                      <label className="field">
                        LoRA Rank
                        <input type="number" required min={4} max={256} readOnly={inherited} value={jobForm.rank}
                          onChange={(e) => setJobForm({ ...jobForm, rank: e.target.value })} />
                      </label>
                      <label className="field">
                        LoRA Alpha
                        <input type="number" required min={1} max={256} step="any" readOnly={inherited} value={jobForm.alpha}
                          onChange={(e) => setJobForm({ ...jobForm, alpha: e.target.value })} />
                      </label>
                    </>
                  )}
                  <label className="field">
                    {t('学习率 (LR)')}
                    <input type="number" required min={0} max={0.1} step="any" value={jobForm.learning_rate}
                      onChange={(e) => setJobForm({ ...jobForm, learning_rate: e.target.value })} />
                  </label>
                </div>

                {!isDpo && targets && (
                  <div className="field job-targets" role="group" aria-labelledby="lora-target-label">
                    <span id="lora-target-label">{t('LoRA 目标模块（至少选择一项）')}</span>
                    <div className="job-target-options">
                      {targets.map(target => (
                        <label key={target} className="training-check-row">
                          <input type="checkbox" disabled={inherited} checked={selectedTargets.includes(target)}
                            onChange={e => setJobForm({ ...jobForm, target_modules: targets.filter(m =>
                              m === target ? e.target.checked : selectedTargets.includes(m)) })} />
                          <code>{target}</code>
                        </label>
                      ))}
                    </div>
                    {badTargets && <Notice>{t('请选择此模型支持的 LoRA 目标模块。')}</Notice>}
                  </div>
                )}

                <div className="job-schedule">
                  <label className="field">
                    Epochs
                    <input type="number" required min={1} max={200} value={jobForm.epochs}
                      onChange={(e) => setJobForm({ ...jobForm, epochs: e.target.value })} />
                  </label>
                  <label className="field">
                    {t('LR 调度器')}
                    <select value={jobForm.lr_scheduler} onChange={(e) => setJobForm({ ...jobForm, lr_scheduler: e.target.value })}>
                      <option value="cosine">cosine + warmup</option>
                      <option value="constant_with_warmup">constant_with_warmup</option>
                      <option value="constant">constant</option>
                    </select>
                  </label>
                  {isDpo ? <label className="field">
                    {t('时间步采样')}
                    <select value={jobForm.dpo_timestep_sampling}
                      onChange={e => setJobForm({ ...jobForm, dpo_timestep_sampling: e.target.value === 'stratified' ? 'stratified' : 'uniform' })}>
                      <option value="uniform">{t('均匀随机')}</option>
                      <option value="stratified">{t('六档分层轮换')}</option>
                    </select>
                  </label> : <label className="field">
                    {t('时间步权重')}
                    <select
                      value={jobForm.timestep_weighting}
                      onChange={(e) => setJobForm({ ...jobForm, timestep_weighting: e.target.value })}
                    >
                      {weightingOptions.map(val => (
                        <option key={val} value={val}>{TIMESTEP_WEIGHTING_LABELS[val] ?? val}</option>
                      ))}
                    </select>
                  </label>}
                  <label className="field">
                    {t('保存间隔（步）')}
                    <input type="number" required min={1} value={jobForm.save_every_steps}
                      onChange={(e) => setJobForm({ ...jobForm, save_every_steps: e.target.value })} />
                  </label>
                  <label className="field">
                    {t('验证间隔（步）')}
                    <input type="number" required min={1} value={jobForm.eval_every_steps}
                      onChange={(e) => setJobForm({ ...jobForm, eval_every_steps: e.target.value })} />
                  </label>
                  <label className="field">
                    Caption Dropout
                    <input type="number" required step="0.01" min={0} max={0.5} disabled={isDpo} value={isDpo ? 0 : jobForm.caption_dropout}
                      onChange={(e) => setJobForm({ ...jobForm, caption_dropout: e.target.value })} />
                  </label>
                </div>

                {showAdapter && (
                  <div className="field">
                    <label htmlFor="training-adapter-select">{t('Training Adapter（可选）')}</label>
                    <div className="path-field">
                      <select
                        id="training-adapter-select"
                        value={customAdapter ? '__custom__' : jobForm.training_adapter}
                        onChange={(e) => {
                          const val = e.target.value
                          if (val === '__custom__') {
                            setCustomAdapterMode(true)
                          } else {
                            setCustomAdapterMode(false)
                            setJobForm({ ...jobForm, training_adapter: val })
                          }
                        }}
                      >
                        <option value="">{t('不启用')}</option>
                        {trainingAdapters.items.map((it) => (
                          <option key={it.path} value={it.path}>
                            {it.name} ({formatBytes(it.file_size_bytes)})
                          </option>
                        ))}
                        <option value="__custom__">
                          {adapterPath && !knownAdapter
                            ? basename(adapterPath)
                            : t('自定义路径…')}
                        </option>
                      </select>
                      <button
                        type="button"
                        className="button secondary"
                        disabled={busy}
                        title={t('浏览 Spark-0 服务器上的 .safetensors 文件')}
                        onClick={() => setShowAdapterPicker(true)}
                      >
                        <FolderOpen size={16} aria-hidden="true" />{t('选择文件')}
                      </button>
                    </div>
                  </div>
                )}

                {showAdapter && (customAdapter || jobForm.training_adapter) && (
                  <div className="training-two-col">
                    <label className="field">
                      {t('权重路径（Spark-0）')}
                      <input
                        id="training-adapter-path"
                        value={jobForm.training_adapter}
                        placeholder={`${trainingAdapters.recommended_dir || '/path/to'}/adapter.safetensors`}
                        spellCheck={false}
                        onChange={(e) => setJobForm({ ...jobForm, training_adapter: e.target.value })}
                      />
                    </label>
                    <label className="field">
                      {t('Adapter 强度')}
                      <input
                        type="number"
                        disabled={!adapterPath}
                        required={!!adapterPath}
                        step="0.05"
                        min={0.05}
                        max={2.0}
                        value={jobForm.training_adapter_strength}
                        onChange={(e) => setJobForm({ ...jobForm, training_adapter_strength: e.target.value })}
                      />
                    </label>
                  </div>
                )}

                <h3>
                  <Image size={16} aria-hidden="true" />{t('中途验证出图')}
                  <span className="field-help">{condition ? t('尺寸和负向条件跟随所选图像缓存。') : t('宽高须为 {0} 的倍数', alignment)}</span>
                </h3>
                <div className={strict && capabilities?.cfg_scale_range ? 'job-dimensions' : 'training-two-col'}>
                  <GenerationResolution tier={tier} onChange={val_resolution_tier => setJobForm({ ...jobForm, val_resolution_tier })}
                    profile={profile} condition={condition} prompts={valCache?.prompts_snapshot} />
                  {strict && (
                    <>
                      <label className="field">
                        {t('采样步数')}
                        <input type="number" required min={1} max={100} value={jobForm.val_steps ?? ''}
                          onChange={e => setJobForm({ ...jobForm, val_steps: e.target.value })} />
                      </label>
                      {capabilities?.cfg_scale_range ? (
                        <GuidanceFields profile={profile} scale={scale} negative={sampling.negative_prompt ?? ''}
                          cachedNegative={condition?.negative_prompt}
                          onScale={value => setJobForm({ ...jobForm, [condition ? 'image_cfg' : 'val_cfg']: value })}
                          onNegative={negative_prompt => setJobForm({ ...jobForm, negative_prompt })} />
                      ) : (
                        <div className="field">
                          <span>{t('单机（仅 Master）')} · CFG {scale}</span>
                          <span className="field-help">{t('选择兼容的验证词缓存后，主节点将生成训练验证图。')}</span>
                        </div>
                      )}
                    </>
                  )}
                </div>

                {valCacheId && (
                  <label className="training-check-row">
                    <input type="checkbox" checked={jobForm.eval_at_step_zero ?? true}
                      onChange={e => setJobForm({ ...jobForm, eval_at_step_zero: e.target.checked })} />
                    <span>{t('在 Step 0 生成起步对照图')}</span>
                  </label>
                )}
                {valCacheId && (!condition || jobForm.dual_node) && capabilities?.parallel_generation !== false && (
                  <label className="training-check-row">
                    <input
                      type="checkbox"
                      checked={jobForm.parallel_generation}
                      onChange={(e) => setJobForm({ ...jobForm, parallel_generation: e.target.checked })}
                    />
                    <span>
                      {condition ? t('由训练节点分担出图') : t('验证图按训练节点分配并逐张回传')}
                      <br />
                      <small className="field-help">{condition ? t('关闭时仅主节点出图。输入顺序和种子在每轮保持一致。') :
                        t('需要支持统一生图协议 v1 的训练镜像。双机训练时两台机器同时出图。')}</small>
                    </span>
                  </label>
                )}
                {generation.message && <span className="field-help" role="status">{generation.message}</span>}
                {conditionMismatch && <Notice>{t('采样设置与图像缓存不匹配，请重新选择集合或调整 CFG。')}</Notice>}
                {imageMismatch && <Notice>{t('当前镜像无法读取此清单，请更换镜像或验证词缓存。')}</Notice>}
                {invalidParallel && <Notice>{t('当前模型或采样步数不支持并行验证。')}</Notice>}
              </div>
            </fieldset>
          </div>
          {error && <Notice>{error}</Notice>}
          <div className="dialog-actions">
            <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
            <button className="button primary" type="submit" disabled={blocked}>{busy ? t('启动中…') : t('开始训练')}</button>
          </div>
        </form>
      </Dialog>

      {showAdapterPicker && (
        <DirectoryPicker
          kind="input"
          mode="file"
          fileFilter="safetensors"
          title={t('选择 Training Adapter 权重')}
          initialPath={adapterPath || trainingAdapters.recommended_dir || ''}
          onChoose={(pickedPath) => {
            setCustomAdapterMode(false)
            setJobForm((cur) => ({ ...cur, training_adapter: pickedPath }))
            setShowAdapterPicker(false)
          }}
          onClose={() => setShowAdapterPicker(false)}
        />
      )}
    </>
  )
}
