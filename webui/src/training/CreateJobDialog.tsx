import { t } from '../i18n'
import { useEffect, useState, type SubmitEvent } from 'react'
import { FolderOpen } from 'lucide-react'
import { describeError, request } from '../api'
import { basename, Dialog, formatBytes, formatDate, Notice } from '../components'
import DirectoryPicker from '../DirectoryPicker'
import BatchFields, { useTrainingBatch } from './BatchFields'
import DpoFields from './DpoFields'
import {
  cachesForObjective, dpoBatchDefaults, dpoBatchPlan, trainingJobRequest, versionsForCache,
  type Adapters, type JobForm, type TrainJob, type TrainingObjective,
} from './jobs'
import type { TrainingData } from './types'
import { isCurrentManifest } from './validationManifests'

const TIMESTEP_WEIGHTING_LABELS = {
  get pdd_balanced() { return t('pdd_balanced（推荐）') },
  get uniform() { return t('uniform（等权）') },
  get bell() { return t('bell（钟形）') },
  get detail_focus() { return t('detail_focus（细节）') },
}

interface CreateJobProps extends Pick<TrainingData, 'cluster' | 'caches' | 'datasets' | 'plugins' | 'valPromptSets'> {
  draft: Partial<JobForm>
  onClose: () => void
  onCreated: (id: string) => void
}

export default function CreateJobDialog({ draft, cluster, caches, datasets = [], valPromptSets, plugins, onClose, onCreated }: CreateJobProps) {
  const readyValCaches = caches.filter((c) => c.cache_type === 'val_prompt' && c.status === 'ready')
  const sets = new Map(valPromptSets.map((set) => [set.id, set]))
  const current = new Set(readyValCaches.filter((c) => isCurrentManifest(c, sets.get(c.val_prompt_set_id ?? ''))).map((c) => c.id))
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [trainingAdapters, setTrainingAdapters] = useState<Adapters>({ recommended_dir: '', items: [] })
  const [customAdapterMode, setCustomAdapterMode] = useState(false)
  const [showAdapterPicker, setShowAdapterPicker] = useState(false)
  function makeForm(objective: TrainingObjective, initial: Partial<JobForm> = {}): JobForm {
    const readyTrainCaches = cachesForObjective(caches, objective)
    const initialCache = initial.train_cache_id
      ? readyTrainCaches.find((c) => c.id === initial.train_cache_id)
      : readyTrainCaches[0]
    const dpo = objective === 'flow_dpo'
    const versions = versionsForCache(initialCache, datasets)
    const version = initial.preference_version_id != null
      ? versions.find(v => v.id === initial.preference_version_id) : versions[0]
    const multiNode = plugins.backends.find((b) => b.id === initialCache?.backend_id)?.capabilities?.supports_multi_node !== false
    const workerReady = !cluster?.agent_online || cluster.nodes.some(n => n.node_id === 'spark-1' && n.online)
    const batchDefaults = dpoBatchDefaults(version?.pair_count ?? 0, initial.dual_node ?? (multiNode && workerReady))
    const latest = readyValCaches.find((c) => c.model_id === initialCache?.model_id)
    // Reverting a set can make an older immutable manifest current again.
    const matching = readyValCaches.find((c) => current.has(c.id) && c.model_id === latest?.model_id &&
      c.val_prompt_set_id === latest?.val_prompt_set_id)
    return {
      objective,
      preference_version_id: version?.id ?? '',
      dpo_mode: 'low_memory',
      dpo_beta: 1000,
      display_name: dpo ? 'H3_Flow-DPO' : t('H3二次元_720p_r32'),
      train_cache_id: initialCache?.id ?? '',
      val_cache_id: matching?.id ?? latest?.id ?? '',
      backend_id: initialCache?.backend_id || plugins.backends?.[0]?.id || 'diffsynth_studio',
      dual_node: dpo ? batchDefaults.dual_node : multiNode,
      parallel_generation: false,
      parent_job_id: null,
      init_checkpoint_id: null,
      training_adapter: '',
      training_adapter_strength: 1,
      rank: 32,
      alpha: 16,
      learning_rate: dpo ? 1e-6 : 3e-5,
      lr_scheduler: 'cosine',
      timestep_weighting: dpo ? 'uniform' : 'pdd_balanced',
      epochs: dpo ? 1 : 3,
      micro_batch_size: 1,
      gradient_accumulation_steps: dpo ? batchDefaults.gradient_accumulation_steps : 4,
      save_every_steps: dpo ? 16 : 37,
      eval_every_steps: dpo ? 32 : 37,
      caption_dropout: dpo ? 0 : 0.08,
      val_width: 1920,
      val_height: 1088,
      ...initial,
    }
  }

  const [jobForm, setJobForm] = useState(() => makeForm(draft.objective ?? 'sft', draft))
  const [otherForm, setOtherForm] = useState<JobForm | null>(null)
  const isDpo = jobForm.objective === 'flow_dpo'
  const readyTrainCaches = cachesForObjective(caches, jobForm.objective)
  function selectObjective(objective: TrainingObjective) {
    // Keep explicit edits and immutable version selections isolated across objectives.
    setOtherForm(jobForm)
    setJobForm(otherForm ?? makeForm(objective))
    setCustomAdapterMode(false)
    setError('')
  }

  // Refreshes can invalidate either cache while this dialog is open.
  const trainCache = readyTrainCaches.find((c) => c.id === jobForm.train_cache_id)
  const valCaches = readyValCaches.filter((c) => trainCache && c.model_id === trainCache.model_id)
  const valCacheId = valCaches.find((c) => c.id === jobForm.val_cache_id)?.id ?? ''
  const activeBackend = plugins.backends.find((b) => b.id === jobForm.backend_id)
  const supportsMultiNode = activeBackend?.capabilities?.supports_multi_node !== false
  // SFT image batch capabilities and image counts do not apply to paired training.
  const batch = useTrainingBatch(jobForm, isDpo ? undefined : trainCache, cluster, supportsMultiNode)
  const versions = versionsForCache(trainCache, datasets)
  const version = versions.find(v => v.id === jobForm.preference_version_id)
  const plan = dpoBatchPlan(version?.pair_count ?? 0, jobForm.dual_node, batch.gradAccum)
  const beta = Number(jobForm.dpo_beta)
  let dpoError = ''
  if (isDpo) {
    if (!version) dpoError = t('请选择就绪的 RL 缓存和对应的配对版本。')
    else if (batch.error) dpoError = batch.error
    else if (!plan) dpoError = t('偏好对不足一次更新，请减少梯度累积步数或切换为单机。')
    else if (!Number.isFinite(beta) || beta <= 0) dpoError = t('DPO β 必须是大于 0 的有限数。')
  }
  const blocked = busy || !trainCache || batch.blocked || !!dpoError
  const adapterPath = jobForm.training_adapter.trim()
  const knownAdapter = trainingAdapters.items.some((it) => it.path === jobForm.training_adapter)
  const customAdapter = customAdapterMode || (!!jobForm.training_adapter && !knownAdapter)

  function selectTrainCache(id: string) {
    const nextCache = readyTrainCaches.find((c) => c.id === id)
    const nextVersion = nextCache?.dataset_id === trainCache?.dataset_id && version
      ? version : versionsForCache(nextCache, datasets)[0]
    setJobForm({
      ...jobForm,
      ...(isDpo ? {
        preference_version_id: nextVersion?.id ?? '',
        ...dpoBatchDefaults(nextVersion?.pair_count ?? 0, jobForm.dual_node),
      } : {}),
      train_cache_id: id,
      backend_id: nextCache?.backend_id || jobForm.backend_id,
      val_cache_id: nextCache?.model_id === trainCache?.model_id ? valCacheId : '',
    })
  }

  useEffect(() => {
    const controller = new AbortController()
    request<Adapters>('/training/training-adapters', { signal: controller.signal })
      .then(setTrainingAdapters)
      .catch(() => { /* A manual path is still usable if discovery fails. */ })
    return () => controller.abort()
  }, [])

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
        body: trainingJobRequest(jobForm, valCacheId, batch.nodes),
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
      <Dialog title={t('新建 DiT 训练')} className="training-wide-dialog" onClose={onClose} busy={busy}>
        <form onSubmit={submitTrainJob}>
          <fieldset disabled={busy} className="dialog-body">
            <div className="training-two-col">
              <label className="field">
                {t('训练目标')}
                <select value={jobForm.objective} onChange={e => selectObjective(e.target.value === 'flow_dpo' ? 'flow_dpo' : 'sft')}>
                  <option value="sft">{t('SFT · 监督微调')}</option>
                  <option value="flow_dpo">{t('Flow-DPO · 成对偏好训练')}</option>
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
              </div>
            )}

            <div className="training-two-col">
              <label className="field">
                {isDpo ? t('RL 缓存') : t('训练缓存')}
                <select value={trainCache?.id ?? ''} onChange={(e) => selectTrainCache(e.target.value)} required>
                  {!trainCache && <option value="">{t('请选择就绪缓存')}</option>}
                  {readyTrainCaches.map((c) => (
                    <option key={c.id} value={c.id}>{t('{0} ({1} · {2} 张)', c.id, c.resolution_profile, c.item_count)}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                {t('验证词缓存（可选）')}
                <select
                  value={valCacheId}
                  onChange={(e) => setJobForm({ ...jobForm, val_cache_id: e.target.value })}
                  disabled={!valCaches.length}
                >
                  <option value="">{valCaches.length ? t('关闭中途验证') : t('暂无匹配的缓存')}</option>
                  {valCaches.map((c) => (
                    <option key={c.id} value={c.id}>
                      {t('{0} · {1} 条 · {2} · {3} · {4}', sets.get(c.val_prompt_set_id ?? '')?.name ?? c.val_prompt_set_id, c.item_count, current.has(c.id) ? t('当前清单') : c.cache_key?.startsWith('vpm2_') ? t('历史清单') : t('旧版整组'), formatDate(c.created_at), c.id)}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {isDpo ? (
              <DpoFields form={jobForm} versions={versions} version={version} singleOnly={!!batch.singleOnly}
                plan={plan} error={dpoError} onChange={setJobForm} />
            ) : (
              <BatchFields key={jobForm.train_cache_id} form={jobForm} batch={batch} onChange={setJobForm} />
            )}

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
                    <input type="number" required min={4} max={256} value={jobForm.rank}
                      onChange={(e) => setJobForm({ ...jobForm, rank: e.target.value })} />
                  </label>
                  <label className="field">
                    LoRA Alpha
                    <input type="number" required min={1} max={256} value={jobForm.alpha}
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

            <div className="training-three-col">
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
              <label className="field">
                {t('时间步权重')}
                <select
                  disabled={isDpo}
                  value={isDpo ? 'uniform' : jobForm.timestep_weighting}
                  onChange={(e) => setJobForm({ ...jobForm, timestep_weighting: e.target.value })}
                >
                  {Object.entries(TIMESTEP_WEIGHTING_LABELS).map(([val, label]) => (
                    <option key={val} value={val}>{label}</option>
                  ))}
                </select>
              </label>
            </div>

            <div className="training-three-col">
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

            {!isDpo && (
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

            {!isDpo && (customAdapter || jobForm.training_adapter) && (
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

            <div className="training-two-col">
              <label className="field">
                {t('验证图宽度（32 的倍数）')}
                <input type="number" required min={256} step={32} value={jobForm.val_width}
                  onChange={(e) => setJobForm({ ...jobForm, val_width: e.target.value })} />
              </label>
              <label className="field">
                {t('验证图高度（32 的倍数）')}
                <input type="number" required min={256} step={32} value={jobForm.val_height}
                  onChange={(e) => setJobForm({ ...jobForm, val_height: e.target.value })} />
              </label>
            </div>

            {valCacheId && (
              <label className="training-check-row">
                <input
                  type="checkbox"
                  checked={jobForm.parallel_generation}
                  onChange={(e) => setJobForm({ ...jobForm, parallel_generation: e.target.checked })}
                />
                <span>
                  {t('验证图按训练节点分配并逐张回传')}
                  <br />
                  <small className="field-help">{t('需要支持统一生图协议 v1 的训练镜像。双机训练时两台机器同时出图。')}</small>
                </span>
              </label>
            )}
          </fieldset>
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
