import { useEffect, useState } from 'react'
import { describeError, request } from '../api'
import { formatDate } from '../components'
import { t } from '../i18n'
import { dpoBatchDefaults, dpoBatchPlan, type JobForm } from './jobs'
import type { PreferenceVersion } from './types'

interface DpoCheckpoint {
  id: string
  job_name: string
  step: number
  objective: 'sft' | 'flow_dpo'
  trigger_word?: string
  sha256: string
}

interface CheckpointOptions {
  items?: DpoCheckpoint[]
  error?: string
}

export function useDpoCheckpoints(modelId?: string): CheckpointOptions {
  const [state, setState] = useState<CheckpointOptions & { modelId: string }>()
  useEffect(() => {
    if (!modelId) return
    const controller = new AbortController()
    request<{ items: DpoCheckpoint[] }>(`/training/preference/checkpoints?model_id=${encodeURIComponent(modelId)}`,
      { signal: controller.signal }).then(({ items }) => {
      if (!controller.signal.aborted) setState({ modelId, items })
    }).catch(error => {
      if (!controller.signal.aborted) setState({ modelId, error: describeError(error, t('加载 LoRA 检查点失败')) })
    })
    return () => controller.abort()
  }, [modelId])
  return state && state.modelId === modelId ? state : {}
}

interface ReferenceProps {
  form: JobForm
  version?: PreferenceVersion
  checkpoints: CheckpointOptions
  onChange: (form: JobForm) => void
}

export function DpoReference({ form, version, checkpoints, onChange }: ReferenceProps) {
  const { items, error } = checkpoints
  const id = form.dpo_checkpoint_id ?? ''
  const target = items?.find(item => item.id === id)
  const merged = (version?.group_ids?.length ?? 0) > 1
  const auto = !merged && !!version?.source_checkpoint_id
  const source = items?.find(item => item.id === version?.source_checkpoint_id)
  const label = (cp: DpoCheckpoint) => [
    cp.job_name, cp.objective === 'flow_dpo' ? 'DPO' : 'SFT', 's' + cp.step, cp.trigger_word, cp.sha256.slice(0, 8),
  ].filter(Boolean).join(' · ')
  return (
    <label className="field">
      {t('训练起点与冻结参考')}
      <select value={id} title={target ? label(target) : source && label(source)}
        required={!auto} disabled={!items?.length} onChange={event =>
        onChange({ ...form, dpo_checkpoint_id: event.target.value || undefined })}>
        <option value="">{auto
          ? t('沿用出图权重 · {0}', source ? label(source) : version.source_lora_name || version.source_checkpoint_id)
          : !items && !error ? t('加载中…') : t('选择兼容的原生 LoRA 检查点')}</option>
        {id && !target && <option value={id} disabled>{id}</option>}
        {items?.map(item => <option key={item.id} value={item.id}>{label(item)}</option>)}
      </select>
      <small className="field-help">{t('策略与冻结参考从同一检查点开始，沿用其 LoRA 结构和训练适配器。更换起点可复用 RL 缓存。')}</small>
      {error && <small className="field-help scan-warning">{error}</small>}
      {items?.length === 0 && <small className="field-help scan-warning">{t('当前基模没有可用的原生 LoRA 检查点。')}</small>}
      {(merged || (!!id && id !== version?.source_checkpoint_id)) &&
        <small className="field-help scan-warning">{t('偏好图可能来自其他 LoRA。请核对触发词、画风和评分标准，避免目标风格偏移。')}</small>}
      {target?.objective === 'flow_dpo' &&
        <small className="field-help">{t('将以此策略作为新一轮的冻结参考，重新初始化优化器。')}</small>}
    </label>
  )
}

interface DpoFieldsProps extends Omit<ReferenceProps, 'checkpoints'> {
  singleOnly: boolean
  error: string
  plan: ReturnType<typeof dpoBatchPlan>
}

export function DpoInputs({ form, versions, version, checkpoints, onChange }: ReferenceProps & { versions: PreferenceVersion[] }) {
  function selectVersion(id: string) {
    const next = versions.find(v => v.id === id)
    onChange({
      ...form, preference_version_id: id,
      ...dpoBatchDefaults(next?.pair_count ?? 0, form.dual_node),
    })
  }
  return (
    <>
      <label className="field">
        {t('配对版本')}
        <select required disabled={!versions.length} value={version?.id ?? ''} onChange={e => selectVersion(e.target.value)}>
          {!version && <option value="">{versions.length ? t('选择配对版本') : t('暂无匹配的配对版本')}</option>}
          {versions.map(v => (
            <option key={v.id} value={v.id}>
              {v.display_name} · {t('{0} 对', v.pair_count)} · {formatDate(v.created_at)} · {v.id}
            </option>
          ))}
        </select>
      </label>
      <DpoReference form={form} version={version} checkpoints={checkpoints} onChange={onChange} />
    </>
  )
}

export default function DpoFields({ form, version, singleOnly, error, plan, onChange }: DpoFieldsProps) {
  const pairCount = version?.pair_count ?? 0
  const maskRatio = Number(form.dpo_mask_ratio)
  return (
    <>
      <div className="training-batch">
        <div className="training-three-col">
          <label className="field">
            {t('训练节点')}
            <select value={form.dual_node ? 'dual' : 'single'} onChange={e =>
              onChange({ ...form, ...dpoBatchDefaults(pairCount, e.target.value === 'dual') })}>
              <option value="single">{t('单机（Spark-0）')}</option>
              <option value="dual" disabled={singleOnly || pairCount < 2}>{t('双机 DDP（Spark-0 + Spark-1）')}</option>
            </select>
          </label>
          <label className="field">
            {t('梯度累积步数')}
            <input type="number" required min={1} max={256} step={1} value={form.gradient_accumulation_steps}
              onChange={e => onChange({ ...form, gradient_accumulation_steps: e.target.value })} />
          </label>
          <label className="field">
            {t('DPO 模式')}
            <select value={form.dpo_mode} onChange={e =>
              onChange({ ...form, dpo_mode: e.target.value === 'standard' ? 'standard' : 'low_memory' })}>
              <option value="low_memory">{t('低显存（逐图重算）')}</option>
              <option value="standard">{t('标准（双图反传）')}</option>
            </select>
          </label>
        </div>
        <div className="training-batch-summary field-help" aria-live="polite">
          {form.dpo_timestep_sampling === 'stratified' &&
            <span>{t('每对实际参与 6 次训练后覆盖全部六档，跳过的轮次不计。')}</span>}
          {error ? <span role="alert">{error}</span> : plan && (
            <>
              <strong>{t('每机 {0} 对 × {1} 台 × 累积 {2} 次', 1, form.dual_node ? 2 : 1, form.gradient_accumulation_steps)}
                {' = '}{t('每次更新 {0} 对', plan.pairsPerStep)}</strong>
              <span>{t('每轮使用 {0} 对，舍弃 {1} 对，更新 {2} 步。', pairCount - plan.dropped, plan.dropped, plan.stepsPerEpoch)}</span>
            </>
          )}
        </div>
      </div>
      {form.objective === 'mask_dpo' && <label className="field">
        {t('局部损失比例')}
        <input type="number" min={0} max={1} step="any" required value={form.dpo_mask_ratio}
          onChange={e => onChange({ ...form, dpo_mask_ratio: e.target.value })} />
        {form.dpo_mask_ratio !== '' && maskRatio >= 0 && maskRatio <= 1 &&
          <small className="field-help" aria-live="polite">{t('局部 {0}% · 整图 {1}%',
            Number((100 * maskRatio).toFixed(3)), Number((100 - 100 * maskRatio).toFixed(3)))}</small>}
        {version && <small className="field-help">
          {t('{0} 对有掩码 · {1} 对无掩码', version.mask_count ?? 0, pairCount - (version.mask_count ?? 0))}
        </small>}
        <small className="field-help">{t('0 只用整图，1 只用掩码区域。无掩码的配对始终按整图训练。')}</small>
      </label>}
      <label className="field">
        {t('正例锚定比例')}
        <input type="number" min={0} max={1} step="any" required value={form.dpo_anchor_ratio}
          onChange={e => onChange({ ...form, dpo_anchor_ratio: e.target.value })} />
        <small className="field-help">{t('0 表示关闭。仅当正例误差超过参考时生效，0.1 表示增加初始正例梯度系数的 10%。')}</small>
      </label>
    </>
  )
}
