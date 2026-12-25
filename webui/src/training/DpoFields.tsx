import { formatDate } from '../components'
import { t } from '../i18n'
import { dpoBatchDefaults, dpoBatchPlan, type JobForm } from './jobs'
import type { PreferenceVersion } from './types'

interface DpoFieldsProps {
  form: JobForm
  versions: PreferenceVersion[]
  version?: PreferenceVersion
  singleOnly: boolean
  error: string
  plan: ReturnType<typeof dpoBatchPlan>
  onChange: (form: JobForm) => void
}

export default function DpoFields({ form, versions, version, singleOnly, error, plan, onChange }: DpoFieldsProps) {
  const pairCount = version?.pair_count ?? 0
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
        <small className="field-help">{t('用生图时的原生 SFT 检查点初始化策略和冻结参考，沿用父任务的 LoRA 结构和训练适配器。基模使用 BF16。')}</small>
      </label>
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
      <label className="field">
        {t('正例锚定比例')}
        <input type="number" min={0} max={1} step="any" required value={form.dpo_anchor_ratio}
          onChange={e => onChange({ ...form, dpo_anchor_ratio: e.target.value })} />
        <small className="field-help">{t('0 表示关闭。仅当正例误差超过参考时生效，0.1 表示增加初始正例梯度系数的 10%。')}</small>
      </label>
    </>
  )
}
