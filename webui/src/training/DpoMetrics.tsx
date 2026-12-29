import { useMemo, useState } from 'react'
import { t } from '../i18n'
import type { DpoGroup, DpoSummary, Metric } from './jobs'
import DpoTrends from './DpoTrends'
import { dpoSteps, fraction, groupAt, small, type DpoStep, type Group } from './dpoTrendData'
import './dpoMetrics.css'

function summarize(rows: DpoGroup[]) {
  const filled = rows.filter((r): r is DpoSummary => 'margin' in r && r.pairs > 0)
  const pairs = filled.reduce((n, r) => n + r.pairs, 0)
  if (!pairs) return null
  const mean = (key: keyof DpoSummary) => filled.reduce((s, r) => s + r[key] * r.pairs, 0) / pairs
  return {
    pairs, margin: mean('margin'), positive: mean('positive_fraction'), saturated: mean('saturated_fraction'),
    chosen: mean('delta_chosen'), rejected: mean('delta_rejected'), loss: mean('loss'), anchor: mean('anchor_loss'),
  }
}

function Performance({ name, rows }: { name: string; rows: DpoGroup[] }) {
  const s = summarize(rows)
  return <tr>
    <th scope="row">{name}</th><td>{s?.pairs ?? 0}</td>
    {s ? <>
      <td>{small(s.chosen)}</td><td>{small(s.rejected)}</td><td>{small(s.margin)}</td>
      <td>{fraction(s.positive)}</td><td>{fraction(s.saturated)}</td>
      <td>{s.loss.toFixed(4)}</td><td>{small(s.anchor)}</td>
    </> : <td colSpan={7}>—</td>}
  </tr>
}

export default function DpoMetrics({ metrics }: { metrics: Metric[] }) {
  const [table, setTable] = useState(false)
  const [windowSize, setWindowSize] = useState(10)
  const [step, setStep] = useState(0)
  const [group, setGroup] = useState<Group>('overall')
  const available = useMemo(() => dpoSteps(metrics), [metrics])
  if (!available.length) return null
  const at = step === 0 ? -1 : available.findIndex(m => m.step === step)
  const groups: { id: Group; label: string }[] = [
    { id: 'overall', label: t('总体') }, { id: 'repair', label: t('精修正例') },
    { id: 'original', label: t('原始正例') }, { id: 'unknown', label: t('来源未知') },
    ...Array.from({ length: 6 }, (_, id) => ({ id, label: 'k = ' + id })),
  ]
  return <section className="dpo-metrics">
    <header className="monitor-title">
      <h3>{t('偏好训练指标')}</h3>
      <div className="dpo-filters">
        {table ? <select aria-label={t('统计范围')} value={windowSize} onChange={e => setWindowSize(Number(e.target.value))}>
          <option value={1}>{t('单步')}</option><option value={10}>{t('最近 10 步')}</option>
          <option value={0}>{t('累计')}</option>
        </select> : <select aria-label={t('趋势分组')} value={group} onChange={e => setGroup(groups[e.target.selectedIndex].id)}>
          {groups.map(({ id, label }) => <option key={id} value={id}
            disabled={!available.some(row => groupAt(row, id).pairs > 0)}>{label}</option>)}
        </select>}
        <select aria-label={table ? t('截止步数') : t('定位训练步数')} value={at < 0 ? 0 : step} onChange={e => setStep(Number(e.target.value))}>
          <option value={0}>{t('跟随最新')}</option>
          {available.map(row => <option key={row.step} value={row.step}>Step {row.step}</option>)}
        </select>
      </div>
      <label className="dpo-view-switch">
        <input type="checkbox" role="switch" aria-label={t('表格视图')} checked={table} onChange={e => setTable(e.target.checked)} />
        {t('表格')}
      </label>
    </header>
    {table
      ? <DpoTable rows={available} end={at < 0 ? available.length : at + 1} windowSize={windowSize} />
      : <DpoTrends rows={available} group={group} pinned={at} onPin={setStep} />}
  </section>
}

export function DpoTable({ rows, end, windowSize }: { rows: DpoStep[]; end: number; windowSize: number }) {
  const data = rows.slice(windowSize ? Math.max(0, end - windowSize) : 0, end)
  const last = data[data.length - 1]
  const mean = (key: 'grad_norm' | 'clip_factor' | 'clipped') =>
    data.reduce((sum, row) => sum + Number(row[key]), 0) / data.length
  return <>
    <div className="dpo-stats">
      <strong>Step {data[0].step}{data.length > 1 && ' – ' + last.step}</strong>
      <span>{t('梯度范数')} <b>{mean('grad_norm').toFixed(2)}</b></span>
      <span>{t('裁剪倍率')} <b>{mean('clip_factor').toPrecision(4)}×</b></span>
      <span>{t('触发裁剪')} <b>{fraction(mean('clipped'))}</b></span>
    </div>
    <div className="dpo-scroll">
      <table>
        <thead><tr><th>{t('分组')}</th><th>{t('对数')}</th><th>Δ Chosen</th><th>Δ Rejected</th>
          <th>Margin</th><th>{t('正向占比')}</th><th>{t('饱和占比')}</th><th>Loss</th><th>{t('锚定损失')}</th></tr></thead>
        <tbody>
          <Performance name={t('总体')} rows={data} />
          <Performance name={t('精修正例')} rows={data.map(m => m.by_type.repair)} />
          <Performance name={t('原始正例')} rows={data.map(m => m.by_type.original)} />
          {data.some(m => m.by_type.unknown.pairs > 0) &&
            <Performance name={t('来源未知')} rows={data.map(m => m.by_type.unknown)} />}
        </tbody>
        <tbody>{Array.from({ length: 6 }, (_, k) =>
          <Performance key={k} name={'k = ' + k} rows={data.map(m => m.by_bin[k])} />)}</tbody>
      </table>
    </div>
    <p>{t('梯度按步平均，表内指标按实际偏好对数加权。Δ 为策略误差减参考误差，Margin 为 Δ Rejected 减 Δ Chosen。正向占比统计 Margin 大于 0 的比例，饱和占比统计绝对 logit 大于 5 的比例。')}</p>
    <p>{t('精修与原始按正例来源分组，六档从高噪声到低噪声排列。训练指标不能替代同种子验证。')}</p>
  </>
}
