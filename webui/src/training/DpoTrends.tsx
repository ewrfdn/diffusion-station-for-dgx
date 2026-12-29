import { useMemo, useState, type MouseEvent } from 'react'
import { t } from '../i18n'
import { formatMeasure, groupAt, nearestIndex, trendPlot, valueAt, type DpoStep, type Group, type Measure } from './dpoTrendData'

interface TrendProps {
  rows: DpoStep[]
  group: Group
  pinned: number
  onPin: (step: number) => void
}

export default function DpoTrends({ rows, group, pinned, onPin }: TrendProps) {
  const { xs, ticks, panels } = useMemo(() => trendPlot(rows, group), [rows, group])
  const [hover, setHover] = useState<number | null>(null)
  const index = pinned >= 0 ? pinned : Math.min(hover ?? rows.length - 1, rows.length - 1)
  const row = rows[index]
  const labels: Record<Measure, string> = {
    margin: 'Margin', positive_fraction: t('正向占比'), saturated_fraction: t('饱和占比'),
    delta_chosen: 'Δ Chosen', delta_rejected: 'Δ Rejected',
    grad_norm: t('梯度范数'), clip_factor: t('裁剪倍率'),
  }
  const reading = (key: Measure) => formatMeasure(key, valueAt(row, group, key))
  function locate(event: MouseEvent<HTMLDivElement>) {
    const rect = event.currentTarget.getBoundingClientRect()
    return nearestIndex(xs, (event.clientX - rect.left) / rect.width * 100)
  }
  function pin(next: number) {
    setHover(null)
    onPin(next < 0 ? 0 : rows[next].step)
  }

  return <>
    <div className="dpo-stats">
      <strong>Step {row.step}</strong>
      <span>{t('{0} 对', groupAt(row, group).pairs)}</span>
      <span>{t('本步触发裁剪')} <b>{row.clipped ? t('是') : t('否')}</b></span>
      <div className="dpo-axis-key"><span>{t('左轴')}</span><span>{t('右轴')}</span></div>
    </div>
    <div className="dpo-trends">
      {panels.map(lines => {
        const axis = (j: number) => j ? t('右轴') : t('左轴')
        return <div className="dpo-chart" key={lines[0].key}>
          <div className="dpo-legend">
            {lines.map(({ key }) => <span key={key} data-measure={key}>
              {labels[key]} <b>{reading(key)}</b>
            </span>)}
          </div>
          <div className="dpo-plot" role="slider" tabIndex={0}
            aria-label={lines.map(({ key }, j) => axis(j) + ' ' + labels[key]).join(', ')}
            aria-valuemin={rows[0].step} aria-valuemax={rows[rows.length - 1].step} aria-valuenow={row.step}
            aria-valuetext={['Step ' + row.step, ...lines.map(({ key }) => labels[key] + ' ' + reading(key))].join(', ')}
            onPointerMove={e => { if (pinned < 0 && e.pointerType !== 'touch') setHover(locate(e)) }}
            onPointerLeave={() => setHover(null)}
            onPointerCancel={() => setHover(null)}
            onClick={e => {
              const target = locate(e)
              pin(pinned === target ? -1 : target)
            }}
            onKeyDown={e => {
              const moves: Record<string, number> = {
                ArrowLeft: Math.max(0, index - 1), ArrowRight: Math.min(rows.length - 1, index + 1),
                Home: 0, End: rows.length - 1, Escape: -1, Enter: pinned === index ? -1 : index,
              }
              if (Object.hasOwn(moves, e.key)) {
                e.preventDefault()
                pin(moves[e.key])
              }
            }}
          >
            <div aria-hidden="true">
              {lines[0].labels.map((label, i) => <i key={i}
                className={'dpo-rule' + (label === '0' && i > 0 && i < 4 ? ' zero' : '')}
                style={{ bottom: i * 25 + '%' }} />)}
              {ticks.map(tick => <span className="dpo-tick" key={tick.step}
                data-current={tick.step === row.step} style={{ left: tick.x + '%' }}>{tick.step}</span>)}
              <i className="dpo-hair" style={{ left: xs[index] + '%' }} />
              {lines.map(({ key, labels: ticksY, ys, path, points }, j) => (
                <div key={key} data-measure={key} className={'dpo-line ' + (j ? 'right' : 'left')}>
                  {ticksY.map((label, i) => <span key={i} style={{ bottom: i * 25 + '%' }}>{label}</span>)}
                  <svg viewBox="0 0 100 100" preserveAspectRatio="none">
                    <path d={path} fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round"
                      strokeDasharray={j ? '5 4' : undefined} vectorEffect="non-scaling-stroke" />
                  </svg>
                  {points.map(p => <i key={p.x} style={{ left: p.x + '%', top: p.y + '%' }} />)}
                  {ys[index] !== null && <i className="dpo-marker" style={{ left: xs[index] + '%', top: ys[index] + '%' }} />}
                </div>
              ))}
            </div>
          </div>
        </div>
      })}
    </div>
    <div className="dpo-caption">
      <span>{t('单步值')}</span>
      <span>Step {rows[0].step}{rows.length > 1 && ' – ' + rows[rows.length - 1].step}</span>
      {group !== 'overall' && <span>{t('梯度与裁剪按全局步统计')}</span>}
      {pinned >= 0 && <span className="dpo-pinned">{t('已定位 · Step {0}', row.step)}</span>}
    </div>
  </>
}
