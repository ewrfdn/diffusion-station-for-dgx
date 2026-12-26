import { t } from '../i18n'
import { useId, useMemo, useState, type PointerEvent } from 'react'
import { ChartNoAxesCombined } from 'lucide-react'
import type { Metric } from './jobs'

function localTimestamp(value?: string | null) {
  if (!value) return ''
  const date = new Date(value)
  if (!Number.isFinite(date.getTime())) return ''
  const pad = (n: number) => String(n).padStart(2, '0')
  const day = `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
  return `${day} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
}

function cursorPosition({ x, rawY, emaY }: { x: number; rawY: number; emaY: number }) {
  // Match the horizontal anchor to the cursor so the label stays inside both edges.
  const transform = `translateX(-${x}%)`
  const upper = Math.min(rawY, emaY)
  const lower = Math.max(rawY, emaY)
  if (upper >= 35) return { transform, top: 6 }
  if (lower <= 65) return { transform, bottom: 6 }
  // When the raw and smoothed losses span the plot, use the gap between them.
  return { transform: transform + ' translateY(-50%)', top: (upper + lower) / 2 + '%' }
}

function plot(metrics: Metric[]) {
  let low = Infinity
  let high = -Infinity
  let fallback: number | undefined
  const samples = metrics.map(({ step, loss, ema_loss }) => {
    // Runs recorded before server-side EMA used a decay factor of 0.9.
    fallback = fallback == null ? loss : 0.9 * fallback + 0.1 * loss
    const ema = ema_loss ?? fallback
    low = Math.min(low, loss, ema)
    high = Math.max(high, loss, ema)
    return { step, loss, ema }
  })

  if (!samples.length) return null
  const start = samples[0].step
  const end = samples[samples.length - 1].step
  const unit = Math.max((high - low) / 4, 0.0001)
  const scale = 10 ** Math.floor(Math.log10(unit))
  const interval = Math.ceil(unit / scale * 2) * scale / 2
  const lower = Math.max(0, Math.floor(low / interval) * interval - (high === low ? 2 * interval : 0))
  const count = Math.max(4, Math.ceil((high - lower) / interval))
  const projectY = (value: number) => 100 - (value - lower) / (count * interval) * 100
  const projectX = (step: number) => end === start ? 50 : (step - start) / (end - start) * 100
  const xCount = Math.min(5, end - start)
  const xTicks = Array.from({ length: xCount + 1 }, (_, i) => {
    const step = start + Math.round(i * (end - start) / (xCount || 1))
    return { x: projectX(step), step }
  })
  const yTicks = Array.from({ length: count + 1 }, (_, i) => ({
    y: 100 - i / count * 100,
    label: (lower + interval * i).toFixed(Math.max(2, Math.min(5, 1 - Math.floor(Math.log10(interval))))),
  }))
  const points = samples.map((m) => ({ ...m, x: projectX(m.step), rawY: projectY(m.loss), emaY: projectY(m.ema) }))
  const path = (key: 'rawY' | 'emaY') => 'M' + points.map((p) => `${p.x.toFixed(3)} ${p[key].toFixed(3)}`).join('L')
  return { points, xTicks, yTicks, ema: path('emaY'), raw: path('rawY') }
}

export default function LossChart({ metrics }: { metrics: Metric[] }) {
  const id = useId()
  const graph = useMemo(() => plot(metrics), [metrics])
  const [cursor, setCursor] = useState<number | null>(null)
  const points = graph?.points ?? []
  const index = Math.min(cursor ?? points.length - 1, points.length - 1)
  const point = points[index]
  const recordedAt = metrics[index]?.recorded_at
  const timestamp = localTimestamp(recordedAt)

  function selectPoint(event: PointerEvent<HTMLDivElement>) {
    const rect = event.currentTarget.getBoundingClientRect()
    const x = (event.clientX - rect.left) / rect.width * 100
    let l = 0, r = points.length - 1
    while (l < r) {
      const mid = Math.floor((l + r) / 2)
      if (x < (points[mid].x + points[mid + 1].x) / 2) r = mid
      else l = mid + 1
    }
    setCursor(l)
  }

  return (
    <section className="loss-panel" aria-label={t('Loss 曲线')}>
      <header className="monitor-title">
        <h3>{t('Loss 曲线')}</h3>
        {point && (
          <div className="chart-legend">
            <span>EMA <b>{point.ema.toFixed(4)}</b></span>
            <span>{t('单步 ')}<b>{point.loss.toFixed(4)}</b></span>
          </div>
        )}
      </header>
      {graph && point ? (
        <div className="chart-container">
          <div
            className="loss-plot" tabIndex={0} role="slider" aria-label={t('训练步数')}
            aria-valuemin={points[0].step} aria-valuemax={points[points.length - 1].step}
            aria-valuenow={point.step}
            aria-valuetext={[`Step ${point.step}`, timestamp, `EMA ${point.ema.toFixed(4)}`, `Loss ${point.loss.toFixed(4)}`].filter(Boolean).join(', ')}
            onKeyDown={(event) => {
              const moves: Record<string, number> = {
                ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: points.length - 1,
              }
              if (Object.hasOwn(moves, event.key)) {
                event.preventDefault()
                setCursor(Math.min(points.length - 1, Math.max(0, moves[event.key])))
              }
            }}
            onPointerDown={selectPoint}
            onPointerMove={selectPoint}
            onPointerLeave={event => { if (event.pointerType !== 'touch') setCursor(null) }}
            onPointerCancel={() => setCursor(null)}
            onBlur={() => setCursor(null)}
          >
            {graph.yTicks.map(({ y, label }) => (
              <div key={y} className="y-rule" style={{ top: y + '%' }}><span>{label}</span></div>
            ))}
            {graph.xTicks.map(({ x, step }) => (
              <span key={step} className="x-tick" style={{ left: x + '%' }}>{step}</span>
            ))}
            <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
              <defs>
                <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
                  <stop stopColor="var(--accent)" stopOpacity=".19" />
                  <stop offset="1" stopColor="var(--accent)" stopOpacity="0" />
                </linearGradient>
              </defs>
              {points.length > 1 && <path d={graph.ema + 'L100 100H0Z'} fill={`url(#${id})`} />}
              <path d={graph.raw} stroke="var(--raw-loss)" opacity=".56" strokeWidth="1.2" fill="none" vectorEffect="non-scaling-stroke" />
              <path d={graph.ema} stroke="var(--accent)" strokeWidth="2.3" strokeLinejoin="round" fill="none" vectorEffect="non-scaling-stroke" />
            </svg>
            {cursor !== null && (
              <div className="chart-cursor" style={{ left: point.x + '%' }} aria-hidden="true">
                <span style={cursorPosition(point)}>
                  Step {point.step}
                  {recordedAt && timestamp && <time dateTime={recordedAt}>{timestamp}</time>}
                </span>
              </div>
            )}
            <i className="chart-dot raw" style={{ left: point.x + '%', top: point.rawY + '%' }} />
            <i className="chart-dot" style={{ left: point.x + '%', top: point.emaY + '%' }} />
          </div>
        </div>
      ) : (
        <div className="empty-plot"><ChartNoAxesCombined size={28} strokeWidth={1.5} />{t('暂无训练指标')}</div>
      )}
    </section>
  )
}
