import type { DpoGroup, DpoMetric, Metric } from './jobs'

export type DpoStep = DpoMetric & { step: number; loss: number }
export type Group = 'overall' | keyof DpoMetric['by_type'] | number

export const charts = [
  ['margin'], ['positive_fraction', 'saturated_fraction'],
  ['delta_chosen', 'delta_rejected'], ['grad_norm', 'clip_factor'],
] as const
export type Measure = typeof charts[number][number]

export function dpoSteps(metrics: Metric[]): DpoStep[] {
  return metrics.flatMap(m => m.dpo ? [{ ...m.dpo, step: m.step, loss: m.loss }] : [])
}

export function groupAt(row: DpoStep, group: Group): DpoGroup {
  if (group === 'overall') return row
  return typeof group === 'number' ? row.by_bin[group] : row.by_type[group]
}

export function valueAt(row: DpoStep, group: Group, key: Measure) {
  // Clipping is measured once per optimizer update, not for each preference group.
  if (key === 'grad_norm' || key === 'clip_factor') return row[key]
  const samples = groupAt(row, group)
  return samples.pairs && 'margin' in samples ? samples[key] : null
}

export const fraction = (value: number) => (100 * value).toFixed(1) + '%'
export const small = (value: number) => value === 0 ? '0' : value.toExponential(2)

export function formatMeasure(key: Measure, value: number | null) {
  if (value === null) return '—'
  if (key === 'positive_fraction' || key === 'saturated_fraction') return fraction(value)
  if (key === 'grad_norm') return value.toFixed(2)
  if (key === 'clip_factor') return value.toPrecision(4) + '×'
  return small(value)
}

function tickLabel(key: Measure, value: number) {
  if (key === 'positive_fraction' || key === 'saturated_fraction') return Number((100 * value).toPrecision(4)) + '%'
  if (key === 'grad_norm' || key === 'clip_factor') return Number(value.toPrecision(4)) + (key === 'clip_factor' ? '×' : '')
  return value === 0 ? '0' : value.toExponential(2).replace(/\.?0+e/, 'e')
}

function niceCeiling(value: number) {
  const unit = 10 ** Math.floor(Math.log10(value))
  return ([1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8].find(n => n * unit >= value) ?? 10) * unit
}

function scale(key: Measure, low: number, high: number) {
  if (key === 'positive_fraction') return { min: 0, interval: 0.25 }
  if (key === 'saturated_fraction') return { min: 0, interval: high ? Math.min(0.25, niceCeiling(high / 4)) : 0.25 }
  if (key === 'delta_chosen' || key === 'delta_rejected') {
    // Keep the two error axes comparable: one zero line and equal units per division.
    const interval = niceCeiling((Math.max(-low, high) || 0.0001) / 2)
    return { min: -2 * interval, interval }
  }
  if (low === 0) return { min: 0, interval: niceCeiling((high || (key === 'margin' ? 0.0001 : 1)) / 4) }
  if (high === 0) {
    const interval = niceCeiling(-low / 4)
    return { min: -4 * interval, interval }
  }
  const below = Math.max(1, Math.min(3, Math.round(-low / (high - low) * 4)))
  const interval = niceCeiling(Math.max(-low / below, high / (4 - below)))
  return { min: -below * interval, interval }
}

export function nearestIndex(xs: number[], x: number) {
  let left = 0, right = xs.length - 1
  while (left < right) {
    const mid = Math.floor((left + right) / 2)
    if (x < (xs[mid] + xs[mid + 1]) / 2) right = mid
    else left = mid + 1
  }
  return left
}

// The API returns ordered steps. Use the real step distance even when diagnostics are missing.
export function trendPlot(rows: DpoStep[], group: Group) {
  const start = rows[0].step, end = rows[rows.length - 1].step
  const project = (step: number) => start === end ? 50 : (step - start) / (end - start) * 100
  const xs = rows.map(row => project(row.step))
  const count = Math.min(5, end - start)
  const ticks = Array.from({ length: count + 1 }, (_, i) => {
    const step = start + Math.round((end - start) * i / (count || 1))
    return { step, x: project(step) }
  })
  const panels = charts.map(keys => {
    const series = keys.map(key => rows.map(row => valueAt(row, group, key)))
    const shared = keys[0] === 'delta_chosen'
    return keys.map((key, j) => {
      let low = 0, high = 0
      for (const values of shared ? series : [series[j]]) {
        for (const value of values) if (value !== null) {
          low = Math.min(low, value)
          high = Math.max(high, value)
        }
      }
      const { min, interval } = scale(key, low, high)
      const labels = Array.from({ length: 5 }, (_, i) => tickLabel(key, min + interval * i))
      const ys = series[j].map(v => v === null ? null : 100 - (v - min) / interval * 25)
      const points: { x: number; y: number }[] = []
      let path = ''
      ys.forEach((y, i) => {
        if (y === null) return
        const fromPrev = ys[i - 1] != null && rows[i - 1].step + 1 === rows[i].step
        const toNext = ys[i + 1] != null && rows[i].step + 1 === rows[i + 1].step
        path += (fromPrev ? 'L' : 'M') + xs[i].toFixed(3) + ' ' + y.toFixed(3)
        if (rows.length <= 32 || (!fromPrev && !toNext)) points.push({ x: xs[i], y })
      })
      return { key, labels, path, points, ys }
    })
  })
  return { xs, ticks, panels }
}
