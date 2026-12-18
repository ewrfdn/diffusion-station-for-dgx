import { t } from '../i18n'
import type { EvaluationRun } from './evaluations'

type TimingInput = Pick<EvaluationRun, 'status' | 'started_at' | 'finished_at' | 'generated' | 'attempt_generated' | 'retry_count'>

function clock(seconds: number) {
  return [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
    .map((value) => String(value).padStart(2, '0')).join(':')
}

function rate(value: number, places: number) {
  const rounded = value.toFixed(places)
  return Number(rounded) ? rounded : '<' + (10 ** -places).toFixed(places)
}

export function evaluationTiming(run: TimingInput, now: number) {
  const empty = { duration: '—', speed: '—', perImage: null }
  if (!run.started_at || run.status === 'queued') return empty
  const end = run.finished_at ? Date.parse(run.finished_at) : run.status === 'running' ? now : NaN
  const elapsed = (end - Date.parse(run.started_at)) / 1000
  if (!Number.isFinite(elapsed) || elapsed < 0) return empty

  const duration = clock(Math.floor(elapsed))
  // Overall progress includes retained images. Never count those in a retry's throughput.
  const count = run.retry_count ? run.attempt_generated : run.generated
  if (!count || count < 0 || !elapsed) return { ...empty, duration }
  return {
    duration,
    speed: t('{0} 张/分', rate(60 * count / elapsed, 2)),
    perImage: t('{0} 秒/张', rate(elapsed / count, 1)),
  }
}
