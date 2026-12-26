import type { Metric, TrainJob } from './jobs'

type TimingJob = Pick<TrainJob, 'spec' | 'status' | 'current_stage' | 'total_steps'>

function median(values: number[]) {
  if (!values.length) return null
  values.sort((a, b) => a - b)
  const mid = Math.floor(values.length / 2)
  return (values[mid] + values[Math.floor((values.length - 1) / 2)]) / 2
}

function commonInterval(a: number, b: number) {
  if (!a || !b) return 0
  let x = a
  let y = b
  while (y) [x, y] = [y, x % y]
  return a / x * b
}

/** The API supplies metrics in step order. A metric precedes that step's save and validation. */
export function estimateTrainingFinish(job: TimingJob, metrics: Metric[]) {
  const last = metrics.at(-1)
  const total = job.total_steps
  const resume = job.spec?.expected_resume_step ?? 0
  if (job.status !== 'running' || job.current_stage !== 'T_TRAINING' || !last ||
      !(total > 0 && last.step > resume && last.step <= total)) return null
  const step = last.step
  const recorded = Date.parse(last.recorded_at ?? '')
  if (!Number.isFinite(recorded)) return null

  const save = job.spec?.training?.save_every_steps ?? 0
  const validate = job.spec?.validation?.enabled ? job.spec.training?.eval_every_steps ?? 0 : 0
  const overhead = { save: [] as number[], validate: [] as number[], both: [] as number[] }
  const times: number[] = []
  function event(step: number) {
    const checkpoint = save > 0 && (step === total || step % save === 0)
    const validation = validate > 0 && (step === total || step % validate === 0)
    if (checkpoint && validation) return 'both'
    return checkpoint ? 'save' : validation ? 'validate' : null
  }
  for (let i = metrics.length - 1; i >= 0; i--) {
    const point = metrics[i]
    if (point.step <= resume) break
    const previous = metrics[i - 1]
    const adjacent = previous && previous.step > resume && previous.step + 1 === point.step
    const kind = adjacent && event(previous.step)
    const seconds = point.step_time_sec
    if (seconds != null && Number.isFinite(seconds) && seconds > 0) {
      if (times.length < 100) times.push(seconds)
      // Training resets its timer after saving and sampling. Measure only the gap
      // between adjacent updates, never an interruption across a resume boundary.
      if (kind && overhead[kind].length < 7) {
        const gap = (Date.parse(point.recorded_at ?? '') - Date.parse(previous.recorded_at ?? '')) / 1000
        if (gap > 0) overhead[kind].push(Math.max(0, gap - seconds))
      }
    } else if (adjacent && !kind && times.length < 100) {
      const gap = (Date.parse(point.recorded_at ?? '') - Date.parse(previous.recorded_at ?? '')) / 1000
      if (gap > 0) times.push(gap)
    }
  }
  if (times.length < 3) return null
  const stepSeconds = median(times)!
  // The final update always saves, and always validates when validation is enabled.
  // Count coincident events once, including any still pending at the latest metric.
  function count(interval: number) {
    return interval > 0 ? Math.floor((total - 1) / interval) - Math.floor((step - 1) / interval) + 1 : 0
  }
  const bothCount = count(commonInterval(save, validate))
  const saveCount = count(save) - bothCount
  const valCount = count(validate) - bothCount
  const bothTime = median(overhead.both)
  const saveTime = median(overhead.save)
  const valTime = median(overhead.validate)
  const costs = {
    save: saveTime ?? 0,
    validate: valTime ?? 0,
    both: bothTime ?? (saveTime ?? 0) + (valTime ?? 0),
  }
  const extra = saveCount * costs.save + valCount * costs.validate + bothCount * costs.both
  const finish = recorded + Math.round(((total - step) * stepSeconds + extra) * 1000)
  if (!Number.isFinite(new Date(finish).getTime())) return null
  const pending = event(step)
  const nextDelay = pending ? costs[pending] : 0
  return {
    finish, recorded, stepSeconds, sampleCount: times.length,
    staleAfter: recorded + (Math.max(120, 5 * stepSeconds) + nextDelay) * 1000,
    missingValidation: valTime == null && (valCount > 0 || (bothCount > 0 && bothTime == null)),
    missingSave: saveTime == null && (saveCount > 0 || (bothCount > 0 && bothTime == null)),
  }
}
