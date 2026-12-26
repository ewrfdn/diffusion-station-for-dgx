import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { fileURLToPath, URL } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)),
  configFile: false,
  server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  optimizeDeps: { noDiscovery: true },
})
after(() => server.close())
const { estimateTrainingFinish } = await server.ssrLoadModule('/src/training/trainingTiming.ts')
const { default: TrainingFinish } = await server.ssrLoadModule('/src/training/TrainingFinish.tsx')

const start = Date.UTC(2026, 11, 23, 23, 59, 30)
const job = { current_stage: 'T_TRAINING', status: 'running', current_step: 3, total_steps: 10, spec: {} }
function history(n, { seconds = 10, extra = () => 0, origin = start } = {}) {
  let clock = origin
  return Array.from({ length: n }, (_, i) => {
    clock += 1000 * (seconds + extra(i))
    return { step: i + 1, step_time_sec: seconds, recorded_at: new Date(clock).toISOString() }
  })
}
function scheduled(save, validate) {
  return {
    training: { save_every_steps: save, eval_every_steps: validate },
    validation: { enabled: !!validate },
  }
}

test('anchors ETA to the last reported step and uses at most 100 recent step times', () => {
  const metrics = history(205, { seconds: 4 })
  metrics.forEach((m, i) => { if (i < 105 || i === 202) m.step_time_sec = 99 })
  const eta = estimateTrainingFinish({ ...job, total_steps: 240 }, metrics)
  assert.equal(eta.sampleCount, 100)
  assert.equal(eta.stepSeconds, 4)
  assert.equal(eta.finish, start + 240 * 4000)
})

test('a joint checkpoint and validation is counted once, including at the current step and off-cycle end', () => {
  const spec = scheduled(3, 3)
  const metrics = history(6, { extra: step => step === 3 ? 100 : 0 })
  const early = estimateTrainingFinish({ ...job, spec }, metrics.slice(0, 3))
  assert.equal(early.missingValidation, true)
  assert.equal(early.missingSave, true)
  const eta = estimateTrainingFinish({ ...job, spec }, metrics)
  assert.equal(eta.finish, start + (100 + 4 * 100) * 1000)
  assert.equal(eta.missingSave || eta.missingValidation, false)
  assert.equal(eta.staleAfter, eta.recorded + 220_000)
})

test('distinct schedules learn separate costs and allow a combined final save before the first overlap', () => {
  const spec = scheduled(2, 3)
  const metrics = history(5, { extra: step => step === 3 ? 40 : step === 2 || step === 4 ? 5 : 0 })
  const eta = estimateTrainingFinish({ ...job, spec }, metrics)
  // Saves 2,4,6,8,10 and validation 3,6,9,10.
  assert.equal(eta.finish, start + (100 + 5 * 5 + 4 * 40) * 1000)
  const disabled = estimateTrainingFinish({ ...job, spec: { ...spec, validation: { enabled: false } } }, metrics)
  assert.equal(disabled.finish, start + (100 + 5 * 5 + 40) * 1000)
  assert.equal(disabled.missingValidation, false)
})

test('a long off-cycle final validation is still included after the last optimizer update', () => {
  const spec = scheduled(3, 3)
  const metrics = history(10, { extra: step => step && step % 3 === 0 ? 240 : 0 })
  const eta = estimateTrainingFinish({ ...job, spec }, metrics)
  assert.equal(eta.finish, eta.recorded + 240_000)
  assert.ok(eta.staleAfter > eta.finish)
})

test('a resumed job excludes the interruption and does not use stale observations', () => {
  const spec = { ...scheduled(3, 3), expected_resume_step: 3 }
  const metrics = history(6, { extra: step => step === 3 ? 86400 : 0 })
  assert.equal(estimateTrainingFinish({ ...job, spec }, metrics.slice(0, 5)), null)
  const eta = estimateTrainingFinish({ ...job, spec }, metrics)
  assert.equal(eta.finish, start + (86400 + 100) * 1000)
  assert.equal(eta.missingValidation, true)
})

test('older points can use adjacent timestamps but skip missing steps, invalid dates and validation gaps', () => {
  const metrics = history(8, { extra: step => step === 3 ? 60 : 0 })
  for (const m of metrics) delete m.step_time_sec
  metrics.splice(4, 1)
  const eta = estimateTrainingFinish({ ...job, spec: scheduled(3, 3) }, metrics)
  assert.equal(eta.sampleCount, 3) // 1→2, 2→3 and 7→8
  assert.equal(eta.stepSeconds, 10)
  assert.equal(eta.missingValidation, true)
  metrics[1].recorded_at = 'not a date'
  assert.equal(estimateTrainingFinish({ ...job, spec: scheduled(3, 3) }, metrics), null)
})

test('insufficient data and non-training jobs never produce a finish timestamp', () => {
  const metrics = history(3)
  for (const patch of [{ status: 'queued' }, { status: 'cancelled' }, { status: 'failed' }, { status: 'succeeded' },
    { current_stage: 'T_PREFLIGHT' }, { current_stage: 'T_PUBLISHING' }, { total_steps: 0 }]) {
    assert.equal(estimateTrainingFinish({ ...job, ...patch }, metrics), null)
  }
  assert.equal(estimateTrainingFinish(job, []), null)
  assert.equal(estimateTrainingFinish(job, metrics.slice(0, 2)), null)
  metrics[2].recorded_at = 'bad timestamp'
  assert.equal(estimateTrainingFinish(job, metrics), null)
})

test('the job header shows a local estimate, pending overhead, stale state and actual completion', () => {
  const render = (patch, metrics) => renderToStaticMarkup(createElement(TrainingFinish, {
    job: { ...job, spec: scheduled(5, 5), ...patch }, metrics,
  }))
  const now = Date.now()
  const metrics = history(3, { origin: now - 30_000 })
  const html = render({}, metrics)
  assert.match(html, /预计完成/)
  assert.ok(html.includes(new Date(now + 70_000).toISOString()))
  assert.match(html, /暂未计入保存和验证/)
  assert.match(render({}, []), /估算中/)
  assert.match(render({ total_steps: 200 }, history(3, { origin: now - 200_000 })), /等待新的训练数据/)
  assert.match(render({ current_stage: 'T_PUBLISHING' }, metrics), /收尾/)
  assert.equal(render({ status: 'cancelled' }, metrics), '')
  const finished = render({ status: 'succeeded', finished_at: new Date(now).toISOString() }, metrics)
  assert.match(finished, /完成于/)
  assert.doesNotMatch(finished, /预计完成/)
})
