import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { fileURLToPath, URL } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)),
  configFile: false,
  server: { middlewareMode: true, watch: null, hmr: false },
  optimizeDeps: { noDiscovery: true },
})
after(() => server.close())
const { default: PrecacheJobs, isActivePrecache } = await server.ssrLoadModule('/src/training/PrecacheJobs.tsx')

const encoding = {
  id: 'test', feature_cache_id: 'fc_720p', target_nodes: ['node-a', 'node-b'],
  current_stage: 'P_ENCODING', status: 'running', can_pause: true, can_resume: false,
  processed_count: 7377, total_count: 9210, samples_per_sec: 2.07, eta_seconds: 886,
}
const render = (jobs, busyId = '') => renderToStaticMarkup(createElement(PrecacheJobs, { jobs, busyId }))

test('live progress shows aggregate speed, counts and remaining time only during encoding', () => {
  const html = render([encoding])
  assert.match(html, /7,377 \/ 9,210/)
  assert.match(html, /80\.1%/)
  assert.match(html, /2\.07 张\/秒/)
  assert.match(html, /预计剩余 14 分 46 秒/)
  assert.match(html, /暂停构建 fc_720p/)
  assert.match(render([encoding], encoding.id), /<button[^>]+disabled/)
  assert.doesNotMatch(render([{ ...encoding, processed_count: 9209 }]), /100%/)
})

test('pause completion stops polling and enables continuation without showing stale rates', () => {
  const pausing = { ...encoding, status: 'pausing', can_pause: false }
  const paused = { ...pausing, status: 'paused', can_resume: true }
  assert.equal(isActivePrecache(pausing), true)
  assert.equal(isActivePrecache(paused), false)
  assert.doesNotMatch(render([pausing]), /<button|张\/秒|预计剩余/)
  const html = render([paused])
  assert.match(html, /继续构建 fc_720p/)
  assert.match(html, /7,377 \/ 9,210/)
  assert.doesNotMatch(html, /张\/秒|预计剩余/)
})

test('checking shows previous counts while final verification keeps completed encoding visible', () => {
  const job = { ...encoding, can_pause: false }
  const checking = render([{ ...job, current_stage: 'P_CHECKING' }])
  assert.match(checking, /核对已有缓存/)
  assert.match(checking, /上次记录 7,377 张，共 9,210 张/)
  assert.doesNotMatch(checking, /progressbar|张\/秒|预计剩余|<button/)
  const verifying = render([{ ...job, current_stage: 'P_VERIFYING', processed_count: job.total_count }])
  assert.match(verifying, /校验完整性/)
  assert.match(verifying, /9,210 \/ 9,210/)
  assert.match(verifying, /100%/)
  assert.doesNotMatch(verifying, /张\/秒|预计剩余|已完成|<button/)
})

test('a resumable legacy job remains discoverable past the recent job limit', () => {
  const failed = { ...encoding, status: 'failed', can_pause: false, can_resume: true, processed_count: 0 }
  const history = Array.from({ length: 15 }, (_, i) => ({ ...failed, id: String(i), can_resume: false }))
  const html = render([...history, failed])
  assert.match(html, /继续后核验已有缓存/)
  assert.equal(html.match(/继续构建/g)?.length, 1)
  assert.doesNotMatch(render(history), /<button/)
})
