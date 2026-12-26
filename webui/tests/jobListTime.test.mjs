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
const { default: JobTable } = await server.ssrLoadModule('/src/training/JobTable.tsx')
const { subscribeLanguage } = await server.ssrLoadModule('/src/i18n.ts')

function render(...jobs) {
  return renderToStaticMarkup(createElement(JobTable, {
    jobs: jobs.map((job, i) => ({
      id: String(i), display_name: 'Training', current_step: 1700, total_steps: 2685,
      status: 'running', latest_loss: 0.1448, ...job,
    })),
  }))
}

test('list renders each job’s own training time and step average without dividing by progress', () => {
  const rows = render(
    { training_time_sec: 104589.8, avg_step_time_sec: 91.838 },
    { status: 'cancelled', training_time_sec: 7200.4, avg_step_time_sec: 15 },
    { status: 'succeeded', training_time_sec: 0.4, avg_step_time_sec: 0.003 },
  ).split('<tbody>')[1].split('</tr>')
  assert.match(rows[0], /29:03:10.*平均 91\.84 秒\/步/)
  assert.match(rows[1], /02:00:00.*平均 15\.00 秒\/步/)
  assert.match(rows[2], /不足 1 秒.*平均 &lt;0\.01 秒\/步/)
})

test('missing or invalid timings are not guessed from start and finish times', () => {
  for (const value of [undefined, null, -1, 0, NaN, Infinity]) {
    const html = render({ started_at: '2026-12-23T09:00:00Z', finished_at: '2026-12-23T10:00:00Z',
      training_time_sec: value, avg_step_time_sec: value })
    assert.match(html, /class="job-total"[^>]*>—<\/span><small>—<\/small>/)
    assert.doesNotMatch(html, /NaN|Infinity|01:00:00/)
  }
})

test('training time units and exclusion hints are localized in the list', () => {
  const browser = new globalThis.EventTarget()
  browser.navigator = { languages: ['en-US'] }
  globalThis.window = browser
  const unsubscribe = subscribeLanguage(() => {})
  const job = { training_time_sec: 86400, avg_step_time_sec: 13.44 }
  try {
    assert.match(render(job), /Checkpoint saves, validation and pauses are excluded.*Training time.*24:00:00.*Avg 13\.44 s\/step/)
    browser.navigator.languages = ['zh-CN']
    browser.dispatchEvent(new globalThis.Event('languagechange'))
    assert.match(render(job), /不含保存、验证和暂停时间.*总训练时长.*24:00:00.*平均 13\.44 秒\/步/)
  } finally {
    unsubscribe()
    delete globalThis.window
  }
})
