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

const { default: LossChart } = await server.ssrLoadModule('/src/training/LossChart.tsx')
const render = metrics => renderToStaticMarkup(createElement(LossChart, { metrics }))
const point = { step: 42, ema_loss: 0.25, loss: 0.125 }

test('the selected loss point includes its local calendar date and time to the second', () => {
  const before = new Date(2026, 11, 31, 23, 59, 58).toISOString()
  const after = new Date(2027, 0, 1, 0, 0, 7, 321).toISOString()
  const html = render([{ ...point, step: 40, recorded_at: before }, { ...point, recorded_at: after }])
  assert.match(html, /aria-valuetext="Step 42, 2027-01-01 00:00:07, EMA 0\.2500, Loss 0\.1250"/)
})

test('missing or invalid timestamps keep the loss readout without borrowing an earlier time', () => {
  for (const recorded_at of [undefined, null, '', 'invalid']) {
    const html = render([{ ...point, step: 41, recorded_at: '2026-12-01T10:10:10Z' }, { ...point, recorded_at }])
    assert.match(html, /aria-valuetext="Step 42, EMA 0\.2500, Loss 0\.1250"/)
  }
  assert.doesNotMatch(render([]), /aria-valuetext/)
})
