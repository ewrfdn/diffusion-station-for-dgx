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
const { appendJobs, refreshJobs, emptyJobs } = await server.ssrLoadModule('/src/training/jobPages.ts')
const { default: JobTable } = await server.ssrLoadModule('/src/training/JobTable.tsx')
const { default: Overview } = await server.ssrLoadModule('/src/training/TrainingOverview.tsx')

function fixture(t) {
  const rows = Array.from({ length: 25 }, (_, i) => ({
    id: String(100 - i), status: 'succeeded', current_step: 5, total_steps: 5,
  }))
  const calls = []
  const signal = new globalThis.AbortController().signal
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(options.signal, signal)
    const url = new URL(path, 'http://localhost')
    assert.equal(url.pathname, '/api/training/jobs')
    const offset = Number(url.searchParams.get('offset'))
    const limit = Number(url.searchParams.get('limit'))
    calls.push([offset, limit])
    return globalThis.Response.json({
      total: rows.length, active: rows.filter(r => r.status === 'running').length, items: rows.slice(offset, offset + limit),
    })
  })
  return { rows, calls, signal }
}

test('loading history appends in order and idle polling retains the loaded window', async t => {
  const { calls, signal, rows } = fixture(t)
  let jobs = await refreshJobs(emptyJobs, signal, false)
  assert.equal(jobs.items.length, 10)
  jobs = await appendJobs(jobs, signal)
  jobs = await refreshJobs(jobs, signal, true)
  assert.equal(jobs.items.length, 20)
  assert.deepEqual(calls, [[0, 10], [10, 10], [0, 10]])
  jobs = await appendJobs(jobs, signal)
  assert.deepEqual(jobs.items, rows)
  const html = renderToStaticMarkup(createElement(JobTable, { jobs: jobs.items, total: jobs.total }))
  assert.doesNotMatch(html, /job-load-more/)
})

test('global counts include active jobs outside the visible set and running rows continue to refresh', async t => {
  const { signal, rows } = fixture(t)
  rows[15].status = 'running'
  const first = await refreshJobs(emptyJobs, signal, false)
  const html = renderToStaticMarkup(createElement(Overview, {
    data: { caches: [], loraAssets: [], cluster: null, trainJobs: first },
  }))
  assert.match(html, /<strong>1<small> \/ 25<\/small>/)
  const next = await appendJobs(first, signal)
  rows[15].training_time_sec = 222
  const updated = await refreshJobs(next, signal, true)
  assert.deepEqual(updated.items, rows.slice(0, 20))
  const retry = renderToStaticMarkup(createElement(JobTable, { jobs: first.items, total: first.total, moreError: true }))
  assert.match(retry, /加载失败，点击重试/)
})

test('insertions and deletions repair shifted page boundaries without duplicates or lost rows', async t => {
  const { signal, rows } = fixture(t)
  const first = await refreshJobs(emptyJobs, signal, false)
  rows.unshift({ ...rows[0], id: 'new' })
  let jobs = await appendJobs(first, signal)
  assert.deepEqual(jobs.items, rows.slice(0, jobs.items.length))
  jobs = await appendJobs(jobs, signal)
  rows.splice(12, 1)
  jobs = await refreshJobs(jobs, signal, false)
  assert.deepEqual(jobs.items, rows.slice(0, jobs.items.length))
  assert.equal(jobs.total, 25)
})
