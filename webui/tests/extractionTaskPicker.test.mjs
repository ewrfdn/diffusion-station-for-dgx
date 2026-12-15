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
const { default: Picker, filterExtractionTasks } = await server.ssrLoadModule('/src/ExtractionTaskPicker.tsx')

const task = {
  task_type: 'video_extract', status: 'succeeded', deletion_pending: false, id: 'task-123',
  input_dir: 'D:\\input\\City Walk', output_dir: '/parent', result_dir: '/results/actual-folder',
  created_at: '2026-12-15T08:00:00Z', summary: { images_total: 1234, images_extracted: 2000 },
}
const render = props => renderToStaticMarkup(createElement(Picker, props))

test('only completed extractions with a result directory are selectable', () => {
  const invalid = [
    { task_type: 'image_caption' }, { status: 'pending' }, { status: 'running' }, { status: 'failed' },
    { deletion_pending: true }, { result_dir: null }, { result_dir: '' }, { result_dir: '  ' },
  ].map((overrides, index) => ({ ...task, ...overrides, id: String(index) }))
  assert.deepEqual(filterExtractionTasks([task, ...invalid], ''), [task])
  assert.match(render({ tasks: invalid }), /暂无可选的抽帧任务/)
})

test('search matches input folders, real output directories and IDs and keeps the original task', () => {
  for (const query of [' city walk ', 'RESULTS/actual', 'TASK-123']) {
    assert.equal(filterExtractionTasks([task], query)[0], task)
  }
  assert.deepEqual(filterExtractionTasks([task], '/parent'), [])
})

test('selected row shows the folder name, complete result path, creation time and retained count', () => {
  const html = render({ tasks: [task], selectedId: task.id })
  assert.match(html, /aria-current="true"/)
  assert.match(html, />City Walk<\/strong>/)
  assert.ok(html.includes('>' + task.result_dir + '</code>'))
  assert.ok(html.includes(task.created_at))
  assert.match(html, /1,234 张/)
  assert.doesNotMatch(html, /2,000 张|\/parent/)
  assert.match(render({ tasks: [{ ...task, summary: { images_total: 0 } }] }), />0 张/)
})

test('loading and errors remain distinct from empty results', () => {
  assert.match(render({ tasks: null }), /正在读取抽帧任务/)
  const error = render({ tasks: null, error: '任务列表不可用' })
  assert.match(error, /任务列表不可用/)
  assert.doesNotMatch(error, /正在读取|暂无可选/)
})
