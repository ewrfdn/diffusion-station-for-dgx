import assert from 'node:assert/strict'
import { text } from 'node:stream/consumers'
import { after, test } from 'node:test'
import { fileURLToPath, URL } from 'node:url'
import { createElement } from 'react'
import { renderToReadableStream, renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)),
  configFile: false,
  server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  optimizeDeps: { noDiscovery: true },
})
after(() => server.close())
const { Workspace } = await server.ssrLoadModule('/src/App.tsx')
const { CollectionTable } = await server.ssrLoadModule('/src/CollectionManager.tsx')
const { collectionRows } = await server.ssrLoadModule('/src/datasetSources.ts')
const { default: CollectionDialog, importSummary } = await server.ssrLoadModule('/src/CollectionDialog.tsx')

const active = {
  id: 'city-3', name: '街景 Night', description: '雨天拍摄', status: 'active', busy: false,
  active_total: 42, deleted_total: 8, created_at: '2026-12-15T08:00:00Z', updated_at: '2026-12-15T09:00:00Z',
}
const busy = { ...active, id: 'city-4', name: '街景 Day', description: '', busy: true }
const deleted = { ...active, id: 'old-5', name: '旧街景', status: 'deleted' }
const table = collection => renderToStaticMarkup(createElement(CollectionTable, { items: [collection], onAction() {} }))

test('the collection management hash activates its own menu and loads the standalone page', async t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'location')
  Object.defineProperty(globalThis, 'location', { configurable: true, value: { hash: '#/caption-collections' } })
  t.after(() => previous ? Object.defineProperty(globalThis, 'location', previous) : delete globalThis.location)
  const stream = await renderToReadableStream(createElement(Workspace))
  await stream.allReady
  const html = await text(stream)
  assert.match(html, /href="#\/caption-collections" aria-current="page"[^>]*>.*?标注集合管理<\/a>/)
  assert.match(html, /<h1>标注集合管理<\/h1>/)
  assert.match(html, /新建集合/)
  assert.doesNotMatch(html, /href="#\/(?:captions|caption-tasks)" aria-current/)
})

test('collection search matches name, description and ID within the chosen status', () => {
  const items = [active, deleted, busy]
  const search = (query, status = 'active') => collectionRows(items, status, query)
  assert.deepEqual(search('  '), [active, busy])
  assert.deepEqual(search('街景'), [active, busy])
  assert.deepEqual(search(' night '), [active])
  assert.deepEqual(search('雨天'), [active])
  assert.deepEqual(search('CITY-4'), [busy])
  assert.deepEqual(search('old-5'), [])
  assert.deepEqual(search('雨天', 'deleted'), [deleted])
  assert.deepEqual(search('city', 'deleted'), [])
})

test('only a new collection offers a single optional ZIP, skipping unannotated images by default', () => {
  const dialog = action => renderToStaticMarkup(createElement(CollectionDialog, { action }))
  const create = dialog({ type: 'create' })
  assert.match(create, /type="file" accept="\.zip,[^>]+>/)
  assert.doesNotMatch(create, /type="file"[^>]*(multiple|required)/)
  assert.match(create, /type="checkbox" name="allow_unannotated"/)
  assert.doesNotMatch(create, /type="checkbox"[^>]*checked/)
  assert.match(create, /默认跳过没有同名 JSON 的图片/)
  assert.match(create, /href="\/caption-example.json" download/)
  assert.match(create, /所有子目录合并到当前集合/)
  assert.match(create, /创建集合/)
  for (const type of ['edit', 'delete', 'restore']) {
    assert.doesNotMatch(dialog({ type, collection: active }), /type="file"|allow_unannotated|导入 ZIP/)
  }
})

test('import feedback distinguishes skipped images from retained empty captions and renames', () => {
  const result = { collection: active, imported: 1234, skipped: 5, unannotated: 0, renamed: 2 }
  assert.equal(importSummary(result), '已向「街景 Night」导入 1,234 张图片 · 已跳过 5 张无标注图片 · 已重命名 2 张同名图片')
  assert.equal(importSummary({ ...result, skipped: 0, renamed: 0, unannotated: 5 }),
    '已向「街景 Night」导入 1,234 张图片 · 其中 5 张为空标注')
})

test('active collections open in the caption gallery and only idle collections can be edited or deleted', () => {
  const html = table(active)
  for (const value of [active.name, active.description, '#/captions/city-3', '42', '已删除 8 条', '移入回收站']) {
    assert.ok(html.includes(value), value)
  }
  for (const action of ['阅览', '编辑', '删除']) assert.ok(html.includes(`aria-label="${action}集合 ${active.name}"`))
  assert.doesNotMatch(html, /<button[^>]*disabled|恢复集合|永久删除/)
  const pending = table(busy)
  assert.ok(pending.includes('#/captions/city-4'))
  assert.match(pending, /任务进行中/)
  assert.equal(pending.match(/<button[^>]*disabled/g)?.length, 2)
})

test('recycled collections can only be restored and the confirmation retains deleted item states', () => {
  const html = table(deleted)
  assert.ok(html.includes(`aria-label="恢复集合 ${deleted.name}"`))
  assert.doesNotMatch(html, /#\/captions\/|aria-label="(?:编辑|删除|阅览)集合|永久删除|彻底删除/)
  assert.match(table({ ...deleted, busy: true }), /<button[^>]*disabled/)
  const confirmation = renderToStaticMarkup(createElement(CollectionDialog, {
    action: { type: 'restore', collection: deleted },
  }))
  assert.ok(confirmation.includes(deleted.name))
  assert.match(confirmation, /已软删除的标注仍保持原状态/)
  assert.match(confirmation, /确认恢复/)
})
