import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { fileURLToPath, URL } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)), configFile: false,
  server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  optimizeDeps: { noDiscovery: true },
})
after(() => server.close())
const { ConfirmDialog } = await server.ssrLoadModule('/src/components.tsx')
const { default: ClusterImagesTab, imageDeletionConfirmation, imageDeletionMessage } =
  await server.ssrLoadModule('/src/training/ClusterImagesTab.tsx')
const { GarbageCollectionDialog, ImageVerificationDialog, previewCollection, confirmCollection } =
  await server.ssrLoadModule('/src/training/RegistryDialogs.tsx')

const render = (component, props = {}) => renderToStaticMarkup(createElement(component, props))
const digest = 'sha256:' + 'a'.repeat(64)
const other = 'sha256:' + 'b'.repeat(64)

test('NUC controls are explicit and never shown for an older agent', () => {
  const images = [{ image_ref: 'example.com/repo:1', id: 'one', is_default: 1, image_digest: digest }]
  const props = { plugins: {}, images, cluster: { agent_online: true, nodes: [] } }
  assert.doesNotMatch(render(ClusterImagesTab, props), /核对版本|空间回收/)
  const page = render(ClusterImagesTab, { ...props, cluster: { ...props.cluster, registry_mode: 'nuc' } })
  assert.match(page, /核对版本.*空间回收.*平台登记记录.*不会自动同步/)
  assert.match(page, /disabled="" title="删除前请先切换默认镜像"/)
  assert.doesNotMatch(page, /type="password"/)
})

test('image deletion names the full target and provides separate cancel and destructive actions', () => {
  const ref = 'example.com/repo:' + 'a'.repeat(120)
  const html = render(ConfirmDialog, imageDeletionConfirmation(ref, null))
  assert.match(html, /<dialog[^>]*aria-labelledby="([^"]+)"[^>]*aria-describedby="([^"]+)".*<h2 id="\1">删除训练镜像<\/h2>.*id="\2"/s)
  assert.ok(html.includes(ref))
  assert.match(html, /清理节点上的本地镜像标签，保留训练缓存。\n历史训练任务和参数快照将保留。/)
  assert.match(html, /<button[^>]*>取消<\/button>.*<button[^>]*danger-button[^>]*>确认删除<\/button>/s)
  assert.doesNotMatch(html, /type="submit"/)
})

test('image deletion only warns about downtime for tags in the configured NUC registry', () => {
  const cluster = { registry_mode: 'nuc', registry_host: 'example.com:5000' }
  const local = imageDeletionConfirmation('example.com:5000/repo:1', cluster)
  const external = imageDeletionConfirmation('example.com:50001/repo:1', cluster)
  const legacy = imageDeletionConfirmation('example.com:5000/repo:1', {})
  assert.match(local.message, /短暂停止整个仓库的推拉。空间回收需另行确认/)
  assert.doesNotMatch(external.message, /短暂停止|私有仓库|空间回收/)
  assert.match(legacy.message, /尝试删除私有仓库中的对应版本/)
  assert.doesNotMatch(legacy.message, /短暂停止|空间回收/)
})

test('verification distinguishes matching, moved, missing and unregistered tags', () => {
  const result = {
    items: [
      { id: 'one', image_ref: 'repo:one', expected_digest: digest, registry_digest: other,
        nodes: { 'spark-1': null, 'spark-0': digest } },
      { id: 'two', image_ref: 'repo:two', expected_digest: other, registry_digest: null, nodes: {} },
    ],
    unregistered: ['repo:three'],
  }
  const page = render(ImageVerificationDialog, { result })
  assert.match(page, /仓库实测.*spark-0.*spark-1.*repo:one.*摘要不同.*摘要一致.*缺失或不可用/)
  assert.match(page, /repo:two.*缺失或不可用.*未登记的版本（1）.*repo:three/)
  assert.equal(page.match(/缺失或不可用/g).length, 4)
  assert.doesNotMatch(page, /type="submit"/)
})

test('confirmed NUC tag deletion does not claim collection and reports the job ID', () => {
  const result = { registry_status: 'deleted', gc_ran: false, gc_status: 'confirmation_required',
    registry_job_id: 'a'.repeat(24), deleted_nodes: ['spark-0', 'spark-1'] }
  const message = imageDeletionMessage('repo:one', result)
  assert.match(message, /repo:one.*请另行预演并确认空间回收.*spark-0, spark-1.*NUC 维护任务 a{24}/)
  assert.doesNotMatch(message, /已完成 GC/)
  assert.match(imageDeletionMessage('repo:two', { registry_status: 'deleted', gc_ran: true }), /已完成 GC/)
})

test('GC preview requires the separate panel password and discloses downtime and HTTP', () => {
  const page = render(GarbageCollectionDialog)
  assert.match(page, /整个 NUC 仓库.*短暂停止镜像推拉/)
  assert.match(page, /NUC 面板管理员密码.*type="password".*HTTP 明文传输.*开始预演/)
  assert.doesNotMatch(page, /确认回收/)
})

test('preview clears the password immediately and collection requires a nonempty, current preview and GC', async t => {
  const requests = []
  const preview = { preview: '1'.repeat(24), count: 4, bytes: 260, expires: Math.floor(Date.now() / 1000) + 600 }
  const field = { value: 'test-only' }
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    requests.push([url, options.method, JSON.parse(options.body)])
    return globalThis.Response.json(url.endsWith('/preview') ? preview : { count: 4, bytes: 128 })
  })
  const pending = previewCollection(field)
  assert.equal(field.value, '')
  assert.deepEqual(await pending, preview)
  for (const input of ['', 'gc', ' GC', 'GC ']) assert.equal(confirmCollection(preview, input), null)
  assert.equal(confirmCollection({ ...preview, expires: 1 }, 'GC'), null)
  assert.equal(confirmCollection({ ...preview, count: 0 }, 'GC'), null)
  assert.deepEqual(await confirmCollection(preview, 'GC'), { count: 4, bytes: 128 })
  assert.deepEqual(requests, [
    ['/api/training/images/gc/preview', 'POST', { password: 'test-only' }],
    ['/api/training/images/gc/collect', 'POST', { preview: preview.preview, confirm: 'GC' }],
  ])
})

test('denied NUC login clears the field, produces no collection request and keeps the app session', async t => {
  const fetch = t.mock.method(globalThis, 'fetch', async () => globalThis.Response.json({ detail: '拒绝登录' }, { status: 403 }))
  const field = { value: 'test-only' }
  await assert.rejects(previewCollection(field), /拒绝登录/)
  assert.equal(fetch.mock.callCount(), 1)
  assert.equal(field.value, '')
})
