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
const { KeyTable, McpConnection, keyNameError, copyKeyText } = await server.ssrLoadModule('/src/McpKeys.tsx')
const render = (Component, props) => renderToStaticMarkup(createElement(Component, props))
const key = {
  id: 1, name: 'Review', source: 'managed', enabled: true, masked_key: 'demo••••••••1234',
  created_at: '2026-12-15T08:00:00Z', last_used_at: null, token: 'must-not-render',
}

test('key list shows masks, source, status and dates without the raw secret', () => {
  const env = { ...key, id: 2, name: 'MCP_API_KEY', source: 'env', enabled: false, last_used_at: '2026-12-15T09:00:00Z' }
  const html = render(KeyTable, { items: [key, env] })
  assert.doesNotMatch(html, /must-not-render/)
  for (const text of [key.masked_key, '工作台生成', '环境变量', '暂无记录', env.last_used_at, '禁用密钥 Review', '启用密钥 MCP_API_KEY']) {
    assert.ok(html.includes(text))
  }
  assert.match(html, /复制密钥 MCP_API_KEY/)
  assert.match(html, /删除密钥 MCP_API_KEY/)
  assert.match(render(KeyTable, { items: [] }), /暂无 MCP 密钥/)
})

test('connection instructions use the backend endpoint unless a public origin is configured', () => {
  const local_endpoint = 'http://127.0.0.1:8100/mcp'
  const local = render(McpConnection, { public_origin: '', local_endpoint })
  assert.ok(local.includes(local_endpoint))
  assert.match(local, /SSH 端口转发/)
  const remote = render(McpConnection, { public_origin: 'https://labels.example.com', local_endpoint })
  assert.ok(remote.includes('https://labels.example.com/mcp'))
  assert.ok(!remote.includes(local_endpoint))
})

test('key names validate after trimming and count Unicode code points', () => {
  assert.match(keyNameError(' REVIEW ', [key]), /同名/)
  assert.match(keyNameError('  ', []), /不能为空/)
  assert.equal(keyNameError(' ' + '🔑'.repeat(80) + ' ', []), '')
  assert.match(keyNameError('🔑'.repeat(81), []), /80/)
})

test('clipboard prefers native writes and removes temporary text even if fallback copy is blocked', async t => {
  function provide(name, value) {
    const original = Object.getOwnPropertyDescriptor(globalThis, name)
    Object.defineProperty(globalThis, name, { configurable: true, value })
    t.after(() => original ? Object.defineProperty(globalThis, name, original) : delete globalThis[name])
  }
  let copied
  const browser = { clipboard: { writeText: async text => { copied = text } } }
  provide('navigator', browser)
  assert.equal(await copyKeyText(key.token), true)
  assert.equal(copied, key.token)
  delete browser.clipboard
  let attached
  const doc = {
    createElement: () => ({ style: {}, focus() {}, select() {}, remove() { attached = null } }),
    body: { append: field => { attached = field } },
    execCommand: command => command === 'copy' && attached.value === key.token,
  }
  provide('document', doc)
  provide('HTMLElement', class {})
  assert.equal(await copyKeyText(key.token), true)
  assert.equal(attached, null)
  doc.execCommand = () => { throw new Error('blocked') }
  assert.equal(await copyKeyText(key.token), false)
  assert.equal(attached, null)
})
