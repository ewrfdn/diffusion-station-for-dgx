import assert from 'node:assert/strict'
import { text } from 'node:stream/consumers'
import { after, test } from 'node:test'
import { fileURLToPath, URL } from 'node:url'
import { createElement } from 'react'
import { renderToReadableStream } from 'react-dom/server'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)),
  configFile: false,
  server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  optimizeDeps: { noDiscovery: true },
})
after(() => server.close())
const { Workspace } = await server.ssrLoadModule('/src/App.tsx')

test('workspace provides one title and keeps the current page actions available before the toolbar mounts', async t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'location')
  t.after(() => previous ? Object.defineProperty(globalThis, 'location', previous) : delete globalThis.location)
  for (const [path, label] of [['prompts', '提示词模板'], ['tasks', '抽帧任务'], ['models', '大模型配置']]) {
    Object.defineProperty(globalThis, 'location', { configurable: true, value: { hash: '#/' + path } })
    const stream = await renderToReadableStream(createElement(Workspace))
    await stream.allReady
    const html = await text(stream)
    assert.deepEqual(html.match(/<h1>.*?<\/h1>/g), [`<h1>${label}</h1>`])
    if (path === 'models' || path === 'prompts') {
      assert.doesNotMatch(html, /class="workspace-heading"/)
      assert.match(html, /class="settings-tabs"/)
    } else {
      assert.match(html, /class="workspace-heading".*class="workspace-actions"/s)
    }
    if (path === 'prompts') assert.match(html, /<h1>提示词模板<\/h1>.*新建模板<\/button>/s)
  }
})
