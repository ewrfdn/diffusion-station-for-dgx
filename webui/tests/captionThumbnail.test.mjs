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
const { default: CaptionThumbnail } = await server.ssrLoadModule('/src/CaptionThumbnail.tsx')
const render = sha256 => renderToStaticMarkup(createElement(CaptionThumbnail, { sha256, alt: '街景.jpg' }))

test('caption previews load a lazy WebP at the canonical SHA-256 URL', () => {
  const hash = '0123456789abcDEF'.repeat(4)
  const html = render(hash)
  assert.ok(html.includes(`src="/api/thumbnails/${hash.toLowerCase()}.webp"`))
  assert.match(html, /alt="街景\.jpg"/)
  assert.match(html, /loading="lazy"/)
  assert.match(html, /decoding="async"/)
  assert.equal(render(hash.toLowerCase()), html)
})

test('missing and malformed SHA-256 values render only a placeholder', () => {
  for (const hash of [undefined, null, '', 'a'.repeat(63), 'a'.repeat(65), 'z'.repeat(64), '../image']) {
    const html = render(hash)
    assert.doesNotMatch(html, /<img|src=/)
    assert.match(html, /aria-label="暂无缩略图"/)
  }
})
