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
const { default: Thumbnail } = await server.ssrLoadModule('/src/Thumbnail.tsx')
// Gallery's useSinglePane module reads the viewport when it is imported.
globalThis.window = { matchMedia: () => ({ matches: false }) }
const { ImageCard, ImagePreview } = await server.ssrLoadModule('/src/Gallery.tsx')
delete globalThis.window
const render = sha256 => renderToStaticMarkup(createElement(Thumbnail, { sha256, alt: '街景.jpg' }))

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

const frame = {
  path: 'video/frame_000001.jpg', url: '/api/tasks/task-1/images/video/frame_000001.jpg',
  video: 'video.mp4', phash: 'a'.repeat(16), file_sha256: 'B'.repeat(64), tags: [],
}

test('gallery and duplicate cards share the caption thumbnail URL and preserve badges', () => {
  const url = `/api/thumbnails/${frame.file_sha256.toLowerCase()}.webp`
  assert.ok(render(frame.file_sha256).includes(`src="${url}"`))
  for (const [props, badge] of [
    [{ image: frame }, 'frame_000001.jpg'],
    [{ image: frame, representative: true }, '保留图'],
    [{ image: { ...frame, distance: 2 } }, '距离 2'],
  ]) {
    const html = renderToStaticMarkup(createElement(ImageCard, props))
    assert.ok(html.includes(badge))
    assert.ok(html.includes(`src="${url}"`))
    assert.ok(!html.includes(frame.url))
  }
})

test('legacy frames without a hash have a placeholder and still open in the original viewer', () => {
  const legacy = { ...frame, file_sha256: null }
  const card = renderToStaticMarkup(createElement(ImageCard, { image: legacy }))
  assert.match(card, /暂无缩略图/)
  assert.doesNotMatch(card, /<img|src=/)
  for (const image of [frame, legacy]) {
    const viewer = renderToStaticMarkup(createElement(ImagePreview, { image }))
    assert.ok(viewer.includes(`src="${image.url}"`))
    assert.doesNotMatch(viewer, /\/api\/thumbnails\//)
  }
})
