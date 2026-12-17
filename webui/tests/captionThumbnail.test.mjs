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
const { imageUrl } = await server.ssrLoadModule('/src/api.ts')
// Gallery's useSinglePane module reads the viewport when it is imported.
globalThis.window = { matchMedia: () => ({ matches: false }) }
const { ImageCard, ImagePreview } = await server.ssrLoadModule('/src/Gallery.tsx')
delete globalThis.window
const render = id => renderToStaticMarkup(createElement(Thumbnail, { id, type: 'caption', alt: '街景.jpg' }))

test('image URLs address one record and variant without exposing a file path or hash', () => {
  assert.equal(imageUrl(1, 'frame', 'original'), '/api/images/1?type=frame&variant=original')
  assert.equal(imageUrl('job#1/s?2', 'train_sample', 'thumbnail'), '/api/images/job%231%2Fs%3F2?type=train_sample&variant=thumbnail')
  assert.equal(imageUrl('same', 'eval_sample', 'original'), '/api/images/same?type=eval_sample&variant=original')
})

test('caption previews request a lazy thumbnail by caption item ID', () => {
  const html = render(27)
  assert.ok(html.includes('src="/api/images/27?type=caption&amp;variant=thumbnail"'))
  assert.match(html, /alt="街景\.jpg"/)
  assert.match(html, /loading="lazy"/)
  assert.match(html, /decoding="async"/)
})

test('missing IDs render a placeholder without requesting full-resolution images', () => {
  for (const id of [undefined, null, '']) {
    const html = render(id)
    assert.doesNotMatch(html, /<img|src=/)
    assert.match(html, /aria-label="暂无缩略图"/)
  }
})

const frame = {
  id: 27, path: 'video/frame_000001.jpg', url: '/api/tasks/task-1/images/video/frame_000001.jpg',
  video: 'video.mp4', phash: 'a'.repeat(16), file_sha256: 'B'.repeat(64), tags: [],
}

test('gallery and pHash cards use frame IDs regardless of hashes and preserve badges', () => {
  for (const [props, badge] of [
    [{ image: frame }, 'frame_000001.jpg'],
    [{ image: frame, representative: true }, '保留图'],
    [{ image: { ...frame, distance: 2, file_sha256: null } }, '距离 2'],
  ]) {
    const html = renderToStaticMarkup(createElement(ImageCard, props))
    assert.ok(html.includes(badge))
    assert.ok(html.includes('src="/api/images/27?type=frame&amp;variant=thumbnail"'))
    assert.ok(!html.includes(frame.url))
    assert.ok(!html.includes(frame.file_sha256))
  }
})

test('frame viewer requests the original by ID and retains the supplied URL only for legacy frames', () => {
  const legacy = { ...frame, id: null }
  const card = renderToStaticMarkup(createElement(ImageCard, { image: legacy }))
  assert.match(card, /暂无缩略图/)
  assert.doesNotMatch(card, /<img|src=/)
  const viewer = image => renderToStaticMarkup(createElement(ImagePreview, { image }))
  assert.ok(viewer(frame).includes('src="/api/images/27?type=frame&amp;variant=original"'))
  assert.ok(viewer(frame).includes(frame.file_sha256))
  assert.ok(viewer(legacy).includes(`src="${legacy.url}"`))
})
