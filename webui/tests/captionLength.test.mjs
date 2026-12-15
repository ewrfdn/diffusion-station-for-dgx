import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { fileURLToPath, URL, URLSearchParams } from 'node:url'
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
const { captionTextFilters, CaptionLength, CaptionLengthFilter } = await server.ssrLoadModule('/src/CaptionLength.tsx')

test('length limits preserve zero, exact lengths, one-sided bounds and the search query', () => {
  const params = (min, max, search = '') => {
    const { query, error } = captionTextFilters(search, { min, max })
    assert.equal(error, '')
    return Object.fromEntries(new URLSearchParams(query))
  }
  assert.deepEqual(params('', ''), {})
  assert.deepEqual(params('0', '0'), { min_caption_chars: '0', max_caption_chars: '0' })
  assert.deepEqual(params('', '040', ' a&b '), { q: 'a&b', max_caption_chars: '40' })
  const largest = String(Number.MAX_SAFE_INTEGER)
  assert.deepEqual(params(largest, ''), { min_caption_chars: largest })
})

test('invalid ranges produce accessible feedback without query parameters', () => {
  for (const min of ['-1', '0.5', '1e2', 'invalid', '9007199254740992', '11']) {
    const value = { min, max: '10' }
    const { error, query } = captionTextFilters('', value)
    assert.equal(query, '')
    assert.ok(error)
    const html = renderToStaticMarkup(createElement(CaptionLengthFilter, { value, error }))
    assert.match(html, /aria-invalid="true"/)
    assert.match(html, /role="alert"/)
    assert.match(html, /清空字符数筛选/)
  }
})

test('length counts Unicode code points after trimming surrounding whitespace', () => {
  const render = text => renderToStaticMarkup(createElement(CaptionLength, { text }))
  assert.match(render(null), />0 字符</)
  assert.match(render(' \n\t '), />0 字符</)
  assert.match(render('　猫🐾\n灯　'), />4 字符</)
  assert.match(render('\u0085\u001c猫\u001f'), />1 字符</)
  assert.match(render('\ufeff猫'), />2 字符</)
})
