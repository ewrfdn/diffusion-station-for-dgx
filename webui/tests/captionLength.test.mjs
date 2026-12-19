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
const { captionFilters, emptyCaptionRanges, CaptionFilters } = await server.ssrLoadModule('/src/CaptionFilters.tsx')
const { CaptionLength, CaptionSummary, CaptionTextCell } = await server.ssrLoadModule('/src/CaptionSummary.tsx')

test('length limits preserve zero, exact lengths, one-sided bounds and the search query', () => {
  const params = (min, max, search = '') => {
    const { query, errors } = captionFilters(search, { ...emptyCaptionRanges, length: { min, max } })
    assert.equal(errors.length, '')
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
    const value = { ...emptyCaptionRanges, length: { min, max: '10' } }
    const { errors, query } = captionFilters('', value)
    assert.equal(query, '')
    assert.ok(errors.length)
    const html = renderToStaticMarkup(createElement(CaptionFilters, { value, errors }))
    assert.match(html, /aria-invalid="true"/)
    assert.match(html, /role="alert"/)
    assert.match(html, /清空字符数筛选/)
  }
})

test('caption scores support zero, exact matches, one-sided bounds and combined filters', () => {
  const params = (min, max, search = '', length = emptyCaptionRanges.length) => {
    const { query, errors } = captionFilters(search, { length, score: { min, max } })
    assert.deepEqual(errors, { length: '', score: '' })
    return Object.fromEntries(new URLSearchParams(query))
  }
  assert.deepEqual(params('0', '0'), { min_total_score: '0', max_total_score: '0' })
  assert.deepEqual(params('', '049'), { max_total_score: '49' })
  assert.deepEqual(params('100', ''), { min_total_score: '100' })
  assert.deepEqual(params('80', '90', ' a&b ', { min: '0', max: '24' }), {
    q: 'a&b', min_caption_chars: '0', max_caption_chars: '24', min_total_score: '80', max_total_score: '90',
  })
})

test('invalid caption scores mark only the score fields and block the query', () => {
  for (const [min, max] of [['-1', ''], ['', '101'], ['1e2', ''], ['0.5', ''], ['81', '80']]) {
    const value = { length: { min: '1', max: '' }, score: { min, max } }
    const { query, errors } = captionFilters('cat', value)
    assert.equal(query, '')
    assert.equal(errors.length, '')
    assert.ok(errors.score)
    const html = renderToStaticMarkup(createElement(CaptionFilters, { value, errors }))
    assert.equal(html.match(/aria-invalid="true"/g).length, 2)
    assert.match(html, /最低分.*最高分.*清空评分筛选.*role="alert"/)
  }
})

test('cards and table cells show saved scores and grades without inferring missing values', () => {
  for (const component of [CaptionSummary, CaptionTextCell]) {
    const render = attribute => renderToStaticMarkup(createElement(component, { item: { caption: '猫', attribute } }))
    assert.match(render({ total_score: 0, grade: 'D', reason: '主体模糊' }), /title="主体模糊">0 分 · D 级<.*1 字符/)
    assert.match(render({ total_score: 100 }), />100 分</)
    assert.match(render({ grade: 'A' }), />A 级</)
    assert.match(render({ reason: '仅有理由' }), /暂无总分/)
    for (const total_score of [undefined, null, false, 100.5, -1, '90', {}]) {
      assert.match(render({ total_score, grade: {}, reason: [] }), /未评分/)
    }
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
