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
const { CaptionLength, CaptionScore, CaptionSummary, CaptionTextCell } = await server.ssrLoadModule('/src/CaptionSummary.tsx')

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

const scores = { clarity: 4, cleanliness: 0, style: 3, structure: 2, composition: 1, information: 3 }
const detailedScore = attribute => renderToStaticMarkup(createElement(CaptionScore, { item: { attribute }, detailed: true }))

test('cards and table cells show the decision and fatal defect without expanding the six scores', () => {
  for (const component of [CaptionSummary, CaptionTextCell]) {
    const attribute = { total_score: 0, grade: 'D', decision: '排除', fatal_defect: true, scores }
    const html = renderToStaticMarkup(createElement(component, { item: { caption: '猫', attribute } }))
    assert.match(html, /0 分 · D 级.*>排除<.*>硬伤<.*1 字符/)
    assert.doesNotMatch(html, /清晰度|六维评分/)
  }
})

test('the viewer shows each recorded score and its scale, including zero, even for excluded images', () => {
  const html = detailedScore({ total_score: 0, grade: 'D', decision: '排除', fatal_defect: true, scores, reason: '水印遮挡' })
  assert.match(html, /排除.*硬伤.*六维评分.*水印遮挡/)
  const labels = ['清晰度', '纯净度', '画风信息', '主体结构', '构图空间', '有效信息']
  const rows = Array.from(html.matchAll(/<dt>(.*?)<\/dt><dd>(.*?)<\/dd>/g))
  assert.deepEqual(rows.map(row => row[1]), labels)
  rows.forEach(([, , value], index) => {
    const expected = Object.values(scores)[index]
    assert.ok(value.includes(`<strong>${expected}</strong> / 4`))
    assert.equal(value.match(/class="filled"/g)?.length ?? 0, expected)
  })
  assert.match(detailedScore({ decision: '保留', fatal_defect: false }), />保留<.*无硬伤/)
})

test('unreadable, legacy and malformed attributes never infer scores, defects or decisions', () => {
  const missing = Object.fromEntries(Object.keys(scores).map(key => [key, null]))
  const unreadable = detailedScore({ fatal_defect: null, scores: missing, decision: '复核', reason: '文件损坏' })
  assert.match(unreadable, /无法判读.*复核.*文件损坏/)
  assert.doesNotMatch(unreadable, /0 分|六维评分|硬伤/)
  for (const attribute of [
    { total_score: 89, grade: 'A', reason: '光线清楚' },
    { scores: [], fatal_defect: 'true', decision: '其他' },
    { scores: { style: 5, structure: false, information: '4', clarity: 2.5 } },
  ]) {
    assert.doesNotMatch(detailedScore(attribute), /六维评分|硬伤|无法判读|保留|排除|复核|其他/)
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
