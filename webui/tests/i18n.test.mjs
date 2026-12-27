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

const { resolveLanguage, subscribeLanguage, setLanguage, t, formatDate, serviceError, english } =
  await server.ssrLoadModule('/src/i18n.ts')
const { trainingPages } = await server.ssrLoadModule('/src/training/navigation.ts')
const { resolutionLabel } = await server.ssrLoadModule('/src/training/cacheModels.ts')
const { default: Training } = await server.ssrLoadModule('/src/Training.tsx')
const { WeightSourceField } = await server.ssrLoadModule('/src/training/EvaluationDialog.tsx')
const { evaluationTiming } = await server.ssrLoadModule('/src/training/evaluationTiming.ts')
const { evaluationSources } = await server.ssrLoadModule('/src/training/evaluations.ts')
const { default: SampleMatrix } = await server.ssrLoadModule('/src/training/SampleMatrix.tsx')
const { captionDraft, captionUpdate } = await server.ssrLoadModule('/src/CaptionViewer.tsx')
const { captionItemStatusLabels } = await server.ssrLoadModule('/src/components.tsx')

test('language preferences are matched in order, with Chinese as the fallback', () => {
  assert.equal(resolveLanguage(['fr', 'en-GB', 'zh-CN']), 'en-US')
  assert.equal(resolveLanguage(['zh-Hant-TW', 'en']), 'zh-CN')
  assert.equal(resolveLanguage(['eng', 'EN_us']), 'en-US')
  assert.equal(resolveLanguage(['english', 'ja-JP']), 'zh-CN')
  assert.equal(resolveLanguage([]), 'zh-CN')
})

test('every English translation preserves its original placeholders', () => {
  const slots = text => (text.match(/\{\d+\}/g) ?? []).sort()
  for (const [source, translation] of Object.entries(english)) {
    assert.ok(translation.trim(), source)
    assert.deepEqual(slots(translation), slots(source), source)
  }
})

test('browser language changes update navigation, statuses, dates and samples without translating user data', () => {
  const browser = new globalThis.EventTarget()
  browser.navigator = { languages: [], language: 'en-GB' }
  globalThis.window = browser
  const listeners = []
  const unsubscribe = subscribeLanguage(() => listeners.push(t('登录')))
  const render = () => renderToStaticMarkup(createElement(Training, { page: trainingPages.find(p => p.id === 'training-validation'), routeId: null }))
  const timestamp = '2026-12-15T08:00:00Z'
  const fourK = { name: '4k_ar', mode: 'max_pixels', max_pixels: 8294400, align_multiple: 32,
    label: '4K 动态长宽比 (16:9 -> 3840x2144, 8040 Token)' }
  const legacy = { ...fourK, label: '4K 动态长宽比 (16:9 -> 3840x2144, 8040 Token, 4K 多尺度·仅 B=1)' }
  try {
    assert.match(render(), /New validation job/)
    assert.equal(resolutionLabel(legacy), '4K · Dynamic aspect ratio (3840×2160 → 3840×2144, 8,040 tokens)')
    assert.equal(resolutionLabel(fourK), resolutionLabel(legacy))
    assert.equal(resolutionLabel({ ...fourK, label: 'Custom 4K' }), 'Custom 4K')
    const timing = evaluationTiming({ started_at: '2026-12-18T10:00:00Z', status: 'running', generated: 4 },
      Date.parse('2026-12-18T10:02:00Z'))
    assert.equal(timing.speed, '2.00 images/min')
    assert.equal(timing.perImage, '30.0 s/image')
    const options = evaluationSources([], [{ id: 'ck', job_id: 'job', job_name: '训练任务', step: 9 }], '')
    const source = renderToStaticMarkup(createElement(WeightSourceField, { options, source: options.training[0], batch: true, onChange() {} }))
    assert.match(source, /Weight type/)
    assert.match(source, /Training checkpoints/)
    assert.match(source, /Keep the original file for retries/)
    assert.match(source, /训练任务 · Step 9 · job/)
    assert.equal(captionItemStatusLabels.succeeded, 'Completed')
    const date = formatDate(timestamp)
    const item = { caption: '验证采样', tags: ['城市', '夜景'] }
    const draft = captionDraft(item)
    const samples = [{ id: 'one', prompt_text: '验证采样', prompt_index: 0, step: 0 }]
    const html = renderToStaticMarkup(createElement(SampleMatrix, { samples }))
    assert.match(html, /Validation samples/)
    assert.match(html, /<span>验证采样<\/span>/)
    assert.equal(t('提示词 #{0} · {1}', 0, '原文 $& {0}'), 'Prompt #0 · 原文 $& {0}')
    assert.equal(serviceError('训练任务不存在'), 'Training job not found.')
    assert.equal(t('上传 ZIP'), 'Upload ZIP')
    assert.equal(t('调用 #{0}', 7910), 'Call #7910')
    assert.equal(t('第 {0} 次', 2), 'Attempt 2')
    assert.equal(t('正在上传 {0}%', 50), 'Uploading 50%')
    assert.equal(serviceError('ZIP 压缩包不能超过 2 GB'), 'The ZIP archive must be 2 GB or smaller.')
    assert.equal(serviceError('ZIP 中的图片「图/你好.jpg」损坏或格式不受支持'), 'Damaged or unsupported image “图/你好.jpg” in ZIP.')
    assert.equal(t('允许导入无标注图片'), 'Include images without annotations')
    assert.equal(serviceError('标注文件「图/街景.json」校验失败，标注缺少必填字段 $.scores.style'),
      'Invalid annotation in “图/街景.json”. Missing required fields $.scores.style.')
    assert.match(serviceError('标注文件「图/街景.json」校验失败，标注总分与硬伤判定或六项评分不符，total_score 应为 88'),
      /total_score to be 88/)
    assert.match(serviceError('训练端尚不支持原始 Checkpoint，请升级 Master Agent 至 0.5.0 或以上'), /Master Agent 0\.5\.0 or later/)
    assert.match(serviceError('评测正在使用该 Checkpoint，请先取消评测或等待结束'), /Cancel it or wait/)
    assert.match(serviceError('所选 Checkpoint 已清理、文件异常或基座模型不可用'), /base model is unavailable/)
    assert.match(serviceError('所选 Checkpoint 的训练参数无效'), /invalid training parameters/)
    assert.match(serviceError('Checkpoint 文件与记录不一致'), /does not match its record/)
    assert.match(serviceError('批量任务需要 1 至 4096 条提示词'), /1–4096 prompts/)
    assert.match(serviceError('Value error, DPO 批量任务只支持随机种子，或在每词 1 张时使用固定种子'),
      /a fixed seed for one image per prompt/)
    assert.equal(serviceError('模型服务返回 原文'), '模型服务返回 原文')
    assert.equal(serviceError('constructor'), 'constructor')

    browser.navigator.languages = ['zh-CN', 'en-US']
    browser.dispatchEvent(new globalThis.Event('languagechange'))
    assert.match(render(), /新建验证任务/)
    assert.equal(resolutionLabel(legacy), '4K · 动态长宽比 (3840×2160 → 3840×2144, 8040 Token)')
    assert.equal(captionItemStatusLabels.succeeded, '已完成')
    assert.notEqual(formatDate(timestamp), date)
    assert.equal(captionUpdate(item, draft).changed, false)
    assert.equal(serviceError('训练任务不存在'), '训练任务不存在')
    unsubscribe()
    browser.navigator.languages = ['en']
    browser.dispatchEvent(new globalThis.Event('languagechange'))
    assert.deepEqual(listeners, ['Sign in', '登录'])
  } finally {
    unsubscribe()
    delete globalThis.window
  }
})

test('manual language preference persists, can follow the browser again and never needs reload', () => {
  const browser = new globalThis.EventTarget()
  const storage = new Map()
  browser.navigator = { languages: ['zh'] }
  browser.localStorage = { setItem: (key, value) => storage.set(key, value) }
  globalThis.window = browser
  const unsubscribe = subscribeLanguage(() => {})
  try {
    setLanguage('en-US')
    assert.equal(storage.get('diffusion-station.language'), 'en-US')
    browser.dispatchEvent(new globalThis.Event('languagechange'))
    assert.equal(t('登录'), 'Sign in')
    setLanguage('auto')
    assert.equal(t('登录'), '登录')
  } finally {
    unsubscribe()
    delete globalThis.window
  }
})
