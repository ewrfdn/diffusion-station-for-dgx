import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { fileURLToPath, URL } from 'node:url'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)),
  configFile: false,
  server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  optimizeDeps: { noDiscovery: true },
})
after(() => server.close())

const { ApiError, request } = await server.ssrLoadModule('/src/api.ts')
const { loginRetryLabel } = await server.ssrLoadModule('/src/App.tsx')
const { subscribeLanguage, serviceError } = await server.ssrLoadModule('/src/i18n.ts')
const detail = '登录尝试过于频繁，请稍后再试'

test('login respects Retry-After seconds only on 429 and never retries credentials automatically', async t => {
  const responses = [
    [401, '300', 0], [429, null, 0], [429, '-1', 0], [429, '5.5', 0], [429, '300', 300], [429, '86400', 86400],
  ]
  for (const [status, value, expected] of responses) {
    const headers = value === null ? {} : { 'Retry-After': value }
    const fetch = t.mock.method(globalThis, 'fetch', async () => globalThis.Response.json({ detail }, { status, headers }))
    await assert.rejects(request('/auth/login', { method: 'POST', body: { password: 'example' } }), error =>
      error instanceof ApiError && error.status === status && error.message === detail && error.retryAfterSeconds === expected)
    assert.equal(fetch.mock.callCount(), 1)
    fetch.mock.restore()
  }
})

test('retry labels cover short delays and every lock duration in both languages', () => {
  assert.equal(loginRetryLabel(1), '1 秒后重试')
  assert.equal(loginRetryLabel(300), '5 分钟后重试')
  assert.equal(loginRetryLabel(1800), '30 分钟后重试')
  assert.equal(loginRetryLabel(17940), '4 小时 59 分后重试')
  assert.equal(loginRetryLabel(18000), '5 小时后重试')
  assert.equal(loginRetryLabel(86400), '24 小时后重试')
  globalThis.window = new globalThis.EventTarget()
  globalThis.window.navigator = { languages: ['en-US'] }
  const unsubscribe = subscribeLanguage(() => {})
  try {
    assert.equal(serviceError(detail), 'Too many sign-in attempts. Try again later.')
    assert.equal(serviceError('登录服务暂不可用，请稍后再试'), 'Sign-in is temporarily unavailable. Try again later.')
    assert.equal(loginRetryLabel(299), 'Try again in 4m 59s')
  } finally {
    unsubscribe()
    delete globalThis.window
  }
})
