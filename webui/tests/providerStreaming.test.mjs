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
const { ProviderEditor, ProviderCard, providerPayload } = await server.ssrLoadModule('/src/Models.tsx')
const protocols = {
  gemini: { base_url: 'https://example.invalid/v1beta', endpoint: '/models/{model}:generateContent' },
  openai: { base_url: 'https://example.invalid/v1', endpoint: '/chat/completions' },
  anthropic: { base_url: 'https://example.invalid/v1', endpoint: '/messages' },
}
const legacy = {
  id: 1, name: 'Example', protocol: 'gemini', ...protocols.gemini, status: 'enabled',
  auth_type: 'default', has_api_key: true, models: [],
}
const editor = provider => renderToStaticMarkup(createElement(ProviderEditor, { protocols, provider }))

test('only new providers default to streaming and saved providers retain their mode', () => {
  assert.match(editor(), /id="provider-stream".*value="stream" selected=""/)
  for (const provider of [legacy, { ...legacy, stream: false }]) {
    const html = editor(provider)
    assert.match(html, /id="provider-stream".*value="standard" selected=""/)
    assert.doesNotMatch(html, /streamGenerateContent/)
    assert.match(renderToStaticMarkup(createElement(ProviderCard, { provider })), /非流式响应/)
  }
})

test('streaming is shown on the provider card and Gemini keeps its editable endpoint', () => {
  for (const [protocol, urls] of Object.entries(protocols)) {
    const provider = { ...legacy, protocol, ...urls, stream: true }
    const html = editor(provider)
    assert.match(html, /id="provider-stream".*value="stream" selected=""/)
    assert.ok(html.includes(`value="${urls.endpoint}"`))
    assert.equal(html.includes('streamGenerateContent?alt=sse'), protocol === 'gemini')
    assert.match(renderToStaticMarkup(createElement(ProviderCard, { provider })), /流式响应（SSE）/)
  }
})

test('saving either mode sends a boolean, omits the saved key and preserves the configured endpoint', () => {
  for (const stream of [true, false]) {
    const body = providerPayload({ ...legacy, api_key: '', stream })
    assert.equal(body.stream, stream)
    assert.equal(body.endpoint, legacy.endpoint)
    assert.ok(!('api_key' in body || 'has_api_key' in body || 'id' in body))
  }
})
