import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { fileURLToPath, URL } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)), configFile: false,
  server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  optimizeDeps: { noDiscovery: true },
})
after(() => server.close())
const load = name => server.ssrLoadModule('/src/training/' + name)
const { CacheTrigger, FrozenTrigger, ValidationTrigger, triggerRequest } = await load('CacheTrigger.tsx')
const { defaultValidationCache } = await load('jobs.ts')
const { alignSamples } = await load('evaluations.ts')
const { isCurrentManifest, promptDraft, savePromptForm, refreshPromptManifests } = await load('validationManifests.ts')
const render = (view, props) => renderToStaticMarkup(createElement(view, props))

const seed = '9223372036854775807'
const row = { id: '1', prompt_text: '湖边', label: 'A', seed_text: seed, use_trigger: true }
const set = { id: 'set', name: '通用', revision: 'abc', items: [row] }
const cache = {
  cache_type: 'val_prompt', status: 'ready', id: 'vc2_a', val_prompt_set_id: set.id, trigger_word: 'ink',
  prompts_snapshot: [{ source_text: row.prompt_text, text: 'ink，湖边', label: 'A', seed_text: seed, use_trigger: true }],
}

test('auto, explicit opt-out and custom triggers are distinct, old prompts stay literal', () => {
  const data = new globalThis.FormData()
  assert.deepEqual(triggerRequest(data), {})
  data.set('trigger_word', '')
  assert.deepEqual(triggerRequest(data), { trigger_word: '' })
  data.set('trigger_word', ' ink ')
  assert.deepEqual(triggerRequest(data), { trigger_word: 'ink' })
  const auto = render(ValidationTrigger, { set, automatic: 'ink' })
  assert.match(auto, /自动获取 · 触发词「ink」/)
  assert.doesNotMatch(auto, /name="trigger_word"/)
  const legacy = render(ValidationTrigger, { set: { items: [{}] }, automatic: 'ink' })
  assert.doesNotMatch(legacy, /<select|ink/)
  assert.match(render(CacheTrigger, { set, datasets: [{ id: 'ds', display_name: '画风', trigger_word: 'oils' }] }),
    /oils · 画风/)
  assert.match(render(FrozenTrigger, { cache, expected: 'other' }), /沿用缓存原文/)
  assert.match(render(FrozenTrigger, { cache: {}, expected: 'other' }), /旧缓存/)
})

test('current manifests compare the source and opt-in flag, never the added prefix', () => {
  assert.equal(isCurrentManifest(cache, set), true)
  assert.equal(isCurrentManifest(cache, { ...set, items: [{ ...row, use_trigger: false }] }), false)
  assert.equal(isCurrentManifest(cache, { ...set, items: [{ ...row, prompt_text: '新正文' }] }), false)
  const old = { ...cache, prompts_snapshot: [{ text: '湖边', label: 'A', seed_text: seed }] }
  assert.equal(isCurrentManifest(old, { ...set, items: [{ ...row, use_trigger: false }] }), true)
  assert.equal(isCurrentManifest(old, set), false)
})

test('training matches the dataset trigger without silently choosing another variant', () => {
  const other = { ...cache, id: 'vc2_b', trigger_word: 'oils' }
  const old = { ...cache, id: 'vc2_legacy', trigger_word: null }
  const current = new Set([cache.id, other.id, old.id])
  assert.equal(defaultValidationCache([other, old, cache], current, ' ink '), cache)
  assert.equal(defaultValidationCache([other, old], current, 'ink'), undefined)
  assert.equal(defaultValidationCache([old], current, 'ink'), old)
  assert.equal(defaultValidationCache([other, cache], current, ''), undefined)
})

test('switch-only edits patch a single field and cache refresh retains each trigger', async t => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (_path, options) => {
    calls.push(JSON.parse(options.body))
    return { ok: true, json: async () => ({ feature_cache: cache }) }
  })
  const draft = promptDraft(row)
  await savePromptForm(set, { ...set, items: [{ ...draft, use_trigger: false }] }, [])
  assert.deepEqual(calls.pop(), { revision: 'abc', items: [{ id: '1', use_trigger: false }] })
  await refreshPromptManifests(set, [{ ...draft, seed: 24 }], [cache, cache, { ...cache, trigger_word: 'oils' }])
  assert.deepEqual(calls.map(c => c.trigger_word), ['ink', 'oils'])
  assert.ok(calls.every(c => c.reuse_only))
})

test('matrix matches equivalent source prompts across triggers while keeping controls and old keys distinct', () => {
  const sample = (encoding_key, comparison_key) => ({ seed_text: seed, encoding_key, comparison_key })
  const rows = alignSamples([
    { run: { id: 'a' }, samples: [sample('ink', 'same'), sample('no-trigger'), sample('legacy')] },
    { run: { id: 'b' }, samples: [sample('oils', 'same'), sample('legacy')] },
  ])
  assert.deepEqual([...rows.values()].map(r => [...r.cells.keys()]), [['a', 'b'], ['a'], ['a', 'b']])
})

test('a legacy cached prompt matches its reusable copy by exact encoding, even if the old run is first', () => {
  const old = { encoding_key: 'encoded-ink', prompt_text: 'ink，湖边', seed_text: seed }
  const copy = { ...old, source_text: '湖边', comparison_key: 'original' }
  const details = [
    { run: { id: 'legacy' }, samples: [old] },
    { run: { id: 'copy' }, samples: [copy] },
    { run: { id: 'custom' }, samples: [{ ...copy, prompt_text: 'sky，湖边', encoding_key: 'encoded-sky' }] },
  ]
  const rows = [...alignSamples(details).values()]
  assert.equal(rows.length, 1)
  assert.equal(rows[0].prompt.source_text, '湖边')
  assert.equal(rows[0].cells.size, 3)
  const ambiguous = alignSamples([...details, { run: { id: 'other' }, samples: [{ ...copy, comparison_key: 'other' }] }])
  assert.equal(ambiguous.size, 3)
})
