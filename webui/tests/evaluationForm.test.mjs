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
const { evaluationCaches, evaluationSeed } = await server.ssrLoadModule('/src/training/evaluations.ts')

test('fixed seeds keep their full precision and reject values outside the backend range', () => {
  for (const seed of ['0', '9007199254740993', '9223372036854775807']) {
    assert.deepEqual(evaluationSeed('fixed', seed), { seed_mode: 'fixed', seed })
  }
  assert.equal(evaluationSeed('fixed', ' 00042 ').seed, '42')
  for (const input of ['', '  ', 'abc', '-1', '1.5', '1e4', '1 2', '9223372036854775808', '99999999999999999999']) {
    assert.equal(evaluationSeed('fixed', input), null)
  }
})

test('cached and random seeds never send an old fixed value', () => {
  for (const mode of ['cached', 'random']) {
    assert.deepEqual(evaluationSeed(mode, '12345'), { seed_mode: mode })
    assert.deepEqual(evaluationSeed(mode, ''), { seed_mode: mode })
  }
})

const sets = [{ id: 'set-A' }, { id: 'set-B' }]
const image = { backend_id: 'diffsynth_studio', status: 'active', image_digest: 'encoder' }
const legacy = {
  id: 'vc_old', cache_type: 'val_prompt', status: 'ready', val_prompt_set_id: 'set-A',
  model_id: 'base', backend_id: image.backend_id, prompts_snapshot: [{ label: 'prompt' }],
}
const manifest = { ...legacy, id: 'vc2_new', val_prompt_set_id: 'set-B', encoder_image_digest: 'encoder' }

test('prompt cache selection preserves the correct set for each ready snapshot of the selected base model', () => {
  const choices = evaluationCaches([
    legacy, manifest, { ...legacy, status: 'building' }, { ...legacy, model_id: 'else' },
    { ...legacy, val_prompt_set_id: 'missing' }, { ...legacy, backend_id: 'else' },
    { ...legacy, cache_type: 'train_feature' }, { ...legacy, prompts_snapshot: [] },
    { ...manifest, encoder_image_digest: null }, { ...manifest, id: 'unknown' },
  ], 'base', sets, [image])
  assert.deepEqual(choices.map(({ cache, set }) => [cache.id, set.id]), [['vc_old', 'set-A'], ['vc2_new', 'set-B']])
  assert.deepEqual(evaluationCaches([legacy, manifest], undefined, sets, [image]), [])
})

test('all caches require a compatible schema, and per-prompt manifests also pin the encoder image', () => {
  const other = { ...image, image_digest: 'other' }
  const [first, second] = evaluationCaches([legacy, manifest], 'base', sets, [
    image, other, { ...image, cache_schema_version: 'v2' }, { ...image, status: 'deprecated' }, { ...image, backend_id: 'other' },
  ])
  assert.deepEqual(first.images, [image, other])
  assert.deepEqual(second.images, [image])
  assert.deepEqual(evaluationCaches([manifest], 'base', sets, [other])[0].images, [])
})
