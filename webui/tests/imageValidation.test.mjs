import assert from 'node:assert/strict'
import { File } from 'node:buffer'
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
const load = name => server.ssrLoadModule(`/src/training/${name}`)
const { draftRows, imageForm, moved, newRow } = await load('validationImages.ts')
const { triggerCopyItems, triggerCopyRequest } = await load('triggerCopies.ts')
const { isCurrentManifest, maxValidationPrompts, promptDraft, savePromptForm } = await load('validationManifests.ts')
const { matchingValidationCaches, defaultValidationCache, validationForm, trainingJobRequest } = await load('jobs.ts')
const { default: SampleMatrix } = await load('SampleMatrix.tsx')
const { evaluationCaches } = await load('evaluations.ts')
const { default: ImageDialog } = await load('ImageValidationDialog.tsx')
const { default: PromptDialog } = await load('ValidationPromptDialog.tsx')
const { default: ImportDialog } = await load('ImportValidationDialog.tsx')
const { default: RemoveTriggerDialog } = await load('RemoveTriggerDialog.tsx')
const { ValidationInputs } = await load('ValidationInputs.tsx')
const refs = ['a', 'b'].map((key, position) => ({
  file_sha256: key.repeat(64), image_id: position + 1, original_name: `${key}.png`, position,
}))
const seed = '9223372036854775807'
const set = {
  id: 'group', kind: 'image', name: '双图', description: '', revision: 'a'.repeat(64),
  items: [{ id: 'one', label: '参考', mode: 'reference', prompt_text: '图1', seed: Number(seed), seed_text: seed, images: refs }],
}
const snapshot = {
  label: '参考', mode: 'reference', text: '图1', seed: Number(seed), seed_text: seed, image_sha256s: refs.map(r => r.file_sha256),
}
const cache = {
  id: 'vc2_a', val_prompt_set_id: set.id, status: 'ready', cache_type: 'val_prompt',
  model_id: 'm', backend_id: 'diffsynth_studio', encoder_image_digest: 'sha', text_encoder_precision: 'bf16',
  prompts_snapshot: [snapshot], image_conditioning: { version: 1, width: 512, height: 512, negative_prompt: null },
}

test('editing preserves ordered IDs and large seeds, and posts reused uploads only once', () => {
  const [row] = draftRows(set)
  assert.equal(row.seed, seed)
  const file = new File(['test bytes'], 'c.png')
  const added = { file, name: file.name }
  const edit = { ...newRow(), inputs: [added], prompt_text: '颜色' }
  const items = [{ ...row, inputs: [...moved(row.inputs, 1, 0), added] }, edit]
  const body = imageForm(set.name, '', items, set.revision)
  assert.equal(body.getAll('files').length, 1)
  const data = JSON.parse(body.get('data'))
  assert.deepEqual(data.items[0].images, [{ image_id: 2 }, { image_id: 1 }, { upload: 0 }])
  assert.equal(data.items[0].seed, seed)
  assert.equal(data.items[0].use_trigger, false)
  assert.equal(data.items[1].use_trigger, true)
  assert.deepEqual(data.items[1].images, [{ upload: 0 }])
  assert.equal(data.revision, set.revision)
  assert.throws(() => imageForm('a', '', [{ ...row, mode: 'edit' }]))
  assert.throws(() => imageForm('a', '', [{ ...row, seed: '9223372036854775808' }]))
  assert.throws(() => imageForm('a', '', [newRow()]))
})

test('large T2I and image sets save all 4096 rows in order and reject overflow or invalid off-page rows', async t => {
  assert.equal(maxValidationPrompts, 4096)
  const calls = []
  t.mock.method(globalThis, 'fetch', async (_path, options) => {
    calls.push(JSON.parse(options.body))
    return { ok: true, json: async () => ({}) }
  })
  const large = { ...set, items: Array.from({ length: 4096 }, (_, i) => ({
    ...set.items[0], id: 'row-' + i, prompt_text: '词' + i,
  })) }
  const form = { ...large, items: large.items.map(promptDraft) }
  await savePromptForm(undefined, form, [])
  assert.equal(calls[0].items.length, 4096)
  assert.equal(calls[0].items.at(-1).prompt_text, '词4095')
  form.items[4095].prompt_text = '末条'
  await savePromptForm(large, form, [])
  assert.deepEqual(calls[1].items, [{ id: 'row-4095', prompt_text: '末条' }])
  form.items[599].prompt_text = ' '
  await assert.rejects(savePromptForm(large, form, []), { index: 599 })
  form.items.push(form.items[0])
  await assert.rejects(savePromptForm(large, form, []), /4096/)
  assert.equal(calls.length, 2)

  const rows = draftRows(large)
  const data = JSON.parse(imageForm('test', '', rows).get('data'))
  assert.equal(data.items.length, 4096)
  assert.equal(data.items[4095].id, 'row-4095')
  assert.throws(() => imageForm('test', '', [...rows, rows[0]]), /4096/)
  rows[599].inputs = []
  assert.throws(() => imageForm('test', '', rows), { index: 599 })

  const html = renderToStaticMarkup(createElement(ImageDialog, { set: large }))
  assert.match(html, /#4091–#4096/)
  assert.match(html, /<button[^>]+disabled="">(?:(?!<\/button>).)*添加用例<\/button>/)
  assert.equal((html.match(/class="validation-case"/g) ?? []).length, 10)
  assert.doesNotMatch(html, /row-4095/)
})

test('the text editor mounts one multiline draft, pages only its sidebar and keeps the 64-bit seed', () => {
  const textSet = {
    ...set, kind: 'text', name: '街景',
    items: Array.from({ length: maxValidationPrompts }, (_, i) => ({
      id: 'p-' + i, label: '场景 ' + (i + 1), prompt_text: '段落一\n段落二 ' + (i + 1),
      seed: Number(seed), seed_text: seed, use_trigger: true,
    })),
  }
  const html = renderToStaticMarkup(createElement(PromptDialog, { set: textSet }))
  assert.match(html, /编辑验证词集合.*街景/)
  assert.match(html, /aria-expanded="false" aria-label="集合信息"/)
  assert.match(html, /全屏编辑/)
  assert.match(html, /搜索标签或提示词/)
  assert.equal((html.match(/class="prompt-option"/g) ?? []).length, 50)
  assert.equal((html.match(/aria-current="true"/g) ?? []).length, 1)
  assert.match(html, /#4051–#4096/)
  assert.doesNotMatch(html, /场景 51/)
  assert.equal((html.match(/<textarea/g) ?? []).length, 1)
  assert.match(html, /<textarea[^>]*maxLength="4000"[^>]*>段落一\n段落二 1<\/textarea>/i)
  assert.match(html, new RegExp('value="' + seed + '"'))
  assert.match(html, /<button[^>]+disabled="">(?:(?!<\/button>).)*添加验证词<\/button>/)
  assert.match(html, /第 1 条使用触发词/)
})

test('editing only the ratio updates the manifest, reuses embeddings and supports an explicit reset', async t => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    calls.push([path, JSON.parse(options.body)])
    return { ok: true, json: async () => ({ feature_cache: cache }) }
  })
  const row = { id: 'r', label: '竖版', prompt_text: '街头', seed: 42 }
  const source = { ...set, kind: 'text', items: [row] }
  const old = { ...cache, encoder_image_digest: undefined, image_conditioning: undefined, prompts_snapshot: [{ text: '街头', label: '竖版', seed: 42 }] }
  const portrait = { ...source, items: [{ ...row, aspect_ratio: '9:16' }] }
  assert.equal(isCurrentManifest(old, source), true)
  assert.equal(isCurrentManifest(old, portrait), false)
  const newer = { ...old, prompts_snapshot: [{ ...old.prompts_snapshot[0], aspect_ratio: '9:16' }] }
  assert.equal(isCurrentManifest(newer, portrait), true)
  await savePromptForm(source, portrait, [old])
  assert.deepEqual(calls[0][1].items, [{ id: 'r', aspect_ratio: '9:16' }])
  assert.equal(calls[1][1].reuse_only, true)
  assert.equal(triggerCopyItems(portrait, 'a')[0].aspect_ratio, '9:16')
  await savePromptForm(portrait, { ...source, items: [{ ...row, aspect_ratio: 'auto' }] }, [])
  assert.deepEqual(calls[2][1].items, [{ id: 'r', aspect_ratio: 'auto' }])
  const html = renderToStaticMarkup(createElement(PromptDialog, { set: portrait }))
  assert.match(html, /画面比例.*selected=""[^>]*>9:16/s)
})

test('a new text set opens its details and selects the first of the three initial prompts', () => {
  const html = renderToStaticMarkup(createElement(PromptDialog))
  assert.match(html, /新建验证词集合/)
  assert.match(html, /value="4:3" selected="">4:3（默认）/)
  assert.match(html, /aria-expanded="true" aria-label="集合信息"/)
  assert.match(html, /集合名称<input/)
  assert.equal((html.match(/class="prompt-option"/g) ?? []).length, 3)
  assert.match(html, /<textarea[^>]*>雨夜霓虹街头/)
  assert.match(html, /保存集合/)
})

test('removing old triggers only touches exact comma-delimited prefixes and never edits the source set', () => {
  const original = ['  z.*a ，  图一，z.*a，图二', 'z.*a,图三', 'z.*abc，保留', '场景，z.*a，保留', 'zXXXa，保留']
  const textSet = {
    ...set, kind: 'text', items: original.map((prompt_text, i) => ({
      id: String(i), label: String(i), prompt_text, seed: Number(seed), seed_text: seed, use_trigger: i === 4,
    })),
  }
  const rows = triggerCopyItems(textSet, ' z.*a， ')
  assert.deepEqual(rows.map(row => row.prompt_text), ['图一，z.*a，图二', '图三', ...original.slice(2)])
  assert.deepEqual(rows.map(row => row.use_trigger), [true, true, false, false, true])
  assert.deepEqual(textSet.items.map(row => row.prompt_text), original)
  assert.deepEqual(triggerCopyItems(textSet, '').map(row => row.prompt_text), original)
  const { path, body } = triggerCopyRequest(textSet, '  新集合 ', rows)
  assert.equal(path, '/training/val-prompt-sets')
  assert.equal(body.name, '新集合')
  assert.deepEqual(body.items[0], { label: '0', seed, prompt_text: '图一，z.*a，图二', use_trigger: true })
})

test('an image set copy keeps the original image order, owner revision and seed without uploading files or reusing row IDs', () => {
  const source = { ...set, items: [{ ...set.items[0], prompt_text: '旧词，图1' }] }
  const { path, body } = triggerCopyRequest(source, '新集合', triggerCopyItems(source, '旧词'))
  assert.equal(path, '/training/val-prompt-sets/image')
  assert.deepEqual(body.getAll('files'), [])
  assert.deepEqual(JSON.parse(body.get('data')), {
    name: '新集合', description: '', source_set_id: set.id, source_revision: set.revision,
    items: [{ label: '参考', seed, prompt_text: '图1', use_trigger: true,
      mode: 'reference', images: [{ image_id: 1 }, { image_id: 2 }] }],
  })
})

test('training offers verified image caches without changing the default T2I selection', () => {
  assert.ok(isCurrentManifest(cache, set))
  assert.equal(isCurrentManifest({ ...cache, prompts_snapshot: [{ ...snapshot, mode: 'edit' }] }, set), false)
  assert.equal(isCurrentManifest({ ...cache, prompts_snapshot: [{ ...snapshot, image_sha256s: [...snapshot.image_sha256s].reverse() }] }, set), false)
  assert.deepEqual(matchingValidationCaches([cache], cache), [])
  const t2i = { ...cache, id: 'vc2_b', prompts_snapshot: [], image_conditioning: null }
  const caches = matchingValidationCaches([cache, t2i, { ...cache, encoder_image_digest: 'other' },
    { ...cache, image_conditioning: null }, { ...cache, prompts_snapshot: [{ ...snapshot, mode: 'edit' }] }], cache, 'sha')
  assert.deepEqual(caches, [cache, t2i])
  assert.equal(defaultValidationCache(caches, new Set([cache.id])), t2i)
  assert.equal(defaultValidationCache([cache], new Set([cache.id])), undefined)
  assert.equal(evaluationCaches([cache], 'm', [set], []).length, 1)
  assert.equal(evaluationCaches([{ ...cache, image_conditioning: null }], 'm', [set], []).length, 0)
})

test('training applies dimensions and guided negatives from the cache and previews the original input order', () => {
  const form = validationForm({ training_adapter: '', val_cfg: 4, val_width: 1024, negative_prompt: 'old' }, cache)
  assert.deepEqual([form.val_width, form.val_height, form.val_cfg, form.negative_prompt], [512, 512, 1, ''])
  const guided = validationForm(form, { ...cache, image_conditioning: { ...cache.image_conditioning, negative_prompt: 'blur' } })
  const result = trainingJobRequest({ ...guided, display_name: 'sample' }, cache.id, ['spark-0'])
  assert.equal(result.validation.cfg_scale, 2)
  assert.equal(result.validation.negative_prompt, 'blur')
  assert.equal(result.validation.enabled, true)
  assert.equal('image_conditioning' in result.validation, false)
  const draft = { ...guided, eval_at_step_zero: false, parallel_generation: true, dual_node: false,
    image_cfg: '3.5', val_cfg: 1, negative_prompt: 'typed', val_width: 1024, display_name: 'test' }
  const bound = validationForm(draft, { ...cache, image_conditioning: { ...cache.image_conditioning, negative_prompt: 'blur' } })
  const single = trainingJobRequest(bound, cache.id, ['spark-0']).validation
  assert.deepEqual([single.width, single.negative_prompt, single.cfg_scale, single.parallel_generation, single.eval_at_step_zero],
    [512, 'blur', 3.5, false, false])
  assert.deepEqual([validationForm(draft).val_width, validationForm(draft).negative_prompt], [1024, 'typed'])
  const html = renderToStaticMarkup(createElement(SampleMatrix, { samples: [0, 3].map(step => ({
    id: 's' + step, step, prompt_index: 0, generated_image_id: 'gi_' + step, prompt_text: snapshot.text, ...snapshot,
  })) }))
  assert.match(html, /多图参考/)
  assert.match(html, /提示词 #1 · Step 3/)
  assert.match(html, /9223372036854775807/)
  assert.match(html, /\/api\/images\/gi_3\/inputs\/1\?type=generated/)
  assert.equal((html.match(/type=generated/g) ?? []).length, 2)
})

test('the editor and history use owner-scoped input previews and the importer takes one ZIP', () => {
  const editor = renderToStaticMarkup(createElement(ImageDialog, { set }))
  assert.match(editor, /\/api\/images\/one\/inputs\/1\?type=validation/)
  assert.match(editor, /9223372036854775807/)
  assert.match(editor, /复用集合图片/)
  assert.match(editor, /第 1 条使用触发词/)
  assert.doesNotMatch(editor, /checked=""/)
  const newEditor = renderToStaticMarkup(createElement(ImageDialog))
  assert.match(newEditor, /type="checkbox"[^>]*checked=""/)
  const copy = renderToStaticMarkup(createElement(RemoveTriggerDialog, { sets: [set], set }))
  assert.match(copy, /已匹配 0 \/ 1 条/)
  assert.match(copy, /disabled="">另存为通用集合/)
  const history = renderToStaticMarkup(createElement(ValidationInputs, {
    id: 'gi_123', mode: 'reference', digests: snapshot.image_sha256s,
  }))
  assert.match(history, /多图参考/)
  assert.match(history, /\/api\/images\/gi_123\/inputs\/1\?type=generated/)
  const importer = renderToStaticMarkup(createElement(ImportDialog, { sets: [set] }))
  assert.match(importer, /\.zip,application\/zip/)
  assert.doesNotMatch(importer, /multiple=/)
  assert.match(importer, /T2I/)
})
