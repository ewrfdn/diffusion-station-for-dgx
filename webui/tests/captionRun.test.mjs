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
const { default: Tasks, CreateTask, CaptionRunDialog, captionRunOptions, captionRemarkState } = await server.ssrLoadModule('/src/Tasks.tsx')
const { default: CaptionDetails } = await server.ssrLoadModule('/src/CaptionDetails.tsx')
const { default: CaptionSourceField, archiveError } = await server.ssrLoadModule('/src/CaptionSourceField.tsx')
const { upload, ApiError } = await server.ssrLoadModule('/src/api.ts')
const { default: CaptionFiles } = await server.ssrLoadModule('/src/CaptionFiles.tsx')
const { canExportCollection } = await server.ssrLoadModule('/src/datasetSources.ts')
const { default: CollectionDialog, collectionFields } = await server.ssrLoadModule('/src/CollectionDialog.tsx')
const { CollectionTrash } = await server.ssrLoadModule('/src/CaptionCollections.tsx')
const { default: CaptionViewer, captionDraft, captionUpdate } = await server.ssrLoadModule('/src/CaptionViewer.tsx')
const { parseTags } = await server.ssrLoadModule('/src/TagInput.tsx')
const { default: DatasetExportDialog } = await server.ssrLoadModule('/src/DatasetExportDialog.tsx')

test('caption remarks require 1 to 20 Unicode characters after trimming', () => {
  assert.equal(captionRemarkState('').valid, false)
  assert.equal(captionRemarkState(' \t\u3000').valid, false)
  assert.equal(captionRemarkState('图').valid, true)
  const text = '海🌊'.repeat(10)
  assert.deepEqual(captionRemarkState(`\u3000${text} \t`), { text, length: 20, valid: true })
  assert.equal(captionRemarkState(text + '！').valid, false)
})

test('caption list shows remarks, keeps the source directory and falls back for older tasks', () => {
  const items = ['第一轮标注', null].map((remark, i) => ({
    id: String(i), input_dir: `/output/folder-${i}`, status: 'succeeded', task_type: 'image_caption',
    params: { remark, concurrency: 1 }, created_at: '2026-12-15T00:00:00Z',
  }))
  const html = renderToStaticMarkup(createElement(Tasks, {
    taskType: 'image_caption', tasks: { items, updating: new Set() },
  }))
  assert.match(html, /任务备注/)
  assert.match(html, />第一轮标注<\/strong>/)
  assert.ok(html.includes('/output/folder-0'))
  assert.match(html, />folder-1<\/strong>/)
})

const collection = {
  id: 'collection-1', name: '人物图集', description: '街拍', status: 'active', busy: false, active_total: 10, deleted_total: 2,
}
const deleted = { ...collection, id: 'collection-2', name: '已移除图集', status: 'deleted' }

const mixedTask = {
  collection_id: collection.id,
  id: 'caption-1', task_type: 'image_caption', input_dir: '/sample', status: 'running',
  params: { concurrency: 2, overwrite: false }, created_at: '2026-12-15T00:00:00Z',
  summary: {
    images_total: 10, succeeded: 5, reused: 3, failed: 1, running: 2, pending: 2,
    unmatched: 2, scan_errors: [{ image: 'unmatched.png', message: '多个匹配项' }],
  },
}

test('list and overview count reused captions once and describe them as part of success', () => {
  const list = renderToStaticMarkup(createElement(Tasks, {
    taskType: 'image_caption', tasks: { items: [mixedTask], updating: new Set() },
  }))
  const overview = renderToStaticMarkup(createElement(CaptionDetails, { task: mixedTask }))
  for (const html of [list, overview]) {
    assert.ok(html.includes('6 / 10'))
    assert.ok(html.includes('width:60%'))
    assert.match(html, /未匹配或冲突 2 张/)
    assert.ok(html.includes('#/captions/collection-1'))
    assert.doesNotMatch(html, /已跳过|跳过 3|3 跳过/)
  }
  assert.match(list, /5 成功（其中沿用 3） · 1 失败/)
  assert.match(overview, /成功 5（其中沿用 3） · 失败 1/)
  assert.match(overview, /保留已有标注/)
  assert.match(overview, /unmatched.png.*多个匹配项/)
  const previous = renderToStaticMarkup(createElement(CaptionDetails, {
    task: { ...mixedTask, summary: { images_total: 3, succeeded: 3 } },
  }))
  assert.ok(previous.includes('3 / 3'))
  assert.doesNotMatch(previous, /其中沿用/)
})

test('caption file filters expose four processing states with no separate reuse count', () => {
  const html = renderToStaticMarkup(createElement(CaptionFiles, { collection, refreshId: 0 }))
  assert.match(html, /标注字符数筛选.*按标注评分筛选.*最低分.*最高分.*清空评分筛选/)
  const options = Array.from(html.matchAll(/<option value="([^"]+)"[^>]*>([^<]+)<\/option>/g), match => match.slice(1))
  assert.deepEqual(options, [
    ['all', '全部状态'], ['succeeded', '已完成'], ['failed', '失败'],
    ['pending', '等待中'], ['running', '处理中'],
  ])
})

test('the viewer shows the score, grade and reason outside the raw attributes', () => {
  const item = {
    id: 4, rel_path: '4.jpg', path: '/sample/4.jpg', status: 'active', processing_status: 'succeeded',
    caption: '长椅', attribute: { total_score: 88, grade: 'A', reason: '构图清晰\n<保留>' },
  }
  const html = renderToStaticMarkup(createElement(CaptionViewer, {
    itemsPath: '/caption-collections/collection-1/caption-items', item, index: 0, total: 1,
  }))
  assert.match(html.split('<details>')[0], /标注评分.*88 分 · A 级.*构图清晰\n&lt;保留&gt;/)
  const edited = captionUpdate(item, { ...captionDraft(item), caption: '公园长椅' })
  assert.equal('attribute' in edited.body, false)
})

test('collection edits validate Unicode lengths and the recycle bin only offers restoration', () => {
  const name = '🌊'.repeat(80)
  assert.deepEqual(collectionFields('  ' + name, '  描述  '), { valid: true, fields: { name, description: '描述' } })
  assert.equal(collectionFields(name + '1', '').valid, false)
  assert.equal(collectionFields(' ', '描述').valid, false)
  assert.equal(collectionFields('标题', '文'.repeat(2001)).valid, false)
  const trash = renderToStaticMarkup(createElement(CollectionTrash, { items: [collection, deleted] }))
  assert.match(trash, /恢复集合 已移除图集/)
  assert.doesNotMatch(trash, /人物图集|永久删除/)
  const html = renderToStaticMarkup(createElement(CollectionDialog, { action: { type: 'delete', collection } }))
  assert.match(html, /移入回收站/)
  assert.match(html, /原图和标注都会保留/)
  assert.doesNotMatch(html, /永久删除/)
})

test('caption creation requires an active collection, preserves source choices and shares tags with extraction', () => {
  const form = taskType => renderToStaticMarkup(createElement(CreateTask, {
    taskType, tasks: { items: [] }, collections: { items: [collection, deleted] },
  }))
  const caption = form('image_caption')
  assert.match(caption, /id="caption-collection" required/)
  assert.match(caption, /人物图集/)
  assert.doesNotMatch(caption, /已移除图集|同名 JSON/)
  for (const label of ['新建集合', '任务备注', '选择任务', '选择目录', '标签']) assert.ok(caption.includes(label))
  assert.match(caption, /type="radio" name="caption-source"[^>]*checked=""[^>]*value="directory"/)
  assert.match(caption, /上传 ZIP/)
  assert.doesNotMatch(caption, /type="file"/)
  const extraction = form('video_extract')
  assert.match(extraction, /标签/)
  assert.doesNotMatch(extraction, /标注集合|上传 ZIP|caption-source/)
  assert.deepEqual(parseTags(' 雨天，街景, 雨天、 ,').tags, ['雨天', '街景'])
  assert.equal(parseTags('🌊'.repeat(80)).error, '')
  assert.ok(parseTags('🌊'.repeat(81)).error)
  assert.ok(parseTags(Array.from({ length: 101 }, (_, i) => i).join(',')).error)
})

test('archive mode validates the chosen file and hides unrelated directory choices', () => {
  const archive = { name: '图片.ZIP', size: 1024 }
  const field = props => renderToStaticMarkup(createElement(CaptionSourceField, {
    source: { path: '/previous', name: 'old-job' }, mode: 'archive', archive, busy: false, ...props,
  }))
  assert.equal(archiveError({ ...archive, size: 2 * 1024 ** 3 }), '')
  assert.match(archiveError({ ...archive, size: 2 * 1024 ** 3 + 1 }), /2 GB/)
  assert.match(archiveError({ ...archive, size: 0 }), /非空/)
  assert.match(archiveError({ ...archive, name: 'sample.zip.exe' }), /ZIP/)
  const empty = field({ archive: null })
  assert.match(empty, /type="file" accept=".zip,/)
  assert.doesNotMatch(empty, /选择目录|选择任务|previous|old-job|移除压缩包/)
  const chosen = field({ busy: true })
  assert.match(chosen, /图片.ZIP/)
  assert.match(chosen, /1.00 KB/)
  assert.match(chosen, /移除压缩包/)
  assert.match(chosen, /type="file"[^>]*disabled/)
  assert.match(field({ archive: { ...archive, size: 0 } }), /role="alert"/)
  const directory = field({ mode: 'directory' })
  assert.match(directory, /old-job/)
  assert.doesNotMatch(directory, /图片.ZIP|type="file"/)
})

test('uploaded jobs show the ZIP name and keep their extracted path in the details', () => {
  const task = { ...mixedTask, params: { ...mixedTask.params, archive_name: '风景.zip' } }
  const list = renderToStaticMarkup(createElement(Tasks, {
    taskType: 'image_caption', tasks: { items: [task], updating: new Set() },
  }))
  assert.match(list, /风景.zip/)
  const details = renderToStaticMarkup(createElement(CaptionDetails, { task }))
  assert.match(details, /来源压缩包.*风景.zip/)
  assert.match(details, /标注目录.*\/sample/)
})

test('multipart uploads report progress, support cancellation and preserve server errors', async () => {
  const original = globalThis.XMLHttpRequest
  const sent = []
  globalThis.XMLHttpRequest = class {
    upload = {}
    open(method, url) { this.method = method; this.url = url }
    send(form) { this.form = form; sent.push(this) }
    abort() { this.onabort(); this.onloadend() }
    respond(status, response) { this.status = status; this.response = response; this.onload(); this.onloadend() }
  }
  try {
    const form = new globalThis.FormData()
    const progress = []
    const start = controller => upload('/tasks/caption-archive', form, controller.signal, n => progress.push(n))
    const first = new globalThis.AbortController()
    const cancelled = start(first)
    const [xhr] = sent
    assert.deepEqual([xhr.method, xhr.url, xhr.form], ['POST', '/api/tasks/caption-archive', form])
    xhr.upload.onprogress({ lengthComputable: true, loaded: 1, total: 4 })
    first.abort()
    await assert.rejects(cancelled, { name: 'AbortError' })
    const retry = start(new globalThis.AbortController())
    sent.at(-1).upload.onload()
    sent.at(-1).respond(201, { id: 'created' })
    assert.deepEqual(progress, [25, 100])
    assert.deepEqual(await retry, { id: 'created' })
    const invalid = start(new globalThis.AbortController())
    sent.at(-1).respond(400, { detail: 'ZIP 压缩包无效或已损坏，请重新打包' })
    await assert.rejects(invalid, error => error instanceof ApiError && error.status === 400 && /已损坏/.test(error.message))
    const tooLarge = start(new globalThis.AbortController())
    sent.at(-1).respond(413, null)
    await assert.rejects(tooLarge, /上传限制/)
  } finally {
    if (original) globalThis.XMLHttpRequest = original
    else delete globalThis.XMLHttpRequest
  }
})

test('database caption edits send the original revision, allow clearing, and preserve untouched fields', () => {
  const item = {
    id: 4, collection_id: collection.id, caption: '原始标注', tags: ['建筑'], attribute: { weather: '雨天' },
    status: 'active', processing_status: 'succeeded', revision: 8, file_sha256: 'f'.repeat(64),
    path: '/sample/1.jpg', rel_path: '1.jpg', image_url: '/image/4',
  }
  const draft = captionDraft(item)
  assert.equal(captionUpdate(item, draft).changed, false)
  const clear = captionUpdate(item, { ...draft, caption: '' })
  assert.equal(clear.valid, true)
  assert.deepEqual(clear.body, { caption: '', expected_caption: '原始标注', expected_revision: 8 })
  for (const attribute of ['null', '[]', '{', 'false']) assert.equal(captionUpdate(item, { ...draft, attribute }).valid, false)
  const metadata = captionUpdate(item, { ...draft, tags: '建筑，雨天', attribute: '{"sky":"雨"}' })
  assert.deepEqual(metadata.body.tags, ['建筑', '雨天'])
  assert.deepEqual(metadata.body.attribute, { sky: '雨' })
  const viewer = renderToStaticMarkup(createElement(CaptionViewer, {
    itemsPath: '/caption-collections/collection-1/caption-items', item, index: 0, total: 1,
  }))
  for (const value of ['建筑', '雨天', '原始标注', '标注属性', item.file_sha256]) assert.ok(viewer.includes(value))
  assert.ok(viewer.includes('src="/api/images/4?type=caption&amp;variant=original"'))
  assert.doesNotMatch(viewer, /标注文件|原始 JSON|同名 JSON/)
})

test('multiple active collections export together and busy, empty or trashed collections cannot export', () => {
  const second = { ...collection, id: 'other', name: '自然图集' }
  const busy = { ...collection, id: 'running', busy: true }
  assert.equal(canExportCollection(collection), true)
  for (const item of [deleted, busy, { ...collection, active_total: 0 }]) assert.equal(canExportCollection(item), false)
  const html = renderToStaticMarkup(createElement(DatasetExportDialog, {
    collections: [collection, second, deleted, busy], initialCollectionIds: [collection.id, second.id],
  }))
  for (const value of ['人物图集', '自然图集', '已选 2 个集合', '合并打包']) assert.ok(html.includes(value))
  assert.match(html, /value="合并标注_2个集合"/)
  const single = renderToStaticMarkup(createElement(DatasetExportDialog, {
    collections: [collection, second], initialCollectionIds: [second.id],
  }))
  assert.match(single, /value="自然图集_dataset"/)
  assert.doesNotMatch(html, /已移除图集|图片目录|标注任务|同名 JSON/)
})

test('an unavailable export source requires explicit reselection before preview or packing', () => {
  const html = renderToStaticMarkup(createElement(DatasetExportDialog, {
    collections: [collection, deleted], initialCollectionIds: [collection.id, deleted.id],
  }))
  assert.match(html, /移除不可用集合并重选/)
  assert.doesNotMatch(html, /合并标注_2个集合/)
  assert.match(html, /已选 1 个集合/)
  assert.match(html, /type="button" disabled="" title="预览后锁定样本清单"/)
  assert.match(html, /type="submit" disabled=""/)
})

function render(action, { busy = false, status = 'failed', concurrency = 4, overwrite = true } = {}) {
  const task = { task_type: 'image_caption', status, input_dir: 'sample',
    params: { concurrency, overwrite, model_id: 8, template_id: 2, snapshot: { template_name: '人物描述' } } }
  return renderToStaticMarkup(createElement(CaptionRunDialog, { task, action, busy }))
}

test('each relabel dialog starts with preservation, independent of the previous overwrite flag', () => {
  for (const overwrite of [true, false]) {
    const html = render('relabel', { overwrite, status: 'succeeded' })
    assert.match(html, /type="checkbox"/)
    assert.match(html, /覆盖已有标注/)
    assert.match(html, /仅处理标注缺失或为空白/)
    assert.match(html, /保留已有标注和手动编辑/)
    assert.match(html, /标注模型.*正在读取模型/)
    assert.match(html, /提示词模板.*沿用任务快照 · 人物描述/)
    assert.match(html, /class="button primary" type="submit" disabled="">确认重新标注/)
    assert.doesNotMatch(html, /checked|danger-button|新结果会覆盖/)
  }
})

test('all caption runs select a model and only relabel can replace the prompt snapshot or set overwrite', () => {
  for (const overwrite of [true, false]) {
    const base = { concurrency: 5, model_id: 8, overwrite }
    assert.deepEqual(captionRunOptions('relabel', 5, 8, overwrite), base)
    assert.deepEqual(captionRunOptions('relabel', 5, 8, overwrite, 2), { ...base, template_id: 2 })
    for (const action of ['resume', 'retry']) {
      assert.deepEqual(captionRunOptions(action, 5, 8, overwrite, 2), { concurrency: 5, model_id: 8 })
      const html = render(action, { overwrite })
      assert.match(html, /标注模型/)
      assert.doesNotMatch(html, /覆盖已有标注|danger-button|relabel-template/)
    }
  }
})

test('relabel respects task state, busy state and concurrency validation', () => {
  for (const props of [{ status: 'running' }, { busy: true }]) {
    const html = render('relabel', props)
    assert.match(html, /type="checkbox"[^>]*disabled/)
    assert.match(html, /type="submit"[^>]*disabled/)
  }
  assert.match(render('relabel', { concurrency: 0 }), /type="submit"[^>]*disabled/)
})
