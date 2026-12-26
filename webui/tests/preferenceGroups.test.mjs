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
const training = (file) => server.ssrLoadModule('/src/training/' + file)
const { evaluationCaches, groupOptions, selectCreatedRuns, canRetryRun } = await training('evaluations.ts')
const {
  emptyReview, canReview, scoreChanges, requestIdentity, reviewRequest, promptPages,
} = await training('preferences.ts')
const { default: GroupResults, DeleteGroupDialog, deleteGroup } = await training('GroupResults.tsx')
const { default: PromptReviewer, CandidateGrid, ReviewHistory } = await training('PromptReviewer.tsx')
const { default: RepairDialog, repairForm, repairFileError } = await training('RepairDialog.tsx')
const { batchRequest, activeReview, reviewState, previewTask, createTask, changeTask } = await training('reviewTasks.ts')
const { default: ReviewTaskStatus, ReviewTaskPreview } = await training('ReviewTaskStatus.tsx')
const { GenerationCard } = await training('GeneratedImagesTab.tsx')
const render = (component, props) => renderToStaticMarkup(createElement(component, props))

const run = {
  id: 'run-42', type: 'batch', group_id: 'group-2', set_name: '琴房', status: 'partial', generated: 2, total: 4,
  asset_snapshot: { id: 'asset', name: '音乐', version: 'v1' }, runtime: { images_per_prompt: 2 },
  width: 1920, height: 1088, cfg_scale: 1, inference_steps: 6, lora_weight: 0.7, val_cache_id: 'vc2_x', lora_asset_id: 'asset',
}
const prompt = {
  prompt_item_id: 'p1', index: 0, text: '蓝色吉他', label: '测试', seeds: ['9223372036854775807', '42'],
}
const progress = { prompt_item_id: 'p1', available_count: 2, distinct_count: 2, images_per_prompt: 2, score_count: 2, revision: 3 }
const group = {
  id: 'group-2', run_id: 'run-42', group_type: 'DPO', item_count: 4, annotation_count: 3, pair_count: 1,
  params: { prompts: [prompt, { ...prompt, prompt_item_id: 'p2', index: 1 }] },
  progress: [progress, { ...progress, prompt_item_id: 'p2', available_count: 0, distinct_count: 0, score_count: 0 }],
}
const items = ['c-2', 'c-1'].map((id, i) => ({
  id, prompt_item_id: 'p1', group_id: 'group-2', status: 'succeeded', file_state: 'available', seed_text: prompt.seeds[i],
}))
const annotation = {
  id: 'a-1', kind: 'pairwise', role: 'decision', rubric_version: 'v1', revision: 1,
  validate_json: { version: 1, decision: 'pair', chosen_id: 'c-1', rejected_id: 'c-2', evidence: '琴弦穿过手掌' },
  created_at: '2026-12-18T00:00:00Z', actor_ref: 'reviewer', actor_type: 'human',
}
const vote = { ...annotation, id: 'a-2', revision: 2, actor_type: 'model', role: 'vote' }
const review = { items, annotations: [annotation, vote], presentation_id: 'pres-1', revision: 2 }

const batch = {
  id: 'task/special', group_id: 'group/id', status: 'failed', template_id: 12, template_name: '画风',
  model_name: 'Provider · Vision', model_id: 21, kind: 'rewards', skip_annotated: true, concurrency: 3,
  created_at: annotation.created_at, total: 4, pending: 0, running: 0, failed: 1, unknown: 1,
  succeeded: 1, skipped: 1, skip_reasons: { human: 1 }, total_tokens: null, call_count: 2,
  items: ['failed', 'unknown', 'succeeded', 'skipped'].map((status, index) => ({
    prompt_item_id: 'p' + index, prompt_index: index, status, attempts: 1, call_ids: [42 + index],
  })),
}

test('batch requests keep selection across pages, exclude drafts and cannot expand empty selection into all', () => {
  const drafts = new Set(['p1', 'p7'])
  const choice = { model_id: 4, template_id: 2 }
  const selected = new Set(['p3', 'p7'])
  assert.deepEqual(batchRequest(choice, 3, false, selected, drafts), {
    ...choice, kind: 'rewards', concurrency: 3, skip_annotated: false,
    prompt_item_ids: ['p3', 'p7'], exclude_prompt_item_ids: ['p7'],
  })
  assert.deepEqual(batchRequest({ model_id: 4 }, 1, true, null, drafts), {
    model_id: 4, kind: 'rewards', concurrency: 1, skip_annotated: true, exclude_prompt_item_ids: ['p1', 'p7'],
  })
  for (const count of [-1, 0, 0.2, Infinity, NaN]) {
    assert.equal(batchRequest(choice, count, true, null, drafts), null)
  }
  assert.equal(batchRequest(choice, 1, true, new Set(), drafts), null)
  assert.equal(batchRequest(null, 1, true, null, drafts), null)
})

test('only a confirmed preview creates a batch and unknown retries require explicit opt-in', async (t) => {
  const body = batchRequest({ model_id: 21, template_id: 12 }, 3, true, null, new Set(['p1']))
  const preview = {
    preview_token: 'd'.repeat(64), total: 7, eligible: 2, skipped: 5, image_count: 8,
    template_name: '画风', model_name: 'Provider · Vision',
    skip_reasons: { human: 1, model: 1, draft: 1, unavailable: 1, duplicate: 1 },
  }
  const calls = []
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(options.method, 'POST')
    calls.push([path, options.body ? JSON.parse(options.body) : null])
    return { status: 200, json: async () => path.endsWith('/preview') ? preview : batch }
  })
  const result = await previewTask(batch.group_id, body)
  const html = render(ReviewTaskPreview, { body, preview: result })
  for (const text of ['Provider · Vision', '画风', '并发 3', '共 7 条，可评 2 条，跳过 5 条', '8 张候选图', '2 次请求',
    '未保存的草稿', '已人工标注', '已有完整评分', '候选图未就绪', '候选图重复', '费用', '评分自动保存']) assert.ok(html.includes(text), text)
  assert.match(render(ReviewTaskPreview, { body, preview: { ...preview, eligible: 0 } }), /disabled="">开始标注/)
  assert.match(render(ReviewTaskPreview, { body, preview: { ...preview, skip_reasons: { unknown: 2 } } }),
    /同模型与模板曾有结果未知的请求 2/)
  assert.match(render(ReviewTaskPreview, { body: { ...body, skip_annotated: false }, preview }), /结果未知[^]*可能重复计费/)
  assert.equal(calls.length, 1)
  const created = await createTask(batch.group_id, body, result)
  for (const action of ['pause', 'resume', 'cancel', 'retry']) await changeTask(created, action)
  await changeTask(created, 'retry', true)
  const base = '/api/training/preference/groups/group%2Fid/review-tasks'
  const path = base + '/task%2Fspecial'
  assert.deepEqual(calls, [
    [base + '/preview', body], [base, { ...body, preview_token: preview.preview_token }],
    [path + '/pause', null], [path + '/resume', null], [path + '/cancel', null],
    [path + '/retry', { retry_unknown: false }], [path + '/retry', { retry_unknown: true }],
  ])
})

test('batch progress keeps blind choices private and separates unknown requests from known failures', () => {
  const html = render(ReviewTaskStatus, { task: batch, drafts: new Set() })
  for (const text of ['失败 1', '结果未知 1', '重试失败项（1）', '可能重复计费', '已人工标注', '调用 #42', '用量未知',
    '#/calls/task%2Fspecial']) assert.ok(html.includes(text), text)
  assert.doesNotMatch(html, /checked=""|优选|劣选|琴弦|9223372036854775807|确认并采纳/)
  const protectedDraft = render(ReviewTaskStatus, { task: batch, drafts: new Set(['p0']) })
  assert.match(protectedDraft, /未保存的草稿/)
  assert.match(protectedDraft, /disabled=""><svg[^]*重试失败项/)
  for (const status of ['pending', 'running', 'pausing', 'paused']) {
    const task = { ...batch, status }
    assert.equal(activeReview(task), true)
    const progress = render(ReviewTaskStatus, { task, drafts: new Set() })
    assert.doesNotMatch(progress, /重试失败项/)
    if (status === 'paused') assert.match(progress, /继续[^]*停止/)
    if (status === 'running') assert.match(progress, /暂停/)
  }
  for (const status of ['succeeded', 'failed', 'cancelled']) assert.equal(activeReview({ ...batch, status }), false)
})

test('active batches block deletion and individual model calls without blocking manual decisions', () => {
  assert.equal(reviewState([], batch.id).reserved, true)
  assert.equal(reviewState([{ ...batch, status: 'succeeded' }], batch.id).reserved, false)
  assert.equal(reviewState([{ ...batch, status: 'paused' }], null).reserved, true)
  const activeGroup = { ...group, active_review_task_id: batch.id }
  const html = render(GroupResults, { run, group: activeGroup })
  assert.match(html, /批量自动标注/)
  assert.doesNotMatch(html, /新建批量标注/)
  assert.match(render(DeleteGroupDialog, { run, group: activeGroup }), /disabled=""[^>]*>确认删除/)
  assert.match(render(GroupResults, { run, group }), /新建批量标注/)
  const htmlActive = render(PromptReviewer, { review, prompt, progress, blind: false, batchActive: true })
  assert.doesNotMatch(htmlActive, /fieldset class="pref-review" disabled|模型评分|选择评审模型|确认并采纳/)
  assert.match(htmlActive, /保存评分/)
  assert.match(htmlActive, /批量评分期间可手动修改分数/)
  assert.match(htmlActive, /标注历史/)
})

test('batch mode only accepts usable v2 manifests, sets distinct random sampling and opens a single group', () => {
  const cache = { status: 'ready', model_id: 'm', val_prompt_set_id: 's', cache_type: 'val_prompt',
    backend_id: 'diffsynth_studio', prompts_snapshot: [prompt], encoder_image_digest: 'sha' }
  const manifest = { ...cache, id: 'vc2_ok' }
  const caches = [manifest, { ...cache, id: 'vc_legacy' }, { ...cache, id: 'vc2_waiting', status: 'building' }]
  const choices = evaluationCaches(caches, 'm', [{ id: 's' }], [{ status: 'active', image_digest: 'sha', backend_id: cache.backend_id }], true)
  assert.deepEqual(choices.map((c) => c.cache.id), ['vc2_ok'])
  for (const n of [1, 2, 4, 32]) assert.deepEqual(groupOptions('vc2_ok', String(n)),
    { type: 'batch', group_type: 'DPO', images_per_prompt: n, seed_mode: 'random' })
  for (const value of ['0', '-1', '', '3.5', '33', 'Infinity']) assert.equal(groupOptions('vc2_ok', value), null)
  for (const value of ['vc_old', '', 'set:s']) assert.equal(groupOptions(value, '4'), null)
  assert.deepEqual(selectCreatedRuns([run, { ...run, id: 'other' }]), ['run-42'])
  assert.deepEqual(selectCreatedRuns([{ id: 'new' }, { id: 'other' }]), ['new', 'other'])
  assert.equal(canRetryRun(run), true)
  assert.equal(canRetryRun({ ...run, generated: 4 }), false)
})

test('one-image DPO accepts exact fixed seeds and never sends a hidden seed for multiple images', () => {
  const base = { type: 'batch', group_type: 'DPO', images_per_prompt: 1 }
  for (const seed of ['0', '42', '9223372036854775807']) {
    assert.deepEqual(groupOptions('vc2_ok', '1', 'fixed', seed), { ...base, seed_mode: 'fixed', seed })
  }
  assert.equal(groupOptions('vc2_ok', '1', 'fixed', ' 00042 ').seed, '42')
  assert.equal(groupOptions('vc2_ok', '1', 'cached', '42'), null)
  assert.equal(groupOptions('vc_old', '1', 'fixed', '42'), null)
  for (const seed of ['', 'abc', '-1', '1.5', '9223372036854775808']) {
    assert.equal(groupOptions('vc2_ok', '1', 'fixed', seed), null)
  }
  for (const seed of ['42', 'bad']) {
    assert.deepEqual(groupOptions('vc2_ok', '1', 'random', seed), { ...base, seed_mode: 'random' })
    assert.deepEqual(groupOptions('vc2_ok', '2', 'fixed', seed), { ...base, images_per_prompt: 2, seed_mode: 'random' })
  }
  const runtime = { images_per_prompt: 1, seed_mode: 'fixed', seed: '9223372036854775807' }
  assert.match(render(GroupResults, { run: { ...run, runtime }, group }), /固定种子 9223372036854775807/)
  assert.match(render(GroupResults, { run, group }), /随机种子/)
})

test('DPO batches and evaluations accept 1–4096 cached prompts regardless of later set edits', () => {
  const image = { status: 'active', image_digest: 'sha', backend_id: 'diffsynth_studio' }
  const caches = [0, 1, 256, 257, 600, 4096, 4097].map(count => ({
    id: 'vc2_' + count, status: 'ready', model_id: 'm', val_prompt_set_id: 's', cache_type: 'val_prompt',
    backend_id: image.backend_id, encoder_image_digest: image.image_digest, prompts_snapshot: Array(count).fill(prompt),
  }))
  for (const batch of [true, false]) {
    const choices = evaluationCaches(caches, 'm', [{ id: 's', items: [prompt] }], [image], batch)
    assert.deepEqual(choices.map(({ cache }) => cache.prompts_snapshot.length), [1, 256, 257, 600, 4096])
  }
})

test('group counts distinguish individual scores from fully scored prompts', () => {
  const html = render(GroupResults, { run, group })
  assert.match(html, /2 条词 × 每词 2 张/)
  assert.match(html, /原图可用 2 \/ 4/)
  assert.match(html, /已评分 2 \/ 4 张/)
  assert.match(html, /完整评分 1 \/ 2 条/)
  assert.match(html, /可导出 1 对/)
  assert.doesNotMatch(html, /质量评分|最低分|最高分|quality_score/)
  assert.match(html, /#0 · 2\/2 · 已评分 2\/2 · 测试/)
  assert.match(html, /#1 · 0\/2 · 已评分 0\/2 · 测试/)
  assert.doesNotMatch(html, /提示词分页/)
  assert.doesNotMatch(html, /9223372036854775807/)
  assert.equal(canReview(items, prompt, progress), true)
  assert.equal(canReview(items.slice(1), prompt, progress), false)
  assert.equal(canReview([items[0], items[0]], prompt, progress), false)
  assert.equal(canReview([items[0], { ...items[1], file_state: 'missing' }], prompt, progress), false)
  assert.equal(canReview([items[0], { ...items[1], prompt_item_id: 'p2' }], prompt, progress), false)
  assert.equal(canReview(items, prompt, { ...progress, distinct_count: 1 }), true)
})

test('review pages keep five prompts in snapshot order and render only the current page', () => {
  const prompts = Array.from({ length: 200 }, (_, index) => ({
    ...prompt, index, prompt_item_id: 'item-' + index, text: '内容-' + index,
  }))
  const pages = promptPages(prompts)
  assert.equal(pages.length, 40)
  assert.ok(pages.every((page) => page.length === 5))
  assert.deepEqual(pages.flat(), prompts)
  const partial = prompts.slice(0, 11)
  assert.deepEqual(promptPages(partial).map((page) => page.length), [5, 5, 1])
  const batch = {
    ...group, params: { prompts: partial }, item_count: 22,
    progress: partial.map(({ prompt_item_id }) => ({ ...progress, prompt_item_id })),
  }
  const html = render(GroupResults, { run, group: batch })
  assert.deepEqual(html.match(/内容-\d+/g), ['内容-0', '内容-1', '内容-2', '内容-3', '内容-4'])
  assert.match(html, /完整评分 11 \/ 11 条/)
  assert.match(html, /第 1 \/ 3 页 · #0–#4/)
  assert.match(html, /第 3 \/ 3 页 · #10</)
  assert.equal(html.match(/aria-label="上一页" disabled/g).length, 2)
  assert.doesNotMatch(html, /aria-label="下一页" disabled/)
  const saving = render(GroupResults, { run, group: batch, savingPrompts: ['item-1'] })
  assert.equal(saving.match(/aria-label="下一页" disabled/g).length, 2)
})

const rated = [
  { ...items[0], score: 0, score_source: 'human', score_evidence: '缺少主体' },
  { ...items[1], score: 88.5, score_source: 'model', score_evidence: '和弦清晰', score_components: { 线条: 0, 光影: null } },
]

const repair = {
  ...rated[0], id: 'r-1', source_candidate_id: 'c-1', score: 94, score_source: 'human',
  score_evidence: '修复指法', seed_text: null,
}

test('one original permits scoring and preselects the repair source while an incomplete group stays blocked', () => {
  const input = { ...prompt, seeds: ['42'] }
  const step = { ...progress, images_per_prompt: 1, available_count: 1, score_count: 1, distinct_count: 1 }
  const single = { ...review, items: [rated[1]] }
  assert.equal(canReview(single.items, input, step), true)
  assert.equal(canReview([], { ...input, seeds: [] }, { ...step, available_count: 0 }), false)
  assert.equal(canReview(single.items, input, { ...step, available_count: 0 }), false)
  assert.equal(canReview(single.items, input, { ...step, images_per_prompt: 2 }), false)
  assert.equal(canReview([repair], input, step), false)
  const html = render(PromptReviewer, { prompt: input, progress: step, review: single, blind: false })
  assert.match(html, /给原图和修复图打不同的分数/)
  assert.match(html, /aria-haspopup="dialog">/)
  assert.doesNotMatch(html, /type="number"[^>]*disabled/)
  const props = { groupId: 'group-2', promptId: 'p1', review: single }
  assert.match(render(RepairDialog, props), /option value="c-1" selected=""/)
  const repaired = { ...single, items: [...single.items, repair] }
  assert.equal(canReview(repaired.items, input, step), true)
  assert.match(render(RepairDialog, { ...props, review: repaired }), /option value="c-1" selected=""/)
  assert.doesNotMatch(render(PromptReviewer, { prompt: input, progress: step, review: repaired }), /只生成 1 张时/)
  assert.doesNotMatch(render(PromptReviewer, { prompt: input, progress: step, review: single, blind: true }), /修复图/)
})

test('repairs stay in a separate editable grid with original image links, and do not change generation counts', () => {
  const original = [...rated, { ...rated[0], id: 'c-3' }, { ...rated[1], id: 'c-4' }]
  const all = [...original, repair, { ...repair, id: 'r-2', source_candidate_id: 'c-2' }]
  const step = { ...progress, images_per_prompt: 4, available_count: 4, score_count: 4, repair_count: 2 }
  const input = { ...prompt, seeds: ['1', '2', '3', '4'] }
  assert.equal(canReview(all, input, step), true)
  assert.equal(canReview(all.slice(1), input, step), false)
  const html = render(PromptReviewer, {
    prompt: input, progress: step, review: { ...review, items: all }, blind: false,
  })
  const [main, repairs] = html.split('<section class="pref-repairs">')
  assert.equal(main.match(/type="number"/g).length, 4)
  assert.equal(repairs.match(/type="number"/g).length, 2)
  assert.match(repairs, /候选 5 评分[^>]*value="94"/)
  assert.match(repairs, /修复指法.*来自候选 2.*来自候选 1/)
  assert.match(repairs, /添加修复图/)
  assert.deepEqual(scoreChanges({ scores: { 'r-1': '0' } }, all), [{ candidate_id: 'r-1', score: 0 }])
  const stats = render(GroupResults, { run, group: { ...group, item_count: 4, progress: [step] } })
  assert.match(stats, /已评分 4 \/ 4 张/)
  assert.match(stats, /修复图 2 张/)
})

test('manual scores retain the last per-candidate AI score, individual evidence and components outside blind mode', () => {
  const modelVote = (revision, score, evidence) => ({
    ...vote, revision, kind: 'rewards', validate_json: {
      decision: 'scored', judge_context: { breakdown: [
        { candidate_id: 'c-1', score: 95, evidence: '其它候选的旧依据' },
        { candidate_id: 'c-2', score, components: { 手势: 0, 轮廓: 7 }, evidence },
      ] },
    },
  })
  const annotations = [
    modelVote(3, 0, '模型指出遮挡'), modelVote(1, 8, '已过时的依据'),
    { ...modelVote(4, 69, '人工记录'), actor_type: 'human' },
    { ...vote, revision: 5, kind: 'rewards', validate_json: { decision: 'skip' } },
  ]
  const props = { items: [{ ...rated[0], score: 64 }, rated[1], repair], draft: emptyReview, editable: true, annotations }
  const visible = render(CandidateGrid, { ...props, blind: false })
  assert.match(visible, /人工评分.*缺少主体.*AI 评分 0\/100.*手势.*轮廓.*模型指出遮挡/)
  assert.doesNotMatch(visible, /其它候选的旧依据|已过时的依据|人工记录/)
  const blind = render(CandidateGrid, { ...props, blind: true })
  assert.equal(blind.match(/type="number"/g).length, 2)
  assert.doesNotMatch(blind, /修复|AI 评分|缺少主体|手势|轮廓|模型指出遮挡|r-1|来自候选/)
})

test('repair form pins the source and prompt, accepts zero, and preserves its request ID on retries', () => {
  const file = new globalThis.File(['sample'], 'repair.png', { type: 'image/png' })
  const fields = { prompt_item_id: 'p1', source_candidate_id: 'c-1', expected_revision: 0, score: 0, evidence: '  ' }
  const first = repairForm(file, fields)
  assert.equal(first.form.get('file').name, 'repair.png')
  assert.equal(first.form.get('score'), '0')
  assert.equal(first.form.get('expected_revision'), '0')
  assert.equal(first.form.get('source_candidate_id'), 'c-1')
  assert.equal(first.form.get('prompt_item_id'), 'p1')
  assert.equal(first.form.has('evidence'), false)
  assert.equal(first.form.get('request_id'), first.identity.id)
  assert.equal(repairForm(file, fields, first.identity).identity.id, first.identity.id)
  const edited = repairForm(file, { ...fields, score: 91.5, evidence: '  修复指法 ' }, first.identity)
  assert.equal(edited.form.get('evidence'), '修复指法')
  assert.equal(edited.form.get('score'), '91.5')
  assert.notEqual(edited.identity.id, first.identity.id)
  const limit = 16 * 1024 * 1024
  assert.equal(repairFileError({ type: 'image/webp', size: limit }), '')
  assert.match(repairFileError({ type: 'image/jpeg', size: limit + 1 }), /16 MiB/)
  assert.match(repairFileError({ type: 'image/png', size: 0 }), /非空/)
  assert.match(repairFileError({ type: 'image/gif', size: 30 }), /PNG/)
})

test('repair uploads require a generated source, a file and a manual score, and are blocked during model reviews', () => {
  const mixed = { ...review, items: [...items, repair] }
  const form = render(RepairDialog, { groupId: 'group-2', promptId: 'p1', review: mixed })
  assert.match(form, /来源候选图.*option value="c-2".*option value="c-1"/)
  assert.doesNotMatch(form, /option value="r-1"/)
  assert.match(form, /type="file".*image\/webp/)
  assert.match(form, /required="" type="number" min="0" max="100"/)
  assert.match(form, /disabled="">上传并保存评分/)
  const props = { review: mixed, prompt, progress, blind: false }
  assert.match(render(PromptReviewer, { ...props, batchActive: true }), /aria-haspopup="dialog"[^>]*disabled=""[^>]*>/)
  assert.match(render(PromptReviewer, { ...props, draft: emptyReview }), /请先保存或放弃当前评分修改。/)
  assert.doesNotMatch(render(PromptReviewer, { ...props, blind: true }), /添加修复图|修复指法/)
})

test('at most 32 distinct score edits can be saved in one patch including repairs', () => {
  const all = [...items, ...Array.from({ length: 31 }, (_, i) => ({ ...repair, id: 'r' + i }))]
  const props = { review: { ...review, items: all }, prompt, progress, blind: false }
  const edit = count => render(PromptReviewer, {
    ...props, draft: { scores: Object.fromEntries(all.slice(0, count).map(item => [item.id, '80'])), evidence: '' },
  })
  assert.doesNotMatch(edit(32), /每次最多保存/)
  assert.match(edit(33), /每次最多保存 32 张/)
})

test('scored candidates show values, sources, evidence and editable fields without a pairwise or adoption step', () => {
  const html = render(PromptReviewer, { prompt, progress, review: { ...review, items: rated } })
  assert.match(html, /候选 1 评分[^>]*value="0"/)
  assert.match(html, /候选 2 评分[^>]*value="88.5"/)
  for (const value of ['人工评分', '模型评分', '缺少主体', '和弦清晰', '线条', '光影', '保存评分', '标注历史']) assert.ok(html.includes(value))
  assert.doesNotMatch(html, /选择优劣|确认并采纳|优选|劣选|投票|盲评|type="radio"/)
  assert.match(html, /线条 <b>0<\/b>/)
  assert.match(html, /光影 <b>—<\/b>/)
})

test('only complete candidate sets enable editing, and all four scores render on the same grid', () => {
  const four = [1, 2, 3, 4].map((n, i) => ({ ...items[0], id: 'image-' + i, score: n, score_source: 'model' }))
  const html = render(CandidateGrid, { items: four, blind: false, editable: true, draft: emptyReview })
  assert.equal(html.match(/type="number"/g).length, 4)
  assert.equal(html.match(/class="eval-grid pref-grid"/g).length, 1)
  assert.equal(html.match(/min="0" max="100"/g).length, 4)
  const pending = render(PromptReviewer, { prompt, progress: { ...progress, available_count: 1 }, review })
  assert.equal(pending.match(/type="number"[^>]*disabled/g).length, 2)
  assert.doesNotMatch(pending, /模型评分/)
})

test('manual edits preserve untouched scores and cannot change an unknown or unavailable candidate', () => {
  const changes = (scores) => scoreChanges({ scores }, rated)
  assert.deepEqual(changes({ 'c-1': '0' }), [{ candidate_id: 'c-1', score: 0 }])
  assert.deepEqual(changes({ 'c-1': '88.5', 'c-2': '100' }), [{ candidate_id: 'c-2', score: 100 }])
  assert.deepEqual(changes({}), [])
  assert.deepEqual(scoreChanges({ scores: { 'c-2': '0', 'c-1': '' } }, items), [{ candidate_id: 'c-2', score: 0 }])
  for (const value of ['', ' ', '-0.1', '101', '1e350', 'NaN']) assert.equal(changes({ 'c-1': value }), null)
  assert.equal(changes({ other: '12' }), null)
  assert.equal(scoreChanges({ scores: { 'c-1': '0' } }, [{ ...items[1], file_state: 'missing' }]), null)
})

test('a resumed draft shows only edited scores over the visible current results', () => {
  const draft = { scores: { 'c-2': '32.5' }, evidence: '只改第一张' }
  const html = render(PromptReviewer, { review: { ...review, items: rated }, prompt, progress, draft })
  assert.match(html, /候选 1 评分[^>]*value="32.5"/)
  assert.match(html, /候选 2 评分[^>]*value="88.5"/)
  assert.match(html, /人工评分 · 原分 0/)
  assert.match(html, />只改第一张<\/textarea>/)
  assert.match(html, /放弃修改/)
  assert.doesNotMatch(html, /确认并采纳|保存裁决/)
})

test('optional blind scoring hides all machine scores, seeds, explanations and history', () => {
  const html = render(PromptReviewer, { review: { ...review, items: rated }, prompt, progress, blind: true })
  assert.match(html, /type=preference_candidate&amp;variant=thumbnail/)
  assert.match(html, /盲评 · 随机顺序/)
  assert.doesNotMatch(html, /variant=original|9223372036854775807|琴弦穿过手掌|模型评分|标注历史|和弦清晰|缺少主体|线条|88.5/)
  assert.match(render(CandidateGrid, { items, blind: false, draft: emptyReview }), /9223372036854775807/)
  assert.match(render(GenerationCard, { item: {
    id: 'gi1', origin: 'preference_candidate', sample_id: 'c-1', file_state: 'available', status: 'succeeded',
    params: { source: {}, positive_prompt: '提示词' },
  } }), /\/api\/images\/c-1\?type=preference_candidate&amp;variant=thumbnail&amp;generation_id=gi1/)
})

test('manual updates use the score endpoint, exact candidate IDs and idempotent retries', () => {
  const scores = [{ candidate_id: 'c-2', score: 0 }]
  const first = reviewRequest({ scores, evidence: '  缺少主体  ' }, 'p1', 2)
  assert.equal(first.path, '/scores')
  assert.deepEqual(first.body, {
    prompt_item_id: 'p1', expected_revision: 2, request_id: first.identity.id, scores, evidence: '缺少主体',
  })
  assert.equal(reviewRequest({ scores, evidence: '缺少主体' }, 'p1', 2, first.identity).identity.id, first.identity.id)
  const edited = reviewRequest({ scores, evidence: ' ' }, 'p1', 2, first.identity)
  assert.notEqual(edited.identity.id, first.identity.id)
  assert.ok(!('evidence' in edited.body))
})

test('model requests always score all images and never ask to select a pair', () => {
  const single = reviewRequest({ model_id: 7 }, 'p1', 2)
  assert.equal(single.path, '/model-review')
  assert.deepEqual(single.body, { prompt_item_id: 'p1', expected_revision: 2, kind: 'rewards', rubric_version: 'v1', model_id: 7 })
  const custom = reviewRequest({ model_id: 7, template_id: 12 }, 'p1', 2)
  assert.deepEqual(custom.body, { ...single.body, template_id: 12 })
  const batch = batchRequest({ model_id: 7, template_id: 12 }, 2, true, null, new Set())
  assert.deepEqual(batch, { model_id: 7, template_id: 12, kind: 'rewards', concurrency: 2, skip_annotated: true })
})

test('model history maps arbitrary score components to visible candidates by ID', () => {
  const breakdown = [
    { candidate_id: 'c-1', score: 31, components: { 人物一致性: 30, 场景: 1 }, evidence: '角色一致' },
    { candidate_id: 'c-2', score: 0, components: {}, evidence: '主体缺失' },
  ]
  const entry = { ...vote, kind: 'rewards', llm_call_id: 7910, validate_json: {
    decision: 'scored', version: 1, judge_context: { task_id: 'review-42', template_id: 3, template_name: '我的评分标准', breakdown },
  } }
  const html = render(ReviewHistory, { review: { ...review, annotations: [entry] } })
  const rows = [...html.matchAll(/<li>(.*?)<\/li>/g)].map(match => match[1])
  assert.equal(rows.length, 2)
  assert.match(rows[0], /候选 1.*总分 0\/100.*主体缺失/)
  assert.match(rows[1], /候选 2.*总分 31\/100.*人物一致性.*角色一致/)
  assert.match(html, /我的评分标准/)
  assert.match(html, /href="#\/calls\/review-42" target="_blank" rel="noopener noreferrer"/)
  assert.match(html, /查看调用 #7910 的请求明细（新标签页）/)
  assert.doesNotMatch(html, /确认并采纳|撤回|60\/40/)
})

test('legacy pair decisions and normalized scores remain visible as read-only history', () => {
  const scores = { ...vote, kind: 'rewards', validate_json: {
    decision: 'scored', scores: [{ candidate_id: 'c-1', reward: 0.29 }, { candidate_id: 'c-2', reward: 0 }],
  } }
  const html = render(ReviewHistory, { review: { ...review, annotations: [annotation, scores] } })
  assert.match(html, /优选 候选 2，劣选 候选 1/)
  assert.match(html, /总分 29\/100/)
  assert.match(html, /总分 0\/100/)
  assert.doesNotMatch(html, /确认并采纳|撤回|<button/)
})

test('human retries preserve an identical submission ID and edits or revisions get a fresh one', () => {
  const body = { prompt_item_id: 'p', expected_revision: 1, kind: 'pairwise' }
  const first = requestIdentity(body)
  assert.match(first.id, /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/)
  assert.deepEqual(requestIdentity({ ...body }, first), first)
  assert.notEqual(requestIdentity({ ...body, expected_revision: 2 }, first).id, first.id)
})

test('group deletion identifies the complete scope and uses only the dedicated group endpoint', async (t) => {
  const html = render(DeleteGroupDialog, { run, group })
  for (const text of ['group-2', 'run-42', '2 条提示词', '4 张候选图', '3 条标注记录', '无法撤销']) assert.ok(html.includes(text))
  for (const status of ['queued', 'running', 'pausing', 'paused']) {
    const props = { run: { ...run, status }, group }
    assert.match(render(GroupResults, props), /<button[^>]*disabled=""[^>]*title="请先停止任务或等待生成结束"/)
    assert.match(render(DeleteGroupDialog, props), /<button[^>]*disabled=""[^>]*>确认删除/)
  }
  const replies = [{ deleted: false }, { deleted: true }]
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(path, '/api/training/preference/groups/group%2Fid')
    assert.equal(options.method, 'DELETE')
    return { ok: true, json: async () => replies.shift() }
  })
  await assert.rejects(deleteGroup('group/id'), /删除素材组失败/)
  await deleteGroup('group/id')
})
