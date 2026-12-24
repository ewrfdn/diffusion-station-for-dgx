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
  currentDecision, emptyReview, canReview, confirmVote, buildValidation, requestIdentity, reviewRequest, promptPages,
} = await training('preferences.ts')
const { default: GroupResults, DeleteGroupDialog, deleteGroup } = await training('GroupResults.tsx')
const { default: PromptReviewer, CandidateGrid, ReviewHistory } = await training('PromptReviewer.tsx')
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
const progress = { prompt_item_id: 'p1', available_count: 2, distinct_count: 2, annotated: true, revision: 3 }
const group = {
  id: 'group-2', run_id: 'run-42', group_type: 'DPO', item_count: 4, annotation_count: 3,
  params: { prompts: [prompt, { ...prompt, prompt_item_id: 'p2', index: 1 }] },
  progress: [progress, { ...progress, prompt_item_id: 'p2', available_count: 0, distinct_count: 0, annotated: false }],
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
  model_name: 'Provider · Vision', model_id: 21, kind: 'pairwise', skip_annotated: true, concurrency: 3,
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
  assert.deepEqual(batchRequest(choice, 'rewards', 3, false, selected, drafts), {
    ...choice, kind: 'rewards', concurrency: 3, skip_annotated: false,
    prompt_item_ids: ['p3', 'p7'], exclude_prompt_item_ids: ['p7'],
  })
  assert.deepEqual(batchRequest({ model_id: 4 }, 'pairwise', 1, true, null, drafts), {
    model_id: 4, kind: 'pairwise', concurrency: 1, skip_annotated: true, exclude_prompt_item_ids: ['p1', 'p7'],
  })
  for (const count of [-1, 0, 0.2, Infinity, NaN]) {
    assert.equal(batchRequest(choice, 'pairwise', count, true, null, drafts), null)
  }
  assert.equal(batchRequest(choice, 'pairwise', 1, true, new Set(), drafts), null)
  assert.equal(batchRequest(null, 'pairwise', 1, true, null, drafts), null)
})

test('only a confirmed preview creates a batch and unknown retries require explicit opt-in', async (t) => {
  const body = batchRequest({ model_id: 21, template_id: 12 }, 'pairwise', 3, true, null, new Set(['p1']))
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
    '未保存的草稿', '已人工标注', '同模型与模板已评', '候选图未就绪', '候选图重复', '费用', '须人工采纳']) assert.ok(html.includes(text), text)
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
  const props = { review, prompt, progress, kind: 'pairwise', batchActive: true }
  const blind = render(PromptReviewer, { ...props, history: false })
  assert.doesNotMatch(blind, /fieldset class="pref-review" disabled/)
  assert.match(blind, /保存裁决/)
  assert.doesNotMatch(blind, /琴弦|模型建议|确认并采纳/)
  const history = render(PromptReviewer, { ...props, history: true })
  assert.match(history, /批量任务结束后可再次请求单条模型建议/)
  assert.match(history, /确认并采纳/)
  assert.doesNotMatch(history, /请求模型建议|选择评审模型/)
})

test('batch mode only accepts usable v2 manifests, sets distinct random sampling and opens a single group', () => {
  const cache = { status: 'ready', model_id: 'm', val_prompt_set_id: 's', cache_type: 'val_prompt',
    backend_id: 'diffsynth_studio', prompts_snapshot: [prompt], encoder_image_digest: 'sha' }
  const manifest = { ...cache, id: 'vc2_ok' }
  const caches = [manifest, { ...cache, id: 'vc_legacy' }, { ...cache, id: 'vc2_waiting', status: 'building' }]
  const choices = evaluationCaches(caches, 'm', [{ id: 's' }], [{ status: 'active', image_digest: 'sha', backend_id: cache.backend_id }], true)
  assert.deepEqual(choices.map((c) => c.cache.id), ['vc2_ok'])
  for (const n of [2, 4, 32]) assert.deepEqual(groupOptions('vc2_ok', String(n)),
    { type: 'batch', group_type: 'DPO', images_per_prompt: n, seed_mode: 'random' })
  for (const value of ['1', '', '3.5', '33', 'Infinity']) assert.equal(groupOptions('vc2_ok', value), null)
  for (const value of ['vc_old', '', 'set:s']) assert.equal(groupOptions(value, '4'), null)
  assert.deepEqual(selectCreatedRuns([run, { ...run, id: 'other' }]), ['run-42'])
  assert.deepEqual(selectCreatedRuns([{ id: 'new' }, { id: 'other' }]), ['new', 'other'])
  assert.equal(canRetryRun(run), true)
  assert.equal(canRetryRun({ ...run, generated: 4 }), false)
})

test('DPO batches accept 1–256 prompts from the cached snapshot regardless of later set edits', () => {
  const image = { status: 'active', image_digest: 'sha', backend_id: 'diffsynth_studio' }
  const caches = [0, 1, 200, 256, 257].map(count => ({
    id: 'vc2_' + count, status: 'ready', model_id: 'm', val_prompt_set_id: 's', cache_type: 'val_prompt',
    backend_id: image.backend_id, encoder_image_digest: image.image_digest, prompts_snapshot: Array(count).fill(prompt),
  }))
  const choices = evaluationCaches(caches, 'm', [{ id: 's', items: [prompt] }], [image], true)
  assert.deepEqual(choices.map(({ cache }) => cache.prompts_snapshot.length), [1, 200, 256])
})

test('group counts use prompt item identities, distinct originals and decisions independently', () => {
  const html = render(GroupResults, { run, group })
  assert.match(html, /2 条词 × 每词 2 张/)
  assert.match(html, /原图可用 2 \/ 4/)
  assert.match(html, /偏好裁决 1 \/ 2 条/)
  assert.match(html, /评分裁决 0 \/ 2 条/)
  assert.doesNotMatch(html, /质量评分|最低分|最高分|quality_score/)
  assert.match(html, /#0 · 2\/2 · 偏好 ✓ · 测试/)
  assert.match(html, /#1 · 0\/2 · 测试/)
  assert.doesNotMatch(html, /提示词分页/)
  assert.doesNotMatch(html, /9223372036854775807/)
  assert.equal(canReview(items, prompt, progress), true)
  assert.equal(canReview(items.slice(1), prompt, progress), false)
  assert.equal(canReview([items[0], items[0]], prompt, progress), false)
  assert.equal(canReview([items[0], { ...items[1], file_state: 'missing' }], prompt, progress), false)
  assert.equal(canReview([items[0], { ...items[1], prompt_item_id: 'p2' }], prompt, progress), false)
  assert.equal(canReview(items, prompt, { ...progress, distinct_count: 1 }), false)
  assert.equal(canReview(items, prompt, { ...progress, distinct_count: 1 }, 'rewards'), true)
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
  assert.match(html, /偏好裁决 11 \/ 11 条/)
  assert.match(html, /第 1 \/ 3 页 · #0–#4/)
  assert.match(html, /第 3 \/ 3 页 · #10</)
  assert.equal(html.match(/aria-label="上一页" disabled/g).length, 2)
  assert.doesNotMatch(html, /aria-label="下一页" disabled/)
  const saving = render(GroupResults, { run, group: batch, savingPrompts: ['item-1'] })
  assert.equal(saving.match(/aria-label="下一页" disabled/g).length, 2)
})

test('each prompt has an independent review method radio group', () => {
  const html = renderToStaticMarkup(createElement('div', {}, ...group.params.prompts.map((item) =>
    createElement(PromptReviewer, { prompt: item, progress, review, history: false, kind: 'pairwise' }))))
  const names = Array.from(html.matchAll(/<input type="radio"[^>]*name="([^"]+)"/g), (match) => match[1])
  assert.equal(names.length, 4)
  assert.equal(names[0], names[1])
  assert.equal(names[2], names[3])
  assert.notEqual(names[0], names[2])
})

test('a resumed blind draft shows its scores, reasoning and vote type in presentation order', () => {
  const draft = { ...emptyReview, role: 'vote', kind: 'rewards', evidence: '琴弦清晰', scores: { 'c-1': '0.8', 'c-2': '0' } }
  const html = render(PromptReviewer, { review, prompt, progress, history: false, kind: draft.kind, draft })
  assert.match(html, /候选 1 评分[^>]*value="0"/)
  assert.match(html, /候选 2 评分[^>]*value="0.8"/)
  assert.match(html, />琴弦清晰<\/textarea>/)
  assert.match(html, />提交投票<\/button>/)
  assert.doesNotMatch(html, /候选 1 优选|保存裁决|琴弦穿过手掌/)
})

test('blind review never renders seeds, previous opinions or scoring actions, even if response contains them', () => {
  const html = render(PromptReviewer, { review, prompt, progress, history: false, kind: 'pairwise' })
  assert.match(html, /type=preference_candidate&amp;variant=thumbnail/)
  assert.doesNotMatch(html, /variant=original|9223372036854775807|琴弦穿过手掌|模型建议|请求模型|撤回/)
  assert.match(html, /候选 1 优选/)
  assert.match(html, /候选 2 劣选/)
  const visible = render(CandidateGrid, { items, history: true, draft: emptyReview })
  assert.match(visible, /9223372036854775807/)
  assert.doesNotMatch(visible, /候选 1 优选/)
  assert.match(render(GenerationCard, { item: {
    id: 'gi1', origin: 'preference_candidate', sample_id: 'c-1', file_state: 'available', status: 'succeeded',
    params: { source: {}, positive_prompt: '提示词' },
  } }), /\/api\/images\/c-1\?type=preference_candidate&amp;variant=thumbnail&amp;generation_id=gi1/)
})

test('pairwise submissions use candidate IDs and presentation order, and abstentions discard stale IDs', () => {
  const draft = { ...emptyReview, chosen: 'c-1', rejected: 'c-2', evidence: ' 弦 ' }
  assert.deepEqual(buildValidation(draft, review), {
    version: 1, decision: 'pair', chosen_id: 'c-1', rejected_id: 'c-2', evidence: '弦',
    presentation_id: 'pres-1', display_order: ['c-2', 'c-1'],
  })
  for (const rejected of ['c-1', '', 'foreign']) assert.equal(buildValidation({ ...draft, rejected }, review), null)
  for (const decision of ['tie', 'skip', 'unsure', 'both_bad']) {
    const v = buildValidation({ ...draft, decision }, review)
    assert.equal(v.decision, decision)
    assert.ok(!('chosen_id' in v) && !('rejected_id' in v))
  }
})

test('rewards require one finite score per candidate and preserve zero', () => {
  const scores = { 'c-1': '0', 'c-2': '0.8' }
  const draft = { ...emptyReview, kind: 'rewards', scores }
  assert.deepEqual(buildValidation(draft, review).scores, [
    { candidate_id: 'c-2', reward: 0.8 }, { candidate_id: 'c-1', reward: 0 },
  ])
  for (const value of [undefined, '', '  ', '1e350', 'NaN']) {
    assert.equal(buildValidation({ ...draft, scores: { ...scores, 'c-2': value } }, review), null)
  }
})

test('a vote cannot overrule a decision and withdrawing the latest decision does not revive older ones', () => {
  const scores = { ...annotation, kind: 'rewards', revision: 3, id: 'a-3' }
  const entries = [vote, scores, annotation]
  assert.equal(currentDecision(entries, 'pairwise').id, annotation.id)
  assert.equal(currentDecision(entries, 'rewards').id, scores.id)
  assert.deepEqual(confirmVote(vote).based_on_ids, ['a-2'])
  const history = (annotations) => render(ReviewHistory, { kind: 'pairwise', ready: true, review: { ...review, annotations } })
  const html = history(entries)
  assert.match(html, /优选 候选 2，劣选 候选 1/)
  assert.match(html, /当前生效/)
  assert.match(html, /撤回/)
  assert.match(html, /确认并采纳/)
  const withdrawn = { ...annotation, revision: 4, id: 'a-4', validate_json: { decision: 'withdrawn', version: 1 } }
  entries.splice(1, 0, withdrawn)
  assert.equal(currentDecision(entries, 'pairwise'), undefined)
  assert.equal(currentDecision(entries, 'rewards').id, scores.id)
  assert.doesNotMatch(history(entries), /当前生效/)
})

test('model reviews send only the selected model, optional DPO template and scope, even after a human submission', () => {
  const previous = requestIdentity({ prompt_item_id: 'p1', expected_revision: 2 })
  for (const kind of ['pairwise', 'rewards']) {
    const result = reviewRequest({ kind, model_id: 7 }, 'p1', 2, previous)
    assert.equal(result.path, '/model-review')
    assert.deepEqual(result.body, {
      prompt_item_id: 'p1', expected_revision: 2, kind, rubric_version: 'v1', model_id: 7,
    })
    assert.equal(result.identity, undefined)
    const custom = reviewRequest({ kind, model_id: 7, template_id: 12 }, 'p1', 2, previous)
    assert.deepEqual(custom.body, { ...result.body, template_id: 12 })
    assert.equal(custom.identity, undefined)
  }
})

test('detail-first uses a saved DPO template ID and keeps its name across single, preview and batch requests', async (t) => {
  const choice = { model_id: 7, template_id: 12 }
  const requests = []
  const task = { ...batch, ...choice, template_name: '角色与道具细节' }
  const preview = { ...task, eligible: 2, image_count: 8, preview_token: 'e'.repeat(64) }
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    requests.push(JSON.parse(options.body))
    return { status: 200, json: async () => path.endsWith('/preview') ? preview : task }
  })
  for (const kind of ['pairwise', 'rewards']) {
    const single = reviewRequest({ kind, ...choice }, 'p1', 3)
    assert.deepEqual(single.body, { ...choice, prompt_item_id: 'p1', expected_revision: 3, kind, rubric_version: 'v1' })
    const body = batchRequest(choice, kind, 2, true, null, new Set())
    assert.deepEqual(body, { ...choice, kind, concurrency: 2, skip_annotated: true })
    const result = await previewTask(task.group_id, body)
    const created = await createTask(task.group_id, body, result)
    assert.deepEqual(requests.splice(0), [body, { ...body, preview_token: preview.preview_token }])
    for (const html of [render(ReviewTaskPreview, { body, preview: result }), render(ReviewTaskStatus, { task: created, drafts: new Set() })]) {
      assert.match(html, /角色与道具细节/)
      assert.doesNotMatch(html, /手部与接触/)
    }
  }
})

test('detail breakdown follows candidate IDs in the visible grid and never leaks to blind review or the adopted decision', () => {
  const breakdown = [
    { candidate_id: 'c-1', detail: 30, adherence: 0, total: 30, fatal: false, evidence: '主体与原词不符' },
    { candidate_id: 'c-2', detail: 0, adherence: null, total: 0, fatal: true, evidence: '手腕断开' },
  ]
  for (const kind of ['pairwise', 'rewards']) {
    const scored = { decision: 'scored', version: 1, scores: [{ candidate_id: 'c-1', reward: 0.3 }, { candidate_id: 'c-2', reward: 0 }] }
    const value = kind === 'pairwise' ? vote.validate_json : scored
    const entry = { ...vote, kind, validate_json: {
      ...value, judge_context: { template_version: 'detail-first-v1', template_id: 12, template_name: '角色与道具细节', breakdown },
    } }
    const ratings = { ...review, annotations: [entry] }
    const html = render(ReviewHistory, { kind, ready: true, review: ratings })
    assert.match(html, /角色与道具细节/)
    const rows = [...html.matchAll(/<li>(.*?)<\/li>/g)].map(match => match[1])
    assert.equal(rows.length, 2)
    assert.match(rows[0], /候选 1.*硬伤.*细节 0\/60.*提示词遵循度未评.*总分 0\/100.*手腕断开/)
    assert.match(rows[1], /候选 2.*细节 30\/60.*提示词遵循度 0\/40.*总分 30\/100.*主体与原词不符/)
    assert.match(html, /确认并采纳/)
    const blind = render(PromptReviewer, { review: ratings, prompt, progress, history: false, kind })
    assert.doesNotMatch(blind, /角色与道具细节|手腕断开|主体与原词不符|候选图分项评分/)
    const adopted = confirmVote(entry)
    assert.deepEqual(adopted.based_on_ids, [entry.id])
    assert.equal(adopted.judge_context, undefined)
    if (kind === 'rewards') assert.deepEqual(adopted.scores, scored.scores)
    else assert.equal(adopted.chosen_id, 'c-1')
  }
})

test('only the model history displays a linked call, and adoption remains an independent human decision', () => {
  const linked = {
    ...vote, llm_call_id: 7910,
    validate_json: { ...vote.validate_json, judge_context: {
      task_id: 'review-42', llm_call_id: 7910, template_id: 12, template_name: '画风与角色',
    } },
  }
  const history = (entry) => render(ReviewHistory, {
    kind: 'pairwise', ready: true, review: { ...review, annotations: [entry] },
  })
  assert.match(history(linked), /调用 #7910/)
  assert.match(history(linked), /画风与角色/)
  assert.match(history({ ...vote, validate_json: { ...vote.validate_json, judge_context: { template_version: 'hands-v1' } } }),
    /内置 · 手部与接触/)
  assert.match(history(linked), /href="#\/calls\/review-42" target="_blank" rel="noopener noreferrer"/)
  assert.match(history(linked), /查看调用 #7910 的请求明细（新标签页）/)
  const withoutTask = history({ ...linked, validate_json: vote.validate_json })
  assert.match(withoutTask, /调用 #7910/)
  assert.doesNotMatch(withoutTask, /#\/calls\//)
  assert.match(history(linked), /确认并采纳/)
  assert.doesNotMatch(history(vote), /调用 #/)
  assert.doesNotMatch(history({ ...vote, llm_call_id: null }), /调用 #/)
  assert.doesNotMatch(history({ ...linked, actor_type: 'human' }), /调用 #|#\/calls\//)
  const blind = render(PromptReviewer, {
    review: { ...review, annotations: [linked] }, prompt, progress, history: false, kind: 'pairwise',
  })
  assert.doesNotMatch(blind, /7910|调用 #|模型建议|画风与角色|#\/calls\//)

  const action = { kind: 'pairwise', role: 'decision', validate_json: confirmVote(linked) }
  const adoption = reviewRequest(action, 'p1', 2)
  assert.equal(adoption.path, '/annotations')
  assert.deepEqual(adoption.body.validate_json.based_on_ids, [linked.id])
  assert.ok(adoption.body.request_id)
  assert.doesNotMatch(JSON.stringify(adoption.body), /llm_call_id|template_id|画风与角色/)
  const repeated = reviewRequest(action, 'p1', 2, adoption.identity)
  assert.equal(repeated.body.request_id, adoption.body.request_id)
  const humanVote = reviewRequest({ ...action, role: 'vote', validate_json: annotation.validate_json }, 'p1', 2, adoption.identity)
  assert.ok(humanVote.body.request_id)
  assert.notEqual(humanVote.body.request_id, adoption.body.request_id)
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
