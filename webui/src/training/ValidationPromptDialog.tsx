import { useLayoutEffect, useMemo, useRef, useState, type SubmitEvent } from 'react'
import {
  ArrowDown, ArrowUp, ChevronLeft, ChevronRight, CopyPlus, List, ListChecks, Maximize2, Minimize2,
  Plus, Search, Settings2, Tag, Trash2, X, Zap,
} from 'lucide-react'
import { describeError } from '../api'
import { Dialog, Notice } from '../components'
import { t } from '../i18n'
import { promptRatios, type PromptRatio, type TrainerImage, type TrainingCache, type ValPromptSet } from './types'
import { maxValidationPrompts, promptDraft, PromptRowError, savePromptForm, type PromptDraft } from './validationManifests'
import { defaultRatio, effectiveRatio } from './generationSizes'
import { ValidationPager } from './ValidationPager'
import { TriggerCheckbox } from './ValidationTriggers'
import './validation-prompt-dialog.css'

const DEFAULT_PROMPTS: PromptDraft[] = [
  { label: '雨夜机甲少女', prompt_text: '雨夜霓虹街头，身穿深色风衣的机械少女回眸撑伞，湿润柏油路倒映彩色灯光', seed: 42, use_trigger: true },
  { label: '中世纪酒馆', prompt_text: '中世纪木质酒馆室内，戴着尖顶帽的猫耳少年正在木桌前翻阅发光古籍，壁炉暖光照亮侧脸', seed: 42, use_trigger: true },
  { label: '雪景铁道空镜', prompt_text: '冬日清晨的雪景乡间铁道空镜，白色积雪覆盖铁轨与道口栏杆，远处山峦笼罩浅蓝晨雾', seed: 42, use_trigger: true },
]

const blankPrompt: PromptDraft = { label: '', prompt_text: '', seed: 42, use_trigger: true, aspect_ratio: defaultRatio }
const pageSize = 50
type PromptRow = PromptDraft & { key: number }
type Selection = { index: number; focus?: 'list' | 'seed' | 'prompt' }

interface Props {
  set?: ValPromptSet
  caches: TrainingCache[]
  images: TrainerImage[]
  onClose: () => void
  onSaved: (message: string) => void
}

// A local key follows the draft through moves, even before the server assigns an id.
function initialRows(set?: ValPromptSet) {
  const drafts = set?.items.map(promptDraft) ?? DEFAULT_PROMPTS.map(item => ({ ...item, aspect_ratio: defaultRatio }))
  return (drafts.length ? drafts : [blankPrompt]).map((row, key) => ({ ...row, key }))
}

export default function ValidationPromptDialog({ set, caches, images, onClose, onSaved }: Props) {
  const [original] = useState(() => initialRows(set))
  const [rows, setRows] = useState(original)
  const nextKey = useRef(original.length)
  const [name, setName] = useState(set?.name ?? '')
  const [description, setDescription] = useState(set?.description ?? '')
  const [details, setDetails] = useState(!set)
  const [expanded, setExpanded] = useState(false)
  const [showList, setShowList] = useState(false)
  const [query, setQuery] = useState('')
  const [selection, setSelection] = useState<Selection>({ index: 0 })
  const { index } = selection
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [confirmClose, setConfirmClose] = useState(false)
  const nameField = useRef<HTMLInputElement>(null)
  const seedField = useRef<HTMLInputElement>(null)
  const editor = useRef<HTMLTextAreaElement>(null)
  const selected = useRef<HTMLButtonElement>(null)
  const positions = useRef(new Map<number, { start: number; end: number; top: number }>())
  const row = rows[index]

  function isEdited(item: PromptRow) {
    const old = original[item.key]
    return !old || item.label !== old.label || item.prompt_text !== old.prompt_text ||
      (item.aspect_ratio ?? 'auto') !== (old.aspect_ratio ?? 'auto') ||
      String(item.seed) !== String(old.seed) || !!item.use_trigger !== !!old.use_trigger
  }

  const dirty = name !== (set?.name ?? '') || description !== (set?.description ?? '') ||
    rows.length !== original.length || rows.some((item, i) => item.key !== i || isEdited(item))

  const matches = useMemo(() => {
    const term = query.trim().toLowerCase()
    return rows.flatMap((item, i) => !term || item.label.toLowerCase().includes(term) ||
      item.prompt_text.toLowerCase().includes(term) || String(i + 1) === term ? [i] : [])
  }, [query, rows])
  const position = matches.indexOf(index)
  const page = Math.floor(Math.max(0, position) / pageSize)
  const enabled = rows.filter(item => item.use_trigger).length
  const full = rows.length >= maxValidationPrompts
  const triggerHelp = t('生成缓存时，勾选的提示词会加上所选触发词。无触发词对照请取消勾选。')

  useLayoutEffect(() => {
    selected.current?.scrollIntoView({ block: 'nearest' })
  }, [row.key, index, query, showList])

  // Each prompt gets its own textarea to keep undo from changing a different prompt.
  function rememberPosition() {
    const field = editor.current
    if (field?.clientHeight) {
      positions.current.set(row.key, { start: field.selectionStart, end: field.selectionEnd, top: field.scrollTop })
    }
  }

  useLayoutEffect(() => {
    const field = editor.current
    const position = positions.current.get(row.key)
    if (field && position) {
      field.setSelectionRange(position.start, position.end)
      field.scrollTop = position.top
    }
  }, [row.key, showList])

  useLayoutEffect(() => {
    const { focus } = selection
    if (!focus) return
    const field = focus === 'list' ? selected : focus === 'seed' ? seedField : editor
    field.current?.focus({ preventScroll: true })
  }, [selection])

  function select(next: number, focus: Selection['focus'] = 'prompt') {
    rememberPosition()
    setSelection({ index: next, focus })
    if (focus !== 'list') setShowList(false)
  }

  function update(fields: Partial<PromptDraft>) {
    setError('')
    setRows(current => current.map((item, i) => i === index ? { ...item, ...fields } : item))
  }

  function changeOrder(items: PromptRow[], next: number) {
    setError('')
    setQuery('')
    setRows(items)
    select(next)
  }

  function add(duplicate = false) {
    const items = rows.slice()
    const at = duplicate ? index + 1 : items.length
    items.splice(at, 0, { ...(duplicate ? row : blankPrompt), id: undefined, key: nextKey.current++ })
    changeOrder(items, at)
  }

  function move(to: number) {
    const items = rows.slice()
    items.splice(index, 1)
    items.splice(to, 0, row)
    changeOrder(items, to)
  }

  function setTriggers(use_trigger: boolean) {
    setRows(current => current.map(item => ({ ...item, use_trigger })))
  }

  function close() {
    if (dirty) setConfirmClose(true)
    else onClose()
  }

  async function save(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || confirmClose) return
    if (!name.trim()) {
      setDetails(true)
      setError(t('请输入集合名称。'))
      requestAnimationFrame(() => nameField.current?.focus())
      return
    }
    setBusy(true)
    setError('')
    try {
      const message = await savePromptForm(set, { name, description, items: rows }, caches, images)
      onSaved(set ? t('集合已更新。') + message : t('已保存「{0}」，共 {1} 条用例。', name, rows.length))
    } catch (failure) {
      if (failure instanceof PromptRowError) {
        setQuery('')
        select(failure.index, rows[failure.index].prompt_text.trim() ? 'seed' : 'prompt')
        setError(failure.message)
      } else setError(describeError(failure, set ? t('更新验证词集合失败') : t('保存验证词集合失败')))
    } finally {
      setBusy(false)
    }
  }

  const expandLabel = expanded ? t('退出全屏') : t('全屏编辑')
  return <>
    <Dialog className={'prompt-set-dialog' + (expanded ? ' is-expanded' : '')} titleIcon={ListChecks}
      title={<>{set ? t('编辑验证词集合') : t('新建验证词集合')}
        {name && <span title={name}>{name}</span>}</>} busy={busy} onClose={close}
      onKeyDown={event => {
        if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
          event.preventDefault()
          if (!event.nativeEvent.isComposing) editor.current?.form?.requestSubmit()
        }
      }}
      headerActions={<div className="prompt-header-actions">
        <button type="button" className="button secondary" aria-expanded={details} aria-label={t('集合信息')}
          title={t('集合信息')} onClick={() => setDetails(!details)}>
          <Settings2 size={16} /><span>{t('集合信息')}</span>
        </button>
        <button type="button" className="icon-button" title={expandLabel} aria-label={expandLabel}
          onClick={() => setExpanded(!expanded)}>{expanded ? <Minimize2 size={17} /> : <Maximize2 size={17} />}</button>
      </div>}>
      <form className="prompt-edit-form" noValidate onSubmit={save}>
        {details && <fieldset className="prompt-details" disabled={busy}>
          <label className="field">{t('集合名称')}
            <input ref={nameField} value={name} required maxLength={120}
              onChange={event => { setName(event.target.value); setError('') }} />
          </label>
          <label className="field">{t('说明')}
            <input value={description} maxLength={500} onChange={event => setDescription(event.target.value)} />
          </label>
          {set && <p className="field-help">{t('保存时自动复用已有单条编码，缺少的提示词需手动补算。已创建的训练和评测仍使用原有快照。')}</p>}
        </fieldset>}

        <fieldset className={'prompt-workspace' + (showList ? ' show-list' : '')} disabled={busy}>
          <aside className="prompt-sidebar" aria-label={t('验证词列表')}>
            <div className="prompt-list-heading">
              <strong>{t('验证词列表')}</strong>
              <span>{query.trim() ? matches.length + ' / ' : ''}{rows.length}</span>
              <button className="button subtle" type="button" disabled={full} onClick={() => add()}>
                <Plus size={16} />{t('添加验证词')}
              </button>
              <button className="icon-button prompt-mobile" type="button" aria-label={t('返回编辑')} onClick={() => setShowList(false)}>
                <X size={18} />
              </button>
            </div>
            <div className="prompt-search">
              <Search size={15} aria-hidden="true" />
              <input aria-label={t('搜索标签或提示词')} placeholder={t('搜索标签或提示词')} value={query}
                onChange={event => setQuery(event.target.value)} onKeyDown={event => {
                  if (event.key !== 'Enter' || event.nativeEvent.isComposing) return
                  event.preventDefault()
                  if (matches.length) select(matches[0])
                }} />
              {query && <button className="icon-button" type="button" aria-label={t('清空搜索')} onClick={() => setQuery('')}>
                <X size={15} />
              </button>}
            </div>
            <div className="prompt-options">
              {matches.slice(page * pageSize, (page + 1) * pageSize).map(i => {
                const item = rows[i]
                const label = item.label.trim() || t('验证词 {0}', i + 1)
                return <button type="button" key={item.key} aria-current={index === i}
                  ref={index === i ? selected : null} className="prompt-option" onClick={() => select(i)}
                  title={label} onKeyDown={event => {
                    if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return
                    event.preventDefault()
                    const next = matches[matches.indexOf(i) + (event.key === 'ArrowUp' ? -1 : 1)]
                    if (next !== undefined) select(next, 'list')
                  }}>
                  <span className="prompt-index">{String(i + 1).padStart(2, '0')}</span>
                  <strong>{label}</strong>
                  <span className="prompt-flags">
                    {isEdited(item) && <span className="prompt-changed" title={t('有未保存的修改')} />}
                    <small>{effectiveRatio(item.aspect_ratio)}</small>
                    {item.use_trigger && <Zap size={13} aria-label={t('使用触发词')} />}
                  </span>
                  <span className="prompt-excerpt">{item.prompt_text.trim() || t('待填写')}</span>
                </button>
              })}
              {!matches.length && <p>{t('没有匹配的验证词')}</p>}
            </div>
            <ValidationPager total={matches.length} size={pageSize} page={page} busy={busy}
              changePage={next => select(matches[next * pageSize], 'list')} />
            <div className="prompt-triggers" title={triggerHelp}>
              <span><Zap size={14} />{t('触发词')} {enabled}/{rows.length}</span>
              <button type="button" className="button subtle" disabled={enabled === rows.length}
                onClick={() => setTriggers(true)}>{t('全部启用')}</button>
              <button type="button" className="button subtle" disabled={!enabled}
                onClick={() => setTriggers(false)}>{t('全部关闭')}</button>
            </div>
          </aside>

          <div className="prompt-detail">
            <div className="prompt-toolbar">
              <button className="icon-button prompt-mobile" type="button" aria-label={t('验证词列表')} onClick={() => { rememberPosition(); setShowList(true) }}>
                <List size={19} />
              </button>
              <label className="prompt-label">
                <Tag size={16} />
                <input value={row.label} placeholder={t('标签（可选）')} aria-label={t('验证词标签')}
                  maxLength={120} onChange={event => update({ label: event.target.value })} />
              </label>
              <button className="icon-button" type="button" title={t('上移验证词 {0}', index + 1)}
                disabled={!index} onClick={() => move(index - 1)}><ArrowUp size={17} /></button>
              <button className="icon-button" type="button" title={t('下移验证词 {0}', index + 1)}
                disabled={index === rows.length - 1} onClick={() => move(index + 1)}><ArrowDown size={17} /></button>
              <button className="icon-button" type="button" title={t('复制用例')} disabled={full}
                onClick={() => add(true)}><CopyPlus size={17} /></button>
              <button className="icon-button danger-icon" type="button" title={t('移除该条提示词')} disabled={rows.length === 1}
                onClick={() => changeOrder(rows.filter(item => item !== row), Math.min(index, rows.length - 2))}>
                <Trash2 size={17} />
              </button>
            </div>
            <div className="prompt-writing">
              <div className="prompt-writing-header">
                <label htmlFor="validation-prompt-text">{t('验证提示词')}</label>
                <span>{row.prompt_text.length} / 4000</span>
              </div>
              <textarea id="validation-prompt-text" key={row.key} ref={editor} value={row.prompt_text}
                aria-label={t('验证词 {0}', index + 1)} placeholder={t('输入验证词')} maxLength={4000} required
                onChange={event => update({ prompt_text: event.target.value })} />
            </div>
            <div className="prompt-settings">
              <label className="prompt-ratio">{t('画面比例')}
                <select value={effectiveRatio(row.aspect_ratio)} onChange={event => {
                  const ratio = event.target.value as PromptRatio
                  const prior = original[row.key]?.aspect_ratio
                  update({ aspect_ratio: ratio === effectiveRatio(prior) && original[row.key] ? prior : ratio })
                }}>
                  {promptRatios.map(ratio => <option key={ratio} value={ratio}>
                    {ratio === defaultRatio ? t('4:3（默认）') : ratio}
                  </option>)}
                </select>
              </label>
              <label className="prompt-seed">{t('随机种子')}
                <input ref={seedField} value={row.seed} inputMode="numeric" maxLength={19} placeholder="42"
                  aria-label={t('随机种子 {0}', index + 1)} onChange={event => update({ seed: event.target.value })} />
              </label>
              <div title={triggerHelp}>
                <TriggerCheckbox index={index} checked={!!row.use_trigger} onChange={use_trigger => update({ use_trigger })} />
              </div>
              <div className="prompt-navigation">
                <button type="button" className="icon-button" aria-label={t('上一条验证词')} disabled={position <= 0}
                  onClick={() => select(matches[position - 1])}><ChevronLeft size={18} /></button>
                <span>{position < 0 ? '–' : position + 1} / {matches.length}</span>
                <button type="button" className="icon-button" aria-label={t('下一条验证词')} disabled={position >= matches.length - 1}
                  onClick={() => select(matches[position + 1])}><ChevronRight size={18} /></button>
              </div>
            </div>
          </div>
        </fieldset>
        <div className="dialog-actions">
          {error && <Notice>{error}</Notice>}
          <span className="prompt-status">{dirty ? t('有未保存的修改') : t('{0} 条用例', rows.length)}</span>
          <button className="button secondary" type="button" disabled={busy} onClick={close}>{t('取消')}</button>
          <button className="button primary" type="submit" disabled={busy} aria-keyshortcuts="Control+s Meta+s">
            {busy ? t('保存中…') : set ? t('保存修改') : t('保存集合')}
            <kbd aria-hidden="true">Ctrl + S</kbd>
          </button>
        </div>
      </form>
    </Dialog>
    {confirmClose && <Dialog title={t('放弃对验证词集合的修改？')} onClose={() => setConfirmClose(false)}>
      <div className="dialog-actions">
        <button type="button" className="button secondary" onClick={() => setConfirmClose(false)}>{t('继续编辑')}</button>
        <button type="button" className="button danger-button" onClick={onClose}>{t('放弃修改')}</button>
      </div>
    </Dialog>}
  </>
}
