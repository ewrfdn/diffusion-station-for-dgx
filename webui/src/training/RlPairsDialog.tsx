import { useEffect, useState, type SubmitEvent } from 'react'
import { ChevronLeft, ChevronRight, Images, LoaderCircle, Pencil, Plus, RotateCcw, Trash2, Upload } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice, StatePanel } from '../components'
import { t } from '../i18n'
import { rlRoot, type RlCollection } from './rlImports'
import { datasetLabel } from './preferenceDatasets'
import { RlImportDialog } from './RlImportDialog'
import type { ExportedDataset } from './types'
import './rl-collections.css'

export const rlPageSize = 10

export function RlTabs({ deleted, activeCount, trashCount, disabled, onChange }: {
  deleted: boolean
  activeCount: number
  trashCount: number
  disabled?: boolean
  onChange: (deleted: boolean) => void
}) {
  return <div className="rl-tabs" role="tablist" aria-label={t('显示范围')}>
    {[false, true].map(trash => {
      const Icon = trash ? Trash2 : Images
      return <button type="button" role="tab" key={String(trash)} disabled={disabled}
        aria-selected={trash === deleted} tabIndex={trash === deleted ? 0 : -1}
        onKeyDown={e => {
          if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return
          e.preventDefault()
          const next = e.key === 'Home' ? false : e.key === 'End' ? true : !trash
          onChange(next)
          e.currentTarget.parentElement?.querySelectorAll('button')[Number(next)].focus()
        }}
        onClick={() => onChange(trash)}>
        <Icon size={15} aria-hidden="true" />{trash ? t('回收站') : t('当前')}
        <span>{trash ? trashCount : activeCount}</span>
      </button>
    })}
  </div>
}

export function RlPager({ page, total, disabled, onChange }: {
  page: number; total: number; disabled?: boolean; onChange: (n: number) => void
}) {
  const pages = Math.max(1, Math.ceil(total / rlPageSize))
  return <div className="rl-pager">
    <button className="icon-button" type="button" aria-label={t('上一页')} title={t('上一页')}
      disabled={disabled || page <= 1} onClick={() => onChange(page - 1)}><ChevronLeft size={18} /></button>
    <label><input key={page} type="number" aria-label={t('选择页码')} disabled={disabled || pages <= 1}
      min={1} max={pages} defaultValue={page}
      onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur() }}
      onBlur={e => {
        const n = e.target.valueAsNumber
        if (Number.isInteger(n) && n >= 1 && n <= pages) onChange(n)
        else e.target.value = String(page)
      }} /> / {pages}</label>
    <button className="icon-button" type="button" aria-label={t('下一页')} title={t('下一页')}
      disabled={disabled || page >= pages} onClick={() => onChange(page + 1)}><ChevronRight size={18} /></button>
  </div>
}

interface Pair {
  pair_id: string
  revision?: number
  prompt: string
  width: number
  height: number
  has_mask: boolean
}
interface PairPage { items: Pair[]; total: number; collection?: RlCollection }

const pairsPath = (id: string, editable: boolean) =>
  (editable ? rlRoot : '/training/mask-dpo') + '/' + encodeURIComponent(id) + '/pairs'

function PairImages({ path, pair, swap = false }: { path: string; pair: Pair; swap?: boolean }) {
  const images = [[swap ? 'rejected' : 'chosen', t('优选图')], [swap ? 'chosen' : 'rejected', t('劣选图')],
    ['mask', t('灰度掩码')]]
  return <div className="rl-images">
    {images.map(([kind, label]) => {
      if (kind === 'mask' && !pair.has_mask) return <div className="rl-no-mask" key={kind}>{t('无掩码 · 整图训练')}</div>
      const url = '/api' + path + '/' + encodeURIComponent(pair.pair_id) + '/' + kind
      return <a key={kind} href={url} target="_blank" rel="noreferrer" title={label}>
        <img src={url + '?thumbnail=true&v=' + (pair.revision ?? 1)} alt={label} loading="lazy"
          decoding="async" width={pair.width} height={pair.height} />
        <span>{label}</span>
      </a>
    })}
  </div>
}

export function RlPairPreview({ id, pair, deleted, disabled, onEdit, onMove }: {
  id: string; pair: Pair; deleted?: boolean; disabled?: boolean
  onEdit?: () => void; onMove?: () => void
}) {
  const action = deleted ? t('恢复 {0}', pair.pair_id) : t('删除 {0}', pair.pair_id)
  const Icon = deleted ? RotateCcw : Trash2
  return <article className="rl-pair" aria-label={pair.pair_id}>
    <PairImages path={pairsPath(id, !!onMove)} pair={pair} />
    <div className="rl-pair-content">
      <div className="rl-pair-head">
        <code>{pair.pair_id}</code>
        <span>{pair.width} × {pair.height}</span>
        {onMove && <div className="rl-pair-actions">
          {!deleted && <button className="icon-button" type="button" title={t('编辑配对')}
            aria-label={t('编辑配对 · {0}', pair.pair_id)} disabled={disabled} onClick={onEdit}>
            <Pencil size={15} aria-hidden="true" /></button>}
          <button type="button" className={'button ' + (deleted ? 'subtle' : 'rl-trash')}
            title={deleted ? t('恢复') : t('移入回收站')} aria-label={action} disabled={disabled}
            onClick={e => { if (e.detail < 2) onMove() }}>
            <Icon size={15} aria-hidden="true" />{deleted ? t('恢复') : t('删除')}
          </button>
        </div>}
      </div>
      <p>{pair.prompt}</p>
    </div>
  </article>
}

function PairEditor({ path, pair, onClose, onSaved }: {
  path: string; pair?: Pair; onClose: () => void; onSaved: (result: RlCollection) => void
}) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [swap, setSwap] = useState(false)
  async function save(e: SubmitEvent<HTMLFormElement>) {
    e.preventDefault()
    if (busy) return
    const form = new FormData(e.currentTarget)
    const prompt = String(form.get('prompt')).trim()
    if (!prompt) { setError(t('请填写完整提示词，最多 64 KiB')); return }
    if (!pair && !(form.get('mask') as File).size) form.delete('mask')
    setBusy(true)
    setError('')
    try {
      const saved = pair
        ? await request<RlCollection>(path + '/' + pair.pair_id, {
          method: 'PATCH', body: { prompt, swap, revision: pair.revision },
        })
        : await request<RlCollection>(path, { method: 'POST', body: form })
      onSaved(saved)
    } catch (reason) {
      setError(describeError(reason, t('保存配对失败。')))
      setBusy(false)
    }
  }
  return <Dialog className="training-wide-dialog rl-editor" busy={busy}
    title={pair ? t('编辑配对 · {0}', pair.pair_id) : t('新增配对')} onClose={onClose}>
    <form onSubmit={save}>
      <fieldset className="dialog-body" disabled={busy}>
        {pair ? <>
          <PairImages path={path} pair={pair} swap={swap} />
          <label className="rl-swap"><input type="checkbox" checked={swap}
            onChange={e => setSwap(e.target.checked)} />{t('交换优选图和劣选图')}</label>
        </> : <>
          <div className="training-two-col">
            <label className="field">{t('优选图')}<input type="file" name="chosen" required accept=".png,.jpg,.jpeg,.webp" /></label>
            <label className="field">{t('劣选图')}<input type="file" name="rejected" required accept=".png,.jpg,.jpeg,.webp" /></label>
          </div>
          <label className="field">{t('灰度掩码（可选）')}<input type="file" name="mask" accept=".png" /></label>
          <small className="field-help">{t('优选图、劣选图尺寸须一致。掩码须为同尺寸 8 位灰度 PNG，单文件不超过 16 MiB。')}</small>
        </>}
        <label className="field">{t('完整提示词')}<textarea name="prompt" required defaultValue={pair?.prompt}
          rows={5} maxLength={65536} /></label>
        {error && <Notice>{error}</Notice>}
      </fieldset>
      <div className="dialog-actions">
        <button type="button" className="button secondary" onClick={onClose} disabled={busy}>{t('取消')}</button>
        <button type="submit" className="button primary" disabled={busy}>{t('保存')}</button>
      </div>
    </form>
  </Dialog>
}

type ViewerProps = { onClose: () => void } & (
  { dataset: ExportedDataset; collection?: never; onChanged?: never } |
  { collection: RlCollection; dataset?: never; onChanged: (collection: RlCollection) => void }
)

export function RlPairsDialog({ dataset, collection, onClose, onChanged }: ViewerProps) {
  const id = (collection ?? dataset).id
  const path = pairsPath(id, !!collection)
  const [deleted, setDeleted] = useState(false)
  const [pages, setPages] = useState([1, 1])
  const tab = Number(deleted)
  const page = pages[tab]
  const [attempt, setAttempt] = useState(0)
  const [state, setState] = useState<{ page: number; tab: number; data?: PairPage; error?: string }>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [edit, setEdit] = useState<Pair | 'new' | 'import'>()
  const view = state?.page === page && state.tab === tab ? state : undefined
  const source = view?.data?.collection ?? collection
  const activeCount = source?.pair_count ?? (dataset?.sample_count ?? 0) / 2
  const trashCount = source?.trash_count ?? 0
  const total = view?.data?.total ?? (deleted ? trashCount : activeCount)

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    const query = '?offset=' + ((page - 1) * rlPageSize) + '&limit=' + rlPageSize + (deleted ? '&deleted=true' : '')
    request<PairPage>(path + query, { signal }).then(data => {
      if (signal.aborted) return
      const last = Math.max(1, Math.ceil(data.total / rlPageSize))
      if (page > last) setPages(old => old.map((n, i) => i === tab ? last : n))
      else setState({ page, tab, data })
    }).catch(reason => {
      if (!signal.aborted) setState({ page, tab, error: describeError(reason, t('读取配对失败。')) })
    }).finally(() => { if (!signal.aborted) setBusy(false) })
    return () => controller.abort()
  }, [path, deleted, page, tab, attempt])

  function refresh(saved: RlCollection) {
    if (edit === 'new') setPages([Math.ceil(saved.pair_count / rlPageSize), 1])
    setEdit(undefined)
    onChanged?.(saved)
    setBusy(true)
    setError('')
    setAttempt(n => n + 1)
  }
  async function move(pair: Pair) {
    if (busy || !collection) return
    setBusy(true)
    setError('')
    try {
      const saved = await request<RlCollection>(path + '/' + pair.pair_id + (deleted ? '/restore' : ''),
        { method: deleted ? 'POST' : 'DELETE' })
      refresh(saved)
    } catch (reason) {
      setBusy(false)
      setError(describeError(reason, t('更新配对失败。')))
    }
  }

  return <Dialog title={collection ? t('管理配对 · {0}', collection.display_name) : t('查看配对 · {0}', datasetLabel(dataset))}
    titleIcon={Images} className="mask-pair-dialog" onClose={onClose} busy={busy}>
    <div className="rl-view-bar">
      {collection ? <RlTabs deleted={deleted} activeCount={activeCount} trashCount={trashCount}
        disabled={busy} onChange={next => { setDeleted(next); setError('') }} />
        : <strong>{t('只读快照 · {0} 对', total)}</strong>}
      {collection && !deleted && <div className="rl-view-actions">
        <button type="button" className="button secondary" disabled={busy} onClick={() => setEdit('import')}>
          <Upload size={15} />{t('追加 ZIP')}</button>
        <button type="button" className="button primary" disabled={busy} onClick={() => setEdit('new')}>
          <Plus size={16} />{t('新增配对')}</button>
      </div>}
      <div className="rl-page-tools">
        <span className="field-help">{t('每页 {0} 对', rlPageSize)}</span>
        <RlPager page={page} total={total} disabled={busy} onChange={next => {
          setPages(old => old.map((n, i) => i === tab ? next : n))
          setError('')
        }} />
      </div>
    </div>
    {(error || view?.error) && <Notice>{error || view?.error} <button className="button-reset text-link" type="button"
      onClick={() => { setError(''); setState(undefined); setAttempt(n => n + 1) }}>{t('重试')}</button></Notice>}
    <div className="rl-pair-list" key={tab + '-' + page} role={collection ? 'tabpanel' : undefined} aria-busy={busy}>
      {!view ? <div className="inline-loading" role="status"><LoaderCircle className="spin" size={18} />{t('加载中…')}</div>
        : view.data?.items.length === 0 ? <StatePanel icon={deleted ? Trash2 : Images}
          title={deleted ? t('回收站为空') : t('当前没有配对')}
          description={deleted ? t('已删除的配对会保留在这里，可随时恢复。') : t('可以新增配对、追加 ZIP，或从回收站恢复。')} />
          : view.data?.items.map(pair => <RlPairPreview key={pair.pair_id} id={id} pair={pair} deleted={deleted}
            disabled={busy} onEdit={() => setEdit(pair)} onMove={collection ? () => move(pair) : undefined} />)}
    </div>
    {edit === 'import' ? <RlImportDialog collection={collection} onClose={() => setEdit(undefined)} onSaved={refresh} />
      : edit && <PairEditor path={path} pair={edit === 'new' ? undefined : edit}
        onClose={() => setEdit(undefined)} onSaved={refresh} />}
  </Dialog>
}
