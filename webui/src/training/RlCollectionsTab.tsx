import { useEffect, useRef, useState, type SubmitEvent } from 'react'
import { ArrowRight, Download, Folders, Images, LoaderCircle, PackageCheck, Pencil, Plus, RotateCcw, Trash2, Upload } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice, StatePanel, formatDate } from '../components'
import { t } from '../i18n'
import { rlRoot, type RlCollection } from './rlImports'
import { datasetLabel, isMaskDataset, type PreferenceExport } from './preferenceDatasets'
import { RlImportDialog } from './RlImportDialog'
import { RlPairsDialog, RlPager, RlTabs, rlPageSize } from './RlPairsDialog'
import { cacheModels } from './cacheModels'
import type { LocalModel, Plugins } from './types'

type Action = { kind: 'import' | 'name'; source?: RlCollection }
  | { kind: 'pairs' | 'export'; source: RlCollection }

function CollectionForm({ source, exporting, onSaved, onExported, onClose }: {
  source?: RlCollection
  exporting: boolean
  onSaved: (source: RlCollection) => void
  onExported: (result: PreferenceExport) => void
  onClose: () => void
}) {
  const [name, setName] = useState(source?.display_name ?? '')
  const [description, setDescription] = useState(source?.description ?? '')
  const [models, setModels] = useState<LocalModel[]>()
  const [modelId, setModelId] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!exporting) return
    const controller = new AbortController()
    const { signal } = controller
    Promise.all([
      request<{ items: LocalModel[] }>('/training/models', { signal }),
      request<Plugins>('/training/plugins', { signal }),
    ]).then(([{ items }, plugins]) => {
      if (signal.aborted) return
      const compatible = cacheModels(items, plugins, true, true, !!source?.mask_count)
      setModels(compatible)
      setModelId(compatible[0]?.id ?? '')
    }).catch(reason => {
      if (!signal.aborted) setError(describeError(reason, t('读取基础模型失败。')))
    })
    return () => controller.abort()
  }, [exporting, attempt, source?.mask_count])

  async function submit(e: SubmitEvent<HTMLFormElement>) {
    e.preventDefault()
    if (busy || !name.trim()) return
    setBusy(true)
    setError('')
    try {
      if (exporting && source) {
        onExported(await request<PreferenceExport>(rlRoot + '/' + source.id + '/export', {
          method: 'POST', body: { display_name: name.trim(), model_id: modelId, revision: source.revision },
        }))
      } else {
        onSaved(await request<RlCollection>(source ? rlRoot + '/' + source.id : rlRoot, {
          method: source ? 'PATCH' : 'POST', body: { display_name: name.trim(), description },
        }))
      }
    } catch (reason) {
      setError(describeError(reason, exporting ? t('导出 RL 数据集失败。') : t('保存训练集失败。')))
      setBusy(false)
    }
  }

  const title = exporting ? t('导出训练数据集') : source ? t('编辑训练集') : t('新建训练集')
  return <Dialog title={title} titleIcon={exporting ? PackageCheck : Folders} onClose={onClose} busy={busy}>
    <form onSubmit={submit}>
      <fieldset className="dialog-body" disabled={busy}>
        {exporting && source && <div className="field">
          <strong>{source.mask_count ? 'Mask DPO' : 'Flow-DPO'} · {t('{0} 对', source.pair_count)}</strong>
          <span className="field-help">{t('{0} 对有掩码 · {1} 对无掩码', source.mask_count, source.pair_count - source.mask_count)}</span>
          <span className="field-help">{t('只导出当前配对。TAR 快照生成后，编辑原始训练集不会改变此快照或缓存。')}</span>
        </div>}
        <label className="field">{exporting ? t('数据集名称') : t('训练集名称')}
          <input required value={name} maxLength={120} onChange={e => setName(e.target.value)} />
        </label>
        {exporting ? <label className="field">{t('基础模型')}
          <select required value={modelId} disabled={!models?.length} onChange={e => setModelId(e.target.value)}>
            {!modelId && <option value="">{models || error ? t('请选择可用的基础模型') : t('加载中…')}</option>}
            {models?.map(m => <option key={m.id} value={m.id}>{m.display_name} · {m.id}</option>)}
          </select>
          {models?.length === 0 && <a className="text-link" href="#/training-models">{t('请先绑定支持偏好训练的基础模型')}</a>}
        </label> : <label className="field">{t('描述')}
          <textarea value={description} rows={3} maxLength={2000} onChange={e => setDescription(e.target.value)} />
        </label>}
        {error && <Notice>{error} {exporting && !models && <button type="button" className="button-reset text-link"
          onClick={() => { setAttempt(n => n + 1); setError('') }}>{t('重试')}</button>}</Notice>}
      </fieldset>
      <div className="dialog-actions">
        <button className="button secondary" type="button" disabled={busy} onClick={onClose}>{t('取消')}</button>
        <button className="button primary" disabled={busy || !name.trim() || (exporting && !modelId)} type="submit">
          {busy && <LoaderCircle className="spin" size={16} />}{exporting ? busy ? t('正在导出…') : t('确认导出') : t('保存')}
        </button>
      </div>
    </form>
  </Dialog>
}

export default function RlCollectionsTab({ refreshKey }: { refreshKey: number }) {
  const [items, setItems] = useState<RlCollection[]>()
  const [deleted, setDeleted] = useState(false)
  const [page, setPage] = useState(1)
  const [search, setSearch] = useState('')
  const [action, setAction] = useState<Action>()
  const [error, setError] = useState('')
  const [moving, setMoving] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [exported, setExported] = useState<PreferenceExport>()
  const pending = useRef<AbortController | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    pending.current = controller
    request<{ items: RlCollection[] }>(rlRoot, { signal }).then(data => {
      if (!signal.aborted) {
        setItems(data.items)
        setError('')
      }
    }).catch(reason => {
      if (!signal.aborted) setError(describeError(reason, t('读取 RL 训练集失败。')))
    })
    return () => controller.abort()
  }, [refreshKey, attempt])

  function changed(source: RlCollection) {
    pending.current?.abort()
    setItems(old => [source, ...(old ?? []).filter(item => item.id !== source.id)])
    setError('')
  }
  function saved(source: RlCollection) {
    changed(source)
    setSearch('')
    setPage(1)
    setDeleted(false)
    setAction(action?.source ? undefined : { kind: 'pairs', source })
  }
  function finishExport(result: PreferenceExport) {
    setAction(undefined)
    setExported(result)
    setAttempt(n => n + 1)
  }
  async function move(source: RlCollection) {
    if (moving) return
    setMoving(source.id)
    try {
      changed(await request<RlCollection>(rlRoot + '/' + source.id + (deleted ? '/restore' : ''),
        { method: deleted ? 'POST' : 'DELETE' }))
    } catch (reason) {
      setError(describeError(reason, t('更新训练集失败。')))
    } finally { setMoving('') }
  }

  const active = items?.filter(s => !s.deleted_at).length ?? 0
  const query = search.trim().toLowerCase()
  const rows = (items ?? []).filter(s => !!s.deleted_at === deleted &&
    [s.display_name, s.id, s.description].some(text => text.toLowerCase().includes(query)))
  const currentPage = Math.max(1, Math.min(page, Math.ceil(rows.length / rlPageSize)))
  const dataset = exported?.dataset
  const close = () => setAction(undefined)
  return <div className="training-stack">
    {dataset && <div className="training-info-banner" role="status">
      <span>{t('已导出「{0}」，共 {1} 对。', datasetLabel(dataset), dataset.sample_count / 2)}
        <a className="text-link" href={'#/training-data/' + (isMaskDataset(dataset) ? 'mask-dpo' : 'rl') + '/' + dataset.id}>
          {t('前往创建缓存')}<ArrowRight size={15} /></a>
      </span>
      <button type="button" className="button-reset text-link" onClick={() => setExported(undefined)}>{t('关闭')}</button>
    </div>}
    {error && <Notice>{error} <button type="button" className="text-link button-reset"
      onClick={() => setAttempt(n => n + 1)}>{t('刷新')}</button></Notice>}
    <section className="panel rl-sets">
      <div className="panel-heading">
        <RlTabs deleted={deleted} activeCount={active} trashCount={(items?.length ?? 0) - active}
          onChange={next => { setDeleted(next); setPage(1); setSearch('') }} />
        <input type="search" value={search} placeholder={t('搜索训练集')} aria-label={t('搜索训练集')}
          onChange={e => { setSearch(e.target.value); setPage(1) }} />
        {!deleted && <div className="rl-view-actions">
          <button type="button" className="button secondary" onClick={() => setAction({ kind: 'name' })}>
            <Plus size={16} />{t('新建训练集')}</button>
          <button type="button" className="button primary" onClick={() => setAction({ kind: 'import' })}>
            <Upload size={16} />{t('导入 ZIP')}</button>
        </div>}
      </div>
      <div role="tabpanel">
        {!items && !error ? <div className="inline-loading" role="status"><LoaderCircle size={18} className="spin" />{t('加载中…')}</div>
          : !rows.length ? <StatePanel icon={deleted ? Trash2 : Folders}
            title={query ? t('没有匹配的训练集') : deleted ? t('回收站为空') : t('暂无 RL 训练集')}
            description={query ? undefined : deleted ? t('删除的集合会保留在这里，可随时恢复。')
              : t('导入 ZIP 或新建训练集，整理配对后再导出为训练数据集。')} />
            : <div className="rl-set-list">
              {rows.slice((currentPage - 1) * rlPageSize, currentPage * rlPageSize).map(source => {
                const { id, display_name: name, pair_count: count, mask_count: masks } = source
                return <article key={id} className="rl-set">
                  <div className="rl-set-main">
                    {deleted ? <strong>{name}</strong> : <button type="button" className="button-reset rl-set-title"
                      onClick={() => setAction({ kind: 'pairs', source })}>{name}</button>}
                    {source.description && <p title={source.description}>{source.description}</p>}
                    <span className="field-help">{formatDate(source.updated_at)} · <code>{id}</code></span>
                  </div>
                  <div className="rl-set-summary">
                    <strong>{t('{0} 对', count)}</strong>
                    <span className="field-help">{t('{0} 对有掩码 · {1} 对无掩码', masks, count - masks)}</span>
                  </div>
                  <div className="rl-set-actions">
                    {deleted ? <button className="button secondary" disabled={!!moving} type="button"
                      onClick={() => move(source)}><RotateCcw size={15} />{t('恢复')}</button> : <>
                      <button type="button" className="button secondary" onClick={() => setAction({ kind: 'pairs', source })}>
                        <Images size={15} />{t('管理配对')}</button>
                      <button type="button" className="button secondary" onClick={() => setAction({ kind: 'import', source })}>
                        <Upload size={15} />{t('追加 ZIP')}</button>
                      <button type="button" className="button secondary" disabled={!count}
                        onClick={() => setAction({ kind: 'export', source })}><PackageCheck size={15} />{t('导出训练数据集')}</button>
                      {!!count && <a className="icon-button" href={'/api' + rlRoot + '/' + id + '/download'} download
                        title={t('下载 ZIP')} aria-label={t('下载 ZIP · {0}', name)}><Download size={16} /></a>}
                      <button type="button" className="icon-button" title={t('编辑训练集')} aria-label={t('编辑训练集 · {0}', name)}
                        onClick={() => setAction({ kind: 'name', source })}><Pencil size={16} /></button>
                      <button type="button" className="icon-button danger-icon" title={t('移入回收站')}
                        disabled={!!moving} aria-label={t('删除 {0}', name)} onClick={e => { if (e.detail < 2) move(source) }}>
                        <Trash2 size={16} /></button>
                    </>}
                  </div>
                </article>
              })}
            </div>}
        {rows.length > rlPageSize && <RlPager page={currentPage} total={rows.length} onChange={setPage} />}
      </div>
    </section>
    {action?.kind === 'import' && <RlImportDialog collection={action.source} onSaved={saved} onClose={close} />}
    {action?.kind === 'pairs' && <RlPairsDialog collection={action.source} onClose={close}
      onChanged={source => { changed(source); setAction({ kind: 'pairs', source }) }} />}
    {(action?.kind === 'name' || action?.kind === 'export') && <CollectionForm source={action.source}
      exporting={action.kind === 'export'} onSaved={saved} onExported={finishExport} onClose={close} />}
  </div>
}
