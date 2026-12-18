import { serviceError, t } from '../i18n'
import { useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Columns2, Filter, Images, Layers, LoaderCircle, Plus, RotateCcw, Square, Trash2, X } from 'lucide-react'
import { ApiError, describeError, request } from '../api'
import { Notice, StatePanel, Status, formatDate } from '../components'
import EvaluationDialog from './EvaluationDialog'
import EvaluationMatrix from './EvaluationMatrix'
import GroupResults from './GroupResults'
import { activeGenerationRefreshMs, trainingRefreshMs } from './polling'
import {
  canRetryRun, evaluationPath, isActiveRun, isDeletedAsset, maxWeights, runTitle, selectCreatedRuns, sourceName,
  type EvaluationDetail, type EvaluationRun,
} from './evaluations'
import './evaluations.css'

const pageSize = 12
const runPath = (id: string) => `${evaluationPath}/${encodeURIComponent(id)}`
type HistoryPage = { items: EvaluationRun[]; total: number }

function RunState({ run }: { run: EvaluationRun }) {
  if (run.status === 'partial') return <span className="status status-paused"><i />{t('部分成功')}</span>
  if (isActiveRun(run) && run.stage === 'waiting_cache') {
    return <span className="status status-running"><i />{t('等待缓存')}</span>
  }
  return <Status status={run.status} />
}

interface Props {
  draft: string | null
  onCreate: () => void
  onCloseDraft: () => void
  refreshKey: number
}

export default function EvaluationsTab({ draft, onCloseDraft, onCreate, refreshKey }: Props) {
  const [page, setPage] = useState(0)
  const [asset, setAsset] = useState<EvaluationRun['asset_snapshot'] | null>(null)
  const [history, setHistory] = useState<HistoryPage | null>(null)
  const [selectedIds, setSelectedIds] = useState<string[] | null>(null)
  const [details, setDetails] = useState<EvaluationDetail[]>([])
  const [revision, setRevision] = useState(0)
  const [busy, setBusy] = useState<{ id: string; retry: boolean } | null>(null)
  const changingRun = useRef(false)
  const [error, setError] = useState('')
  const [loadError, setLoadError] = useState('')
  const total = history?.total ?? 0
  const pages = Math.max(1, Math.ceil(total / pageSize))
  const ids = selectedIds ?? history?.items.slice(0, 1).map((run) => run.id) ?? []
  const selected = details.filter(({ run }) => ids.includes(run.id))
  const batch = selected.find(({ run }) => run.type === 'batch')
  const refresh = () => setRevision((n) => n + 1)

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    const params = new URLSearchParams({ limit: String(pageSize), offset: String(page * pageSize) })
    if (asset) params.set('asset_id', asset.id)
    let timer: number
    async function update() {
      let delay = trainingRefreshMs
      try {
        const result = await request<HistoryPage>(`${evaluationPath}?${params}`, { signal })
        if (signal.aborted) return
        if (page && result.total <= page * pageSize) {
          setPage(Math.max(0, Math.ceil(result.total / pageSize) - 1))
          return
        }
        setHistory(result)
        const target = selectedIds ?? result.items.slice(0, 1).map((run) => run.id)
        const data = await Promise.all(target.map(async (id) => {
          try {
            return await request<EvaluationDetail>(runPath(id), { signal })
          } catch (failure) {
            if (failure instanceof ApiError && failure.status === 404) return null
            throw failure
          }
        }))
        if (signal.aborted) return
        const existing = data.filter((item) => item !== null)
        // Keep a live review attached to this group, even when a new run arrives during polling.
        if ((!selectedIds && existing[0]?.run.type === 'batch') || (selectedIds && existing.length !== target.length)) {
          setSelectedIds(existing.map(({ run }) => run.id))
        }
        if (result.items.some(isActiveRun) || existing.some(({ run }) => isActiveRun(run))) {
          delay = activeGenerationRefreshMs
        }
        setDetails(existing)
        setLoadError('')
      } catch (failure) {
        if (!signal.aborted) setLoadError(describeError(failure, t('加载评测历史失败')))
      }
      if (!signal.aborted) timer = window.setTimeout(update, delay)
    }
    update()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [page, asset, selectedIds, refreshKey, revision])

  function selectAsset(next: typeof asset) {
    setAsset(next)
    setHistory(null)
    setPage(0)
    setSelectedIds(null)
  }

  function toggle(id: string) {
    // The user may check the next run while the previously selected details are still loading.
    const grouped = ids.some((value) => history?.items.find((run) => run.id === value)?.type === 'batch')
    if (batch || grouped) setSelectedIds([id])
    else setSelectedIds(ids.includes(id) ? ids.filter((value) => value !== id) : [...ids, id])
  }

  async function changeRun(run: EvaluationRun, retry = false) {
    if (changingRun.current || (retry && !canRetryRun(run))) return
    const cancel = isActiveRun(run)
    if (run.type === 'batch' && !retry && !cancel) return
    const hint = cancel ? t('已生成的图片将保留。') : t('此批次的全部评测图和评价将永久删除，其他批次不受影响。')
    const label = cancel ? t('停止') : t('删除')
    if (!retry && !window.confirm(t('确认{0}评测「{1}」？\n{2} · {3}\n{4}', label, runTitle(run), run.id, run.set_name, hint))) return
    changingRun.current = true
    setBusy({ id: run.id, retry })
    setError('')
    try {
      if (retry) {
        const updated = await request<EvaluationDetail>(runPath(run.id) + '/retry', { method: 'POST' })
        setHistory((old) => old && { ...old, items: old.items.map((item) => item.id === run.id ? updated.run : item) })
        setDetails((old) => old.map((item) => item.run.id === run.id ? updated : item))
      } else if (cancel) {
        await request(runPath(run.id) + '/cancel', { method: 'POST' })
      } else {
        await request(runPath(run.id), { method: 'DELETE' })
        setSelectedIds((old) => old?.filter((id) => id !== run.id) ?? null)
      }
      refresh()
    } catch (failure) {
      setError(describeError(failure, retry ? t('重试未完成项失败') : t('{0}评测失败', label)))
      if (failure instanceof ApiError && failure.status === 409) refresh()
    } finally {
      changingRun.current = false
      setBusy(null)
    }
  }

  const empty = history && !total && !asset
  return (
    <div className="training-stack evaluation-page">
      {error && <Notice>{error}</Notice>}
      {loadError && <Notice>{loadError}</Notice>}
      {!history && !loadError && <div className="inline-loading"><LoaderCircle size={16} className="spin" />{t('加载评测历史…')}</div>}
      {empty && (
        <section className="panel eval-empty">
          <div className="eval-illustration" aria-hidden="true">
            <svg width="212" height="158" viewBox="0 0 212 158" fill="none">
              {[-18, 16, 0].map((angle, i) => (
                <g key={i} transform={`translate(${[23, 87, 55][i]} ${[36, 35, 20][i]}) rotate(${angle} 51 50)`}>
                  <rect width="102" height="103" rx="12" fill="var(--surface-header)" stroke="var(--accent-line)" />
                  <rect x="8" y="8" width="86" height="68" rx="6" fill="var(--accent-soft)" />
                  <circle cx="68" cy="28" r="9" fill="var(--accent-highlight)" />
                  <path d="M8 63L37 32L77 76H14Q8 76 8 70Z" fill="var(--theme)" />
                  <path d="M39 76L71 43L94 62V70Q94 76 88 76Z" fill="var(--accent)" />
                  <path d="M12 89H49M79 89H89" stroke="var(--accent-line)" strokeWidth="4" strokeLinecap="round" />
                </g>
              ))}
              <path d="M169 4Q171 20 185 21Q171 23 169 38Q167 23 153 21Q167 20 169 4Z" fill="var(--accent-highlight)" />
            </svg>
          </div>
          <h2>{t('还没有验证任务')}</h2>
          <p>{t('选择已发布的 LoRA 或训练 Checkpoint，生成图片并逐张评价。')}</p>
          <button className="button primary" type="button" onClick={onCreate}><Plus size={16} />{t('新建验证任务')}</button>
          <div className="eval-shortcuts">
            <a href="#/training/loras">{t('LoRA 管理')}</a>
            <a href="#/training-data/validation">{t('验证集合')}</a>
          </div>
        </section>
      )}
      {history && !empty && (
        <div className="eval-workspace">
          <section className="panel eval-history">
            <header className="panel-heading">
              <h2>{t('验证任务')}<span className="training-pill">{total}</span></h2>
              {ids.length > 1 && (
                <button type="button" className="button subtle row-retry" onClick={() => setSelectedIds([])}>
                  {t('清空对比 ({0})', ids.length)}
                </button>
              )}
            </header>
            <div className="eval-list-tool">
              {asset ? (
                <button className="button secondary" type="button" onClick={() => selectAsset(null)}>
                  {sourceName(asset)}<X size={14} aria-label={t('取消筛选')} />
                </button>
              ) : <span><Columns2 size={14} />{t('勾选普通验证进行对比，点击素材组按词评审。')}</span>}
            </div>
            <div className="eval-list" key={page}>
              {!total && <p className="muted">{t('暂无评测记录')}</p>}
              {history.items.map((run) => {
                const included = ids.includes(run.id)
                const active = isActiveRun(run)
                const grouped = run.type === 'batch'
                const atLimit = !included && ids.length >= maxWeights
                const action = active ? t('停止') : t('删除')
                return (
                  <article key={run.id} className={'eval-job' + (included ? ' selected' : '')}>
                    <div className="eval-job-top">
                      {grouped ? <Layers className="eval-group-icon" size={16} aria-label={t('DPO 素材组')} /> : (
                        <input type="checkbox" checked={included} disabled={atLimit} onChange={() => toggle(run.id)}
                          title={atLimit ? t('最多对比 {0} 个批次', maxWeights) : t('加入或移出对比')}
                          aria-label={t('对比批次 {0}', run.id)} />
                      )}
                      <button type="button" className="eval-job-name" aria-label={t('查看任务 {0}', run.id)}
                        title={runTitle(run) + ' · ' + run.id} onClick={() => setSelectedIds([run.id])}>
                        <strong>{sourceName(run.asset_snapshot)}{isDeletedAsset(run) && t('（已删除）')}</strong>
                        <span title={run.set_name}>{grouped && <b>DPO ×{run.runtime.images_per_prompt} · </b>}{t('权重')} {run.lora_weight} · {run.set_name}</span>
                      </button>
                      <RunState run={run} />
                    </div>
                    <div className="eval-job-progress">
                      <progress value={run.generated} max={run.total || 1} aria-label={t('已生成')} />
                      <span>{run.generated} / {run.total}</span>
                    </div>
                    {run.error_detail && <p className="precache-error">{serviceError(run.error_detail)}</p>}
                    <footer>
                      <time dateTime={run.created_at}>{formatDate(run.created_at)}</time>
                      {!asset && <button type="button" className="icon-button" title={t('仅查看此 LoRA 的评测')}
                        aria-label={t('按 LoRA 筛选')} onClick={() => selectAsset(run.asset_snapshot)}><Filter size={14} /></button>}
                      {canRetryRun(run) && (
                        <button className="icon-button" type="button" disabled={!!busy}
                          title={t('重试未生成的 {0} 张图片，保留已有图片和评价。', run.total - run.generated)}
                          aria-label={t('重试未完成项')} onClick={() => changeRun(run, true)}>
                          {busy?.id === run.id && busy.retry ? <LoaderCircle className="spin" size={14} /> : <RotateCcw size={14} />}
                        </button>
                      )}
                      {(!grouped || active) && <button className="icon-button danger-icon" type="button" disabled={!!busy}
                        onClick={() => changeRun(run)} title={action} aria-label={t('{0}批次 {1}', action, run.id)}>
                        {busy?.id === run.id && !busy.retry ? <LoaderCircle className="spin" size={16} /> :
                          active ? <Square size={14} /> : <Trash2 size={14} />}
                      </button>}
                    </footer>
                  </article>
                )
              })}
            </div>
            {pages > 1 && (
              <nav aria-label={t('评测历史分页')} className="sample-pager">
                <button className="icon-button" type="button" aria-label={t('上一页')} disabled={!page} onClick={() => setPage(page - 1)}>
                  <ChevronLeft size={18} />
                </button>
                <span>{page + 1} / {pages}</span>
                <button className="icon-button" type="button" aria-label={t('下一页')} disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>
                  <ChevronRight size={18} />
                </button>
              </nav>
            )}
          </section>
          {!ids.length ? <StatePanel icon={Images} title={t('请选择要查看的任务')} /> :
            selected.length !== ids.length ? (!loadError && <div className="inline-loading"><LoaderCircle className="spin" size={16} />{t('加载评测结果…')}</div>) :
              batch ? (batch.group
                ? <GroupResults key={batch.group.id} run={batch.run} group={batch.group} onSaved={refresh} onDeleted={() => {
                  setDetails([])
                  setHistory(null)
                  setSelectedIds(null)
                  refresh()
                }} />
                : <Notice>{t('未收到素材组详情，请刷新后重试。')}</Notice>)
                : <EvaluationMatrix details={selected} onRemove={toggle} onSaved={refresh} />}
        </div>
      )}
      {draft !== null && (
        <EvaluationDialog assetId={draft} onClose={onCloseDraft} onCreated={(runs) => {
          onCloseDraft()
          setPage(0)
          setAsset(null)
          setError('')
          setSelectedIds(selectCreatedRuns(runs))
        }} />
      )}
    </div>
  )
}
