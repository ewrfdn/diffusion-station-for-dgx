import { serviceError, t } from '../i18n'
import { useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Columns2, LoaderCircle, RotateCcw, Square, Trash2, X } from 'lucide-react'
import { ApiError, describeError, request } from '../api'
import { Notice, StatePanel, Status, formatDate } from '../components'
import EvaluationDialog from './EvaluationDialog'
import EvaluationMatrix from './EvaluationMatrix'
import { activeGenerationRefreshMs, trainingRefreshMs } from './polling'
import {
  canRetryRun, evaluationPath, isActiveRun, maxWeights, runTitle, type EvaluationDetail, type EvaluationRun,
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
  onCloseDraft: () => void
  refreshKey: number
}

export default function EvaluationsTab({ draft, onCloseDraft, refreshKey }: Props) {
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
        if (selectedIds && existing.length !== target.length) setSelectedIds(existing.map(({ run }) => run.id))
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
    setSelectedIds(ids.includes(id) ? ids.filter((value) => value !== id) : [...ids, id])
  }

  async function changeRun(run: EvaluationRun, retry = false) {
    if (changingRun.current || (retry && !canRetryRun(run))) return
    const cancel = isActiveRun(run)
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

  return (
    <div className="training-stack">
      {error && <Notice>{error}</Notice>}
      {loadError && <Notice>{loadError}</Notice>}
      <section className="panel eval-history">
        <header className="panel-heading">
          <div className="training-inline-actions">
            <h2>{t('评测历史')}{history && <span className="training-pill">{total}</span>}</h2>
            {asset && (
              <button className="button secondary row-retry" type="button" onClick={() => selectAsset(null)}>
                {asset.name} {asset.version}<X size={14} aria-label={t('取消筛选')} />
              </button>
            )}
          </div>
          <div className="training-inline-actions">
            {ids.length > 0 && (
              <button type="button" className="button subtle row-retry" onClick={() => setSelectedIds([])}>
                {t('清空对比 ({0})', ids.length)}
              </button>
            )}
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
          </div>
        </header>
        {!history && !loadError && <div className="inline-loading"><LoaderCircle size={16} className="spin" />{t('加载评测历史…')}</div>}
        {history && !total && (
          <StatePanel icon={Columns2} title={t('暂无评测记录')} description={t('选择 LoRA 和验证词集合，使用不同权重进行对比。')} />
        )}
        {history && total > 0 && (
          <div className="table-scroll">
            <table className="task-table">
              <thead>
                <tr>
                  <th>{t('对比')}</th><th>{t('LoRA / 批次')}</th><th>{t('权重')}</th><th>{t('验证集合')}</th><th>{t('状态')}</th>
                  <th>{t('生成')}</th><th title={t('只统计已判定通过或不通过的图片')}>{t('通过 / 已判定')}</th><th>{t('创建时间')}</th><th>{t('操作')}</th>
                </tr>
              </thead>
              <tbody>
                {history.items.map((run) => {
                  const included = ids.includes(run.id)
                  const active = isActiveRun(run)
                  const atLimit = !included && ids.length >= maxWeights
                  const action = active ? t('停止') : t('删除')
                  return (
                    <tr key={run.id} className={included ? 'selected' : ''}>
                      <td>
                        <input type="checkbox" checked={included} disabled={atLimit} onChange={() => toggle(run.id)}
                          title={atLimit ? t('最多对比 {0} 个批次', maxWeights) : t('加入或移出对比')}
                          aria-label={t('对比批次 {0}', run.id)} />
                      </td>
                      <td>
                        <button className="button-reset eval-filter" type="button" title={t('仅查看此 LoRA 的评测')}
                          onClick={() => selectAsset(run.asset_snapshot)}>
                          {run.asset_snapshot.name} {run.asset_snapshot.version}
                        </button>
                        {run.lora_asset_id === null && <span className="field-help">{t('（已删除）')}</span>}
                        <div className="field-help">{run.id}</div>
                      </td>
                      <td data-label={t('权重')}><strong className="training-ink">{run.lora_weight === 0 ? t('基模 (0)') : run.lora_weight}</strong></td>
                      <td>{run.set_name}<div className="field-help">{run.width} × {run.height}</div></td>
                      <td><RunState run={run} />{run.error_detail && <p className="precache-error">{serviceError(run.error_detail)}</p>}</td>
                      <td data-label={t('已生成')}>{run.generated} / {run.total}</td>
                      <td data-label={t('通过 / 已判定')}>{run.decided ? `${run.passed} / ${run.decided}` : '—'}</td>
                      <td>{formatDate(run.created_at)}</td>
                      <td>
                        <div className="row-actions">
                          <button className="button secondary row-retry" type="button" onClick={() => setSelectedIds([run.id])}>{t('查看')}</button>
                          {canRetryRun(run) && (
                            <button className="button secondary row-retry" type="button" disabled={!!busy}
                              title={t('重试未生成的 {0} 张图片，保留已有图片和评价。', run.total - run.generated)}
                              onClick={() => changeRun(run, true)}>
                              {busy?.id === run.id && busy.retry ? <LoaderCircle className="spin" size={14} /> : <RotateCcw size={14} />}
                              {t('重试未完成项')}
                            </button>
                          )}
                          <button className="icon-button danger-icon" type="button" disabled={!!busy}
                            onClick={() => changeRun(run)} title={action} aria-label={t('{0}批次 {1}', action, run.id)}>
                            {busy?.id === run.id && !busy.retry ? <LoaderCircle className="spin" size={16} /> :
                              active ? <Square size={15} /> : <Trash2 size={16} />}
                          </button>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
      {!ids.length && total > 0 && <p className="field-help">{t('勾选批次以查看结果，最多同时对比 {0} 个批次。', maxWeights)}</p>}
      {selected.length !== ids.length && !loadError && <div className="inline-loading"><LoaderCircle className="spin" size={16} />{t('加载评测结果…')}</div>}
      {selected.length > 0 && <EvaluationMatrix details={selected} onRemove={toggle} onSaved={refresh} />}
      {draft !== null && (
        <EvaluationDialog assetId={draft} onClose={onCloseDraft} onCreated={(runs) => {
          onCloseDraft()
          setPage(0)
          setAsset(null)
          setError('')
          setSelectedIds(runs.map((run) => run.id))
        }} />
      )}
    </div>
  )
}
