import { useCallback, useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Columns2, LoaderCircle, Plus, X } from 'lucide-react'
import { ApiError, describeError, request } from '../api'
import { Notice, useConfirm } from '../components'
import { serviceError, t } from '../i18n'
import EvaluationDialog from './EvaluationDialog'
import EvaluationPreview from './EvaluationPreview'
import EvaluationRunTable from './EvaluationRunTable'
import { DeleteGroupDialog } from './GroupResults'
import { activeGenerationRefreshMs, trainingRefreshMs } from './polling'
import type { PreferenceGroup } from './preferences'
import {
  canRetryRun, evaluationPath, isActiveRun, isUnfinishedRun, maxWeights, runPath, runTitle, selectCreatedRuns, sourceName,
  type EvaluationAction, type EvaluationDetail, type EvaluationRun,
} from './evaluations'
import './evaluations.css'

const pageSize = 12
type HistoryPage = { items: EvaluationRun[]; total: number }

interface Props {
  draft: string | null
  onCreate: () => void
  onCloseDraft: () => void
  refreshKey: number
}

export default function EvaluationsTab({ draft, onCloseDraft, onCreate, refreshKey }: Props) {
  const { confirmAction, confirmDialog } = useConfirm()
  const [page, setPage] = useState(0)
  const [asset, setAsset] = useState<EvaluationRun['asset_snapshot'] | null>(null)
  const [history, setHistory] = useState<HistoryPage | null>(null)
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [previewIds, setPreviewIds] = useState<string[]>([])
  const previewing = previewIds.length > 0
  const [deletingGroup, setDeletingGroup] = useState<{ run: EvaluationRun; group: PreferenceGroup } | null>(null)
  const [revision, setRevision] = useState(0)
  const [busy, setBusy] = useState<{ id: string; action: EvaluationAction } | null>(null)
  const changingRun = useRef(false)
  const [error, setError] = useState('')
  const [loadError, setLoadError] = useState('')
  const total = history?.total ?? 0
  const pages = Math.max(1, Math.ceil(total / pageSize))
  const refresh = () => setRevision((n) => n + 1)

  useEffect(() => {
    if (previewing || deletingGroup) return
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
        if (result.items.some(isActiveRun)) delay = activeGenerationRefreshMs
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
  }, [page, asset, previewing, deletingGroup, refreshKey, revision])

  function selectAsset(next: typeof asset) {
    setAsset(next)
    setHistory(null)
    setPage(0)
    setSelectedIds([])
  }

  function toggle(id: string) {
    setSelectedIds((old) => old.includes(id) ? old.filter((value) => value !== id) :
      old.length < maxWeights ? [...old, id] : old)
  }

  const removeRuns = useCallback((ids: string[], missing = false) => {
    const keep = (id: string) => !ids.includes(id)
    setSelectedIds((old) => old.filter(keep))
    setPreviewIds((old) => old.filter(keep))
    if (missing) setError(t('任务已删除，已从预览中移除。'))
  }, [])

  function removeDeletedRun(id: string) {
    removeRuns([id])
    setHistory((old) => {
      if (!old || !old.items.some((item) => item.id === id)) return old
      return { items: old.items.filter((item) => item.id !== id), total: old.total - 1 }
    })
  }

  async function changeRun(run: EvaluationRun, action: EvaluationAction) {
    if (changingRun.current || (action === 'retry' && !canRetryRun(run))) return
    const label = { pause: t('暂停'), resume: t('继续'), cancel: t('停止'), delete: t('删除'), retry: t('重试') }[action]
    if (action === 'cancel' || (action === 'delete' && run.type !== 'batch')) {
      if (!await confirmAction({
        title: action === 'cancel' ? t('停止评测') : t('删除评测'),
        subject: `${runTitle(run)}\n${run.id} · ${run.set_name}`,
        message: action === 'cancel' ? t('已生成的图片将保留。') : t('此批次的全部评测图和评价将永久删除，其他批次不受影响。'),
        confirmLabel: action === 'cancel' ? t('确认停止') : t('确认删除'),
        danger: true,
      })) return
    }
    changingRun.current = true
    setBusy({ id: run.id, action })
    setError('')
    try {
      const path = runPath(run.id)
      if (action === 'delete' && run.type === 'batch') {
        const detail = await request<EvaluationDetail>(path)
        const { group } = detail
        if (!group || group.id !== run.group_id || group.run_id !== run.id || isUnfinishedRun(detail.run)) {
          throw new ApiError(409, serviceError('评测状态已变化，请刷新后重试'))
        }
        setDeletingGroup({ run: detail.run, group })
        return
      }
      if (action === 'delete') {
        await request(path, { method: 'DELETE' })
        removeDeletedRun(run.id)
      } else {
        const updated = action === 'retry'
          ? (await request<EvaluationDetail>(path + '/retry', { method: 'POST' })).run
          : await request<EvaluationRun>(path + '/' + action, { method: 'POST' })
        setHistory((old) => old && { ...old, items: old.items.map((item) => item.id === run.id ? updated : item) })
      }
      refresh()
    } catch (failure) {
      setError(describeError(failure, action === 'retry' ? t('重试未完成项失败') : t('{0}评测失败', label)))
      refresh()
    } finally {
      changingRun.current = false
      setBusy(null)
    }
  }

  const empty = history && !total && !asset
  return (
    <div className="training-stack evaluation-page">
      {confirmDialog}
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
          <p>{t('选择基座模型直接生成，或加载 LoRA、训练 Checkpoint 后对比效果。')}</p>
          <button className="button primary" type="button" onClick={onCreate}><Plus size={16} />{t('新建验证任务')}</button>
          <div className="eval-shortcuts">
            <a href="#/training-models">{t('本地模型管理')}</a>
            <a href="#/training/loras">{t('LoRA 管理')}</a>
            <a href="#/training-data/validation">{t('验证集合')}</a>
          </div>
        </section>
      )}
      {history && !empty && (
        <section className="panel eval-history">
          <header className="panel-heading">
            <h2>{t('验证任务')}<span className="training-pill">{total}</span></h2>
            {asset && (
              <button className="button secondary eval-filter" type="button" onClick={() => selectAsset(null)}>
                <span>{sourceName(asset)}</span><X size={14} aria-label={t('取消筛选')} />
              </button>
            )}
            <div className="eval-compare-actions">
              {selectedIds.length > 0 ? (
                <button type="button" className="button subtle row-retry" onClick={() => setSelectedIds([])}>
                  {t('清空选择')}
                </button>
              ) : <span>{t('勾选多个任务可对比生成结果。')}</span>}
              <button type="button" className="button secondary row-retry" disabled={selectedIds.length < 2}
                aria-haspopup="dialog" onClick={() => setPreviewIds(selectedIds)}>
                <Columns2 size={15} />{t('对比所选')}{selectedIds.length > 0 && ' (' + selectedIds.length + ')'}
              </button>
            </div>
          </header>
          {!total ? <p className="muted">{t('暂无评测记录')}</p> : (
            <EvaluationRunTable runs={history.items} selectedIds={selectedIds} busy={busy}
              onToggle={toggle} onView={(id) => setPreviewIds([id])} onFilter={asset ? undefined : selectAsset}
              onChangeRun={changeRun} />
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
        </section>
      )}
      {previewing && <EvaluationPreview ids={previewIds} onClose={() => setPreviewIds([])} onRemove={removeRuns} />}
      {deletingGroup && <DeleteGroupDialog {...deletingGroup} onClose={() => setDeletingGroup(null)} onDeleted={() => {
        removeDeletedRun(deletingGroup.run.id)
        setDeletingGroup(null)
      }} />}
      {draft !== null && (
        <EvaluationDialog assetId={draft} onClose={onCloseDraft} onCreated={(runs) => {
          onCloseDraft()
          setPage(0)
          setAsset(null)
          setError('')
          const created = selectCreatedRuns(runs)
          setSelectedIds(created.length > 1 ? created : [])
          refresh()
        }} />
      )}
    </div>
  )
}
