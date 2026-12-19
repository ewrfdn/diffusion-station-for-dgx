import { serviceError, t } from './i18n'
import { useEffect, useState, type ReactNode } from 'react'
import { ChevronLeft, ChevronRight, FileText, Image as ImageIcon, LoaderCircle, RefreshCw, Sparkles, X } from 'lucide-react'
import { describeError, request, taskPath } from './api'
import { captionItemStatusLabels, captionProgress, Dialog, digits, formatBytes, formatDate, Notice, Status } from './components'
import { CaptionFilters } from './CaptionFilters'
import { CaptionTextCell } from './CaptionSummary'
import CaptionViewer from './CaptionViewer'
import Thumbnail from './Thumbnail'
import { collectionUrl } from './datasetSources'
import { isActive } from './taskActions'
import { useCaptionItems } from './useCaptionItems'
import type { CaptionCollection, CaptionItem, CaptionTask, LlmCallRecord } from './tasks.types'

interface Preview {
  title: string
  url: string
  subtitle?: string | null
}

interface ItemFilter {
  id: number
  relPath: string
}

interface CaptionDetailsProps {
  task: CaptionTask
  collection?: CaptionCollection
  onTaskChanged: () => void
  onClose: () => void
  actions: ReactNode
  notice: ReactNode
}

interface ItemsTabProps {
  task: CaptionTask
  collection?: CaptionCollection
  onTaskChanged: () => void
  onInspectCalls: (item: ItemFilter) => void
}

interface CallsTabProps {
  taskId: string
  itemFilter: ItemFilter | null
  onClearItemFilter: () => void
}

interface CallList {
  items: LlmCallRecord[]
  total: number
}


const pageSize = 25

function formatPercent(rate?: number) {
  if (rate == null || Number.isNaN(rate)) return '0%'
  return `${Math.round(rate * 1000) / 10}%`
}

function useTaskPage<T>(path: string, page: number, filters: Record<string, string>, fallback: string) {
  const [reload, setReload] = useState(0)
  const [result, setResult] = useState<{ url: string; data?: T; error?: string } | null>(null)
  const query = new URLSearchParams({ offset: String(page * pageSize), limit: String(pageSize), ...filters })
  const url = `${path}?${query}`

  useEffect(() => {
    const controller = new AbortController()
    request<T>(url, { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setResult({ url, data })
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setResult({ url, error: describeError(failure, fallback) })
      })
    return () => controller.abort()
  }, [url, fallback, reload])

  const current = result?.url === url ? result : null
  return { data: current?.data, error: current?.error, refresh: () => setReload((n) => n + 1) }
}

function MiniPager({ page, total, onChange }: { page: number; total: number; onChange: (page: number) => void }) {
  const pages = Math.max(1, Math.ceil(total / pageSize))
  if (pages <= 1) return null
  return (
    <div className="pager caption-pager">
      <button className="button secondary" type="button" disabled={page <= 0} onClick={() => onChange(page - 1)}>
        <ChevronLeft size={15} aria-hidden="true" />{t('上一页')}
      </button>
      <span>{t('第 {0} / {1} 页（共 {2} 条）', page + 1, pages, digits.format(total))}</span>
      <button className="button secondary" type="button" disabled={page >= pages - 1} onClick={() => onChange(page + 1)}>
        {t('下一页')}<ChevronRight size={15} aria-hidden="true" />
      </button>
    </div>
  )
}

function ImageLightbox({ image, onClose }: { image: Preview; onClose: () => void }) {
  return (
    <Dialog title={image.title} className="preview-dialog" onClose={onClose}>
      <div className="preview-photo">
        <img src={image.url} alt={image.title} />
      </div>
      {image.subtitle && (
        <div className="dialog-body caption-lightbox-note">
          <p>{image.subtitle}</p>
        </div>
      )}
    </Dialog>
  )
}

function OverviewTab({ task, collection, onPreview }: { task: CaptionTask; collection?: CaptionCollection; onPreview: (image: Preview) => void }) {
  const { params } = task
  const { snapshot, references = [] } = params
  const refSnaps = snapshot?.references ?? []
  const summary = task.summary || {}
  const { total, done, percent } = captionProgress(summary)
  const lowCacheWarning = (summary.calls_total ?? 0) > 1 && (summary.input_tokens ?? 0) > 0 && (summary.cached_tokens ?? 0) === 0

  return (
    <div className="caption-overview">
      {summary.error && <Notice>{serviceError(summary.error)}</Notice>}

      <section className="caption-token-grid" aria-label={t('Token 与缓存汇总')}>
        <div className="caption-metric">
          <span>{t('标注进度')}</span>
          <strong>{digits.format(done)} / {digits.format(total)}</strong>
          <small>
            {t('成功 {0}{1} · 失败 {2}{3}', digits.format(summary.succeeded ?? 0), summary.reused ? t('（其中沿用 {0}）', digits.format(summary.reused)) : '', digits.format(summary.failed ?? 0), summary.deleted ? t(' · 已软删 {0}', digits.format(summary.deleted)) : '')}
          </small>
          <div className="progress-bar" aria-hidden="true"><span style={{ width: `${percent}%` }} /></div>
        </div>
        <div className="caption-metric">
          <span>{t('总输入 Token')}</span>
          <strong>{digits.format(summary.input_tokens ?? 0)}</strong>
          <small>{t('总调用 {0} 次', digits.format(summary.calls_total ?? 0))}</small>
        </div>
        <div className="caption-metric highlight">
          <span>{t('缓存命中')}</span>
          <strong>{digits.format(summary.cached_tokens ?? 0)}</strong>
          <small>{t('命中率 {0}{1}', formatPercent(summary.cache_hit_rate), summary.cache_write_tokens ? t(' · 写入 {0}', digits.format(summary.cache_write_tokens)) : '')}</small>
        </div>
        <div className="caption-metric">
          <span>{t('总输出 Token')}</span>
          <strong>{digits.format(summary.output_tokens ?? 0)}</strong>
          <small>{summary.reasoning_tokens ? t('思考 {0}', digits.format(summary.reasoning_tokens)) : t('总计 {0}', digits.format(summary.total_tokens ?? 0))}</small>
        </div>
      </section>

      {lowCacheWarning && (
        <p className="caption-hint">
          {t('未命中缓存，请检查前缀长度及供应商缓存设置。')}
        </p>
      )}

      {!!summary.unmatched && (
        <section className="caption-hint">
          <strong>{t('未匹配或冲突 {0} 张', digits.format(summary.unmatched))}</strong>
          <p>{t('这些图片未加入本次标注，不计入标注进度和失败数。')}</p>
          {!!summary.scan_errors?.length && (
            <details className="caption-scan-errors">
              <summary>{t('查看扫描明细')}</summary>
              <ul>
                {summary.scan_errors.map(({ image, message }, index) => (
                  <li key={index}><code>{image}</code> {message}</li>
                ))}
              </ul>
            </details>
          )}
        </section>
      )}

      <dl className="details-list">
        <dt>{t('状态')}</dt><dd><Status status={task.deletion_pending ? 'deletion_pending' : task.status} /></dd>
        <dt>{t('任务 ID')}</dt><dd><code>{task.id}</code></dd>
        <dt>{t('任务备注')}</dt><dd>{params.remark || '—'}</dd>
        <dt>{t('标注集合')}</dt><dd>{collection?.name || task.collection_id || '—'}{collection?.status === 'deleted' && t('（回收站）')}</dd>
        <dt>{t('标签')}</dt><dd>{params.tags?.join(t('、')) || '—'}</dd>
        {task.source_task_id && <><dt>{t('来源任务')}</dt><dd><a className="text-link" href={`#/gallery/${encodeURIComponent(task.source_task_id)}`}>{task.source_task_id}</a></dd></>}
        {params.archive_name && <><dt>{t('来源压缩包')}</dt><dd>{params.archive_name}</dd></>}
        <dt>{t('标注目录')}</dt><dd><code>{task.input_dir}</code></dd>
        <dt>{t('提示词模板')}</dt><dd>{snapshot?.template_name || `#${params.template_id}`}</dd>
        <dt>{t('注入位置')}</dt><dd>{snapshot?.prompt_role === 'user' ? t('用户消息') : t('系统消息')}</dd>
        <dt>{t('并发请求数')}</dt><dd>{params.concurrency ?? 4}</dd>
        <dt>{t('覆盖模式')}</dt><dd>{params.overwrite ? t('覆盖已有标注') : t('保留已有标注')}</dd>
        <dt>{t('创建时间')}</dt><dd>{formatDate(task.created_at)}</dd>
        <dt>{t('开始时间')}</dt><dd>{formatDate(task.started_at)}</dd>
        <dt>{t('结束时间')}</dt><dd>{formatDate(task.finished_at)}</dd>
      </dl>

      {references.length > 0 && (
        <section className="caption-section">
          <h3>{t('参考图快照（{0} 张）', references.length)}</h3>
          <div className="ref-snapshot-grid">
            {references.map((ref, idx) => {
              const snap = refSnaps[idx]
              const url = `/api/tasks/${encodeURIComponent(task.id)}/references/${idx + 1}`
              return (
                <div className="ref-snapshot-card" key={idx}>
                  <button
                    className="ref-snapshot-thumb"
                    type="button"
                    onClick={() => onPreview({ title: t('参考图 {0}', idx + 1), url, subtitle: ref.description || ref.source })}
                  >
                    <img src={url} alt={t('参考图 {0}', idx + 1)} loading="lazy" />
                  </button>
                  <div className="ref-snapshot-info">
                    <strong>{t('参考图 {0}', idx + 1)}</strong>
                    {ref.description && <p>{ref.description}</p>}
                    <code title={ref.source}>{ref.source}</code>
                    {snap && <span className="muted">{formatBytes(snap.bytes)} · {snap.sha256.slice(0, 12)}</span>}
                  </div>
                </div>
              )
            })}
          </div>
        </section>
      )}

      {snapshot?.system_prompt && (
        <section className="caption-section">
          <h3>{t('提示词快照')}</h3>
          <pre className="prompt-preview caption-prompt-snapshot">{snapshot.system_prompt}</pre>
        </section>
      )}
    </div>
  )
}

type ItemStatus = CaptionItem['processing_status'] | 'all'
const itemStatuses = ['all', ...Object.keys(captionItemStatusLabels)] as ItemStatus[]

function ItemsTab({ task, collection, onTaskChanged, onInspectCalls }: ItemsTabProps) {
  const [statusFilter, setStatusFilter] = useState<ItemStatus>('all')
  const { page, setPage, data, error, refresh, viewer, setPreviewItemId, rangeFilters, loading } = useCaptionItems({
    itemsPath: `${taskPath(task.id)}/caption-items`, pageSize, refreshId: task.status,
    processingStatus: statusFilter, onSaved: onTaskChanged,
  })

  function changeStatus(next: ItemStatus) {
    setStatusFilter(next)
    setPage(0)
  }

  return (
    <div className="caption-tab-pane">
      <div className="caption-tab-bar">
        <div className="filter-bar" role="group" aria-label={t('标注项状态筛选')}>
          {itemStatuses.map((value) => (
            <button key={value} type="button" className="filter" aria-pressed={statusFilter === value} onClick={() => changeStatus(value)}>
              {value === 'all' ? t('全部') : captionItemStatusLabels[value]}
            </button>
          ))}
        </div>
        <CaptionFilters {...rangeFilters} />
        <button className="icon-button" type="button" onClick={refresh} title={t('刷新列表')} aria-label={t('刷新标注项')}>
          <RefreshCw size={16} aria-hidden="true" />
        </button>
      </div>
      {error && <Notice>{error}</Notice>}
      {loading && <p className="inline-loading"><LoaderCircle size={17} className="spin" aria-hidden="true" />{t('正在读取标注项…')}</p>}
      {data && (
        data.items.length ? (
          <>
            <div className="table-scroll">
              <table className="task-table caption-detail-table">
                <thead>
                  <tr>
                    <th>{t('图片')}</th>
                    <th>{t('状态')}</th>
                    <th>{t('尝试')}</th>
                    <th>{t('标注内容 / 错误')}</th>
                    <th>{t('操作')}</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((item) => (
                    <tr key={item.id}>
                      <td>
                        <div className="caption-item-cell">
                          <button
                            className="caption-mini-thumb"
                            type="button"
                            aria-label={t('阅览标注 {0}', item.rel_path)}
                            onClick={() => setPreviewItemId(item.id)}
                          >
                            <Thumbnail id={item.id} type="caption" alt={item.rel_path} />
                          </button>
                          <code className="caption-rel-path" title={item.path}>{item.rel_path}</code>
                        </div>
                      </td>
                      <td>
                        <span className={`status status-${item.processing_status}`}>
                          <i />{captionItemStatusLabels[item.processing_status]}
                        </span>
                        {item.status === 'deleted' && <span className="status status-failed"><i />{t('已软删除')}</span>}
                      </td>
                      <td>{item.attempts}</td>
                      <CaptionTextCell item={item} />
                      <td>
                        <button
                          className="button secondary row-retry"
                          type="button"
                          onClick={() => onInspectCalls({ id: item.id, relPath: item.rel_path })}
                        >
                          {t('调用记录')}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <MiniPager page={page} total={data.total} onChange={setPage} />
          </>
        ) : <p className="muted caption-empty">{t('当前筛选条件下没有标注项。')}</p>
      )}
      {viewer && <CaptionViewer {...viewer} taskRunning={task.deletion_pending || isActive(task) || collection?.busy}
        collectionDeleted={collection?.status === 'deleted'} />}
    </div>
  )
}

function CallsTab({ taskId, itemFilter, onClearItemFilter }: CallsTabProps) {
  const [page, setPage] = useState(0)
  const { data, error, refresh } = useTaskPage<CallList>(
    `${taskPath(taskId)}/llm-calls`, page, itemFilter ? { item_id: String(itemFilter.id) } : {}, t('无法读取调用记录。'),
  )

  return (
    <div className="caption-tab-pane">
      <div className="caption-tab-bar">
        <div className="caption-filter-meta">
          {itemFilter && (
            <span className="caption-filter-chip">
              <span>{t('仅看图片：{0}', itemFilter.relPath)}</span>
              <button type="button" className="icon-button" aria-label={t('清除图片筛选')} onClick={() => { setPage(0); onClearItemFilter() }}>
                <X size={14} aria-hidden="true" />
              </button>
            </span>
          )}
        </div>
        <button className="icon-button" type="button" onClick={refresh} title={t('刷新调用记录')} aria-label={t('刷新调用记录')}>
          <RefreshCw size={16} aria-hidden="true" />
        </button>
      </div>
      {error && <Notice>{error}</Notice>}
      {!data && !error && <p className="inline-loading"><LoaderCircle size={17} className="spin" aria-hidden="true" />{t('正在读取调用记录…')}</p>}
      {data && (
        data.items.length ? (
          <>
            <div className="table-scroll">
              <table className="task-table caption-detail-table">
                <thead>
                  <tr>
                    <th>{t('时间')}</th>
                    <th>{t('图片')}</th>
                    <th>{t('模型')}</th>
                    <th>{t('尝试')}</th>
                    <th>{t('状态')}</th>
                    <th>{t('输入 / 缓存 / 输出')}</th>
                    <th>{t('耗时')}</th>
                    <th>{t('结果 / 错误')}</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((call) => (
                    <tr key={call.id}>
                      <td><time dateTime={call.started_at}>{formatDate(call.started_at)}</time></td>
                      <td><code className="caption-rel-path" title={call.item_rel_path || ''}>{call.item_rel_path || `#${call.item_id ?? '—'}`}</code></td>
                      <td><code>{call.model_key}</code></td>
                      <td>#{call.attempt}</td>
                      <td>
                        <Status status={call.status} />
                        {call.http_status != null && <span className="call-http-code">{call.http_status}</span>}
                      </td>
                      <td className="call-tokens-cell">
                        <span>{call.input_tokens != null ? digits.format(call.input_tokens) : '—'}</span>
                        {' / '}
                        <strong className={call.cached_tokens ? 'cache-hit-num' : ''}>
                          {call.cached_tokens != null ? digits.format(call.cached_tokens) : '—'}
                        </strong>
                        {' / '}
                        <span>{call.output_tokens != null ? digits.format(call.output_tokens) : '—'}</span>
                        {!!call.cache_write_tokens && <small className="muted">{t(' (写 {0})', digits.format(call.cache_write_tokens))}</small>}
                      </td>
                      <td>{call.latency_ms != null ? `${digits.format(call.latency_ms)} ms` : '—'}</td>
                      <td className="caption-text-cell">
                        {call.caption ? (
                          <div className="caption-excerpt" title={call.caption}>{call.caption}</div>
                        ) : call.error ? (
                          <span className="caption-error-text">{serviceError(call.error)}</span>
                        ) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <MiniPager page={page} total={data.total} onChange={setPage} />
          </>
        ) : <p className="muted caption-empty">{t('暂无模型调用记录。')}</p>
      )}
    </div>
  )
}

export default function CaptionDetails({ task, collection, onClose, notice, actions, onTaskChanged }: CaptionDetailsProps) {
  const [tab, setTab] = useState<'overview' | 'items' | 'calls'>('overview')
  const [preview, setPreview] = useState<Preview | null>(null)
  const [callItemFilter, setCallItemFilter] = useState<ItemFilter | null>(null)

  function inspectItemCalls(item: ItemFilter) {
    setCallItemFilter(item)
    setTab('calls')
  }

  return (
    <>
      <Dialog title={t('标注任务详情')} titleIcon={Sparkles} className="caption-details-dialog" onClose={onClose}>
        <div className="caption-details-tabs" role="tablist" aria-label={t('标注任务详情标签')}>
          <button type="button" role="tab" aria-selected={tab === 'overview'} className="filter" aria-pressed={tab === 'overview'} onClick={() => setTab('overview')}>
            <FileText size={15} aria-hidden="true" />{t('概览')}
          </button>
          <button type="button" role="tab" aria-selected={tab === 'items'} className="filter" aria-pressed={tab === 'items'} onClick={() => setTab('items')}>
            <ImageIcon size={15} aria-hidden="true" />{t('标注项 ({0})', digits.format(task.summary?.images_total ?? 0))}
          </button>
          <button type="button" role="tab" aria-selected={tab === 'calls'} className="filter" aria-pressed={tab === 'calls'} onClick={() => setTab('calls')}>
            <Sparkles size={15} aria-hidden="true" />{t('调用记录 ({0})', digits.format(task.summary?.calls_total ?? 0))}
          </button>
          <div className="caption-details-jumps">
            <a className="text-link" href={collectionUrl(task.collection_id || task.id)} onClick={onClose}>
              {t('查看标注')}
            </a>
            <a className="text-link" href={`#/calls/${encodeURIComponent(task.id)}`} onClick={onClose}>
              {t('请求明细')}
            </a>
          </div>
        </div>
        <div className="dialog-body caption-details-body">
          {notice}
          {tab === 'overview' && <OverviewTab task={task} collection={collection} onPreview={setPreview} />}
          {tab === 'items' && (
            <ItemsTab
              task={task}
              collection={collection}
              onTaskChanged={onTaskChanged}
              onInspectCalls={inspectItemCalls}
            />
          )}
          {tab === 'calls' && (
            <CallsTab
              taskId={task.id}
              itemFilter={callItemFilter}
              onClearItemFilter={() => setCallItemFilter(null)}
            />
          )}
        </div>
        {actions}
      </Dialog>
      {preview && <ImageLightbox image={preview} onClose={() => setPreview(null)} />}
    </>
  )
}
