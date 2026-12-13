import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, FileText, Image as ImageIcon, LoaderCircle, RefreshCw, Sparkles, Trash2, X } from 'lucide-react'
import { describeError, request, taskPath } from './api.js'
import { Dialog, digits, formatDate, Notice, Status } from './components.jsx'

const itemStatusLabels = {
  all: '全部',
  succeeded: '已完成',
  skipped: '已跳过',
  failed: '失败',
  pending: '等待中',
  running: '处理中',
}

const pageSize = 25

function formatPercent(rate) {
  if (rate == null || Number.isNaN(rate)) return '0%'
  return `${Math.round(rate * 1000) / 10}%`
}

function formatBytes(bytes) {
  if (bytes == null) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function MiniPager({ page, total, onChange }) {
  const pages = Math.max(1, Math.ceil(total / pageSize))
  if (pages <= 1) return null
  return (
    <div className="pager caption-pager">
      <button className="button secondary" type="button" disabled={page <= 0} onClick={() => onChange(page - 1)}>
        <ChevronLeft size={15} aria-hidden="true" />上一页
      </button>
      <span>第 {page + 1} / {pages} 页（共 {digits.format(total)} 条）</span>
      <button className="button secondary" type="button" disabled={page >= pages - 1} onClick={() => onChange(page + 1)}>
        下一页<ChevronRight size={15} aria-hidden="true" />
      </button>
    </div>
  )
}

function ImageLightbox({ image, onClose }) {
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

function OverviewTab({ task, onPreview }) {
  const params = task.params || {}
  const snapshot = params.snapshot || {}
  const references = params.references || []
  const refSnaps = snapshot.references || []
  const summary = task.summary || {}
  const totalImages = summary.images_total ?? 0
  const doneImages = (summary.succeeded ?? 0) + (summary.skipped ?? 0) + (summary.failed ?? 0)
  const progressPct = totalImages > 0 ? Math.min(100, Math.round((doneImages / totalImages) * 100)) : 0
  const lowCacheWarning = (summary.calls_total ?? 0) > 1 && (summary.input_tokens ?? 0) > 0 && (summary.cached_tokens ?? 0) === 0

  return (
    <div className="caption-overview">
      {summary.error && <Notice>{summary.error}</Notice>}

      <section className="caption-token-grid" aria-label="Token 与缓存汇总">
        <div className="caption-metric">
          <span>标注进度</span>
          <strong>{digits.format(doneImages)} / {digits.format(totalImages)}</strong>
          <small>
            成功 {digits.format(summary.succeeded ?? 0)} · 跳过 {digits.format(summary.skipped ?? 0)} · 失败 {digits.format(summary.failed ?? 0)}
            {(summary.deleted ?? 0) > 0 ? ` · 已软删 ${digits.format(summary.deleted)}` : ''}
          </small>
          <div className="progress-bar" aria-hidden="true"><span style={{ width: `${progressPct}%` }} /></div>
        </div>
        <div className="caption-metric">
          <span>总输入 Token</span>
          <strong>{digits.format(summary.input_tokens ?? 0)}</strong>
          <small>总调用 {digits.format(summary.calls_total ?? 0)} 次</small>
        </div>
        <div className="caption-metric highlight">
          <span>缓存命中</span>
          <strong>{digits.format(summary.cached_tokens ?? 0)}</strong>
          <small>命中率 {formatPercent(summary.cache_hit_rate)}{(summary.cache_write_tokens ?? 0) > 0 ? ` · 写入 ${digits.format(summary.cache_write_tokens)}` : ''}</small>
        </div>
        <div className="caption-metric">
          <span>总输出 Token</span>
          <strong>{digits.format(summary.output_tokens ?? 0)}</strong>
          <small>{(summary.reasoning_tokens ?? 0) > 0 ? `思考 ${digits.format(summary.reasoning_tokens)}` : `总计 ${digits.format(summary.total_tokens ?? 0)}`}</small>
        </div>
      </section>

      {lowCacheWarning && (
        <p className="caption-hint">
          提示：本次任务缓存命中为 0，可能是系统提示词与参考图的总前缀未达到模型最小缓存长度，或当前供应商未开启前缀缓存。
        </p>
      )}

      <dl className="details-list">
        <dt>状态</dt><dd><Status status={task.deletion_pending ? 'deletion_pending' : task.status} /></dd>
        <dt>任务 ID</dt><dd><code>{task.id}</code></dd>
        <dt>标注目录</dt><dd><code>{task.input_dir}</code></dd>
        <dt>提示词模板</dt><dd>{snapshot.template_name || `#${params.template_id}`}</dd>
        <dt>注入位置</dt><dd>{snapshot.prompt_role === 'user' ? 'User 提示词（随图片发送）' : '系统提示词（System）'}</dd>
        <dt>单任务并发</dt><dd>{params.concurrency ?? 4} 个并发请求</dd>
        <dt>覆盖模式</dt><dd>{params.overwrite ? '覆盖已有 caption' : '跳过已有 caption'}</dd>
        <dt>创建时间</dt><dd>{formatDate(task.created_at)}</dd>
        <dt>开始时间</dt><dd>{formatDate(task.started_at)}</dd>
        <dt>结束时间</dt><dd>{formatDate(task.finished_at)}</dd>
      </dl>

      <section className="caption-section">
        <h3>参考图快照（{references.length} 张）</h3>
        {references.length > 0 ? (
          <div className="ref-snapshot-grid">
            {references.map((ref, idx) => {
              const snap = refSnaps[idx]
              const url = `/api/tasks/${encodeURIComponent(task.id)}/references/${idx + 1}`
              return (
                <div className="ref-snapshot-card" key={idx}>
                  <button
                    className="ref-snapshot-thumb"
                    type="button"
                    onClick={() => onPreview({ title: `参考图 ${idx + 1}`, url, subtitle: ref.description || ref.source })}
                  >
                    <img src={url} alt={`参考图 ${idx + 1}`} loading="lazy" />
                  </button>
                  <div className="ref-snapshot-info">
                    <strong>参考图 {idx + 1}</strong>
                    {ref.description && <p>{ref.description}</p>}
                    <code title={ref.source}>{ref.source}</code>
                    {snap && <span className="muted">{formatBytes(snap.bytes)} · {snap.sha256.slice(0, 12)}</span>}
                  </div>
                </div>
              )
            })}
          </div>
        ) : <p className="muted">本次任务未使用参考图。</p>}
      </section>

      {snapshot.system_prompt && (
        <section className="caption-section">
          <h3>{snapshot.prompt_role === 'user' ? 'User 提示词快照' : '系统提示词快照'}</h3>
          <pre className="prompt-preview caption-prompt-snapshot">{snapshot.system_prompt}</pre>
        </section>
      )}
    </div>
  )
}

function ItemsTab({ taskId, active, onPreview, onInspectCalls }) {
  const [statusFilter, setStatusFilter] = useState('all')
  const [page, setPage] = useState(0)
  const [reloadTick, setReloadTick] = useState(0)
  const [data, setData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    const query = new URLSearchParams({
      offset: String(page * pageSize),
      limit: String(pageSize),
    })
    if (statusFilter !== 'all') query.set('status', statusFilter)
    request(`${taskPath(taskId)}/caption-items?${query}`, { signal: controller.signal })
      .then((res) => {
        if (!controller.signal.aborted) {
          setData(res)
          setError('')
        }
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setError(describeError(failure, '无法读取标注项。'))
      })
    return () => controller.abort()
  }, [taskId, statusFilter, page, reloadTick])

  function changeStatus(next) {
    setStatusFilter(next)
    setPage(0)
  }

  return (
    <div className="caption-tab-pane">
      <div className="caption-tab-bar">
        <div className="filter-bar" role="group" aria-label="标注项状态筛选">
          {Object.entries(itemStatusLabels).map(([value, label]) => (
            <button key={value} type="button" className="filter" aria-pressed={statusFilter === value} onClick={() => changeStatus(value)}>
              {label}
            </button>
          ))}
        </div>
        <button className="icon-button" type="button" onClick={() => setReloadTick((n) => n + 1)} title="刷新列表" aria-label="刷新标注项">
          <RefreshCw size={16} className={active ? '' : undefined} aria-hidden="true" />
        </button>
      </div>
      {error && <Notice>{error}</Notice>}
      {!data && !error && <p className="inline-loading"><LoaderCircle size={17} className="spin" aria-hidden="true" />正在读取标注项…</p>}
      {data && (
        data.items.length ? (
          <>
            <div className="table-scroll">
              <table className="task-table caption-detail-table">
                <thead>
                  <tr>
                    <th>图片</th>
                    <th>状态</th>
                    <th>尝试</th>
                    <th>标注内容 / 错误</th>
                    <th>操作</th>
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
                            onClick={() => onPreview({ title: item.rel_path, url: item.image_url, subtitle: item.caption || item.last_error })}
                          >
                            <img src={item.image_url} alt={item.rel_path} loading="lazy" />
                          </button>
                          <code className="caption-rel-path" title={item.path}>{item.rel_path}</code>
                        </div>
                      </td>
                      <td>
                        <span className={`status status-${item.status === 'skipped' ? 'pending' : item.status}`}>
                          <i />{itemStatusLabels[item.status] || item.status}
                        </span>
                      </td>
                      <td>{item.attempts}</td>
                      <td className="caption-text-cell">
                        {item.caption ? (
                          <div className="caption-excerpt" title={item.caption}>{item.caption}</div>
                        ) : item.last_error ? (
                          <span className="caption-error-text">{item.last_error}</span>
                        ) : '—'}
                      </td>
                      <td>
                        <button
                          className="button secondary row-retry"
                          type="button"
                          onClick={() => onInspectCalls({ id: item.id, relPath: item.rel_path })}
                        >
                          调用记录
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <MiniPager page={page} total={data.total} onChange={setPage} />
          </>
        ) : <p className="muted caption-empty">当前筛选条件下没有标注项。</p>
      )}
    </div>
  )
}

function CallsTab({ taskId, itemFilter, onClearItemFilter }) {
  const [page, setPage] = useState(0)
  const [reloadTick, setReloadTick] = useState(0)
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const filterItemId = itemFilter?.id ?? null

  useEffect(() => {
    const controller = new AbortController()
    const query = new URLSearchParams({
      offset: String(page * pageSize),
      limit: String(pageSize),
    })
    if (filterItemId != null) query.set('item_id', String(filterItemId))
    request(`${taskPath(taskId)}/llm-calls?${query}`, { signal: controller.signal })
      .then((res) => {
        if (!controller.signal.aborted) {
          setData(res)
          setError('')
        }
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setError(describeError(failure, '无法读取调用记录。'))
      })
    return () => controller.abort()
  }, [taskId, filterItemId, page, reloadTick])

  return (
    <div className="caption-tab-pane">
      <div className="caption-tab-bar">
        <div className="caption-filter-meta">
          {itemFilter ? (
            <span className="caption-filter-chip">
              <span>仅看图片：{itemFilter.relPath}</span>
              <button type="button" className="icon-button" aria-label="清除图片筛选" onClick={() => { setPage(0); onClearItemFilter() }}>
                <X size={14} aria-hidden="true" />
              </button>
            </span>
          ) : (
            <span className="muted">按调用时间倒序展示每次模型请求（含重试）</span>
          )}
        </div>
        <button className="icon-button" type="button" onClick={() => setReloadTick((n) => n + 1)} title="刷新调用记录" aria-label="刷新调用记录">
          <RefreshCw size={16} aria-hidden="true" />
        </button>
      </div>
      {error && <Notice>{error}</Notice>}
      {!data && !error && <p className="inline-loading"><LoaderCircle size={17} className="spin" aria-hidden="true" />正在读取调用记录…</p>}
      {data && (
        data.items.length ? (
          <>
            <div className="table-scroll">
              <table className="task-table caption-detail-table">
                <thead>
                  <tr>
                    <th>时间</th>
                    <th>图片</th>
                    <th>模型</th>
                    <th>尝试</th>
                    <th>状态</th>
                    <th>输入 / 缓存 / 输出</th>
                    <th>耗时</th>
                    <th>结果 / 错误</th>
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
                        <strong className={call.cached_tokens > 0 ? 'cache-hit-num' : ''}>
                          {call.cached_tokens != null ? digits.format(call.cached_tokens) : '—'}
                        </strong>
                        {' / '}
                        <span>{call.output_tokens != null ? digits.format(call.output_tokens) : '—'}</span>
                        {call.cache_write_tokens > 0 && <small className="muted"> (写 {digits.format(call.cache_write_tokens)})</small>}
                      </td>
                      <td>{call.latency_ms != null ? `${digits.format(call.latency_ms)} ms` : '—'}</td>
                      <td className="caption-text-cell">
                        {call.caption ? (
                          <div className="caption-excerpt" title={call.caption}>{call.caption}</div>
                        ) : call.error ? (
                          <span className="caption-error-text">{call.error}</span>
                        ) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <MiniPager page={page} total={data.total} onChange={setPage} />
          </>
        ) : <p className="muted caption-empty">暂无模型调用记录。</p>
      )}
    </div>
  )
}

export default function CaptionDetails({ task, onClose, onRetry, onDelete, retrying, canRetry, feedback, RetryButton, RetryFeedback }) {
  const [tab, setTab] = useState('overview')
  const [preview, setPreview] = useState(null)
  const [callItemFilter, setCallItemFilter] = useState(null)
  const isActive = task.status === 'pending' || task.status === 'running'

  function inspectItemCalls(item) {
    setCallItemFilter(item)
    setTab('calls')
  }

  return (
    <>
      <Dialog title="标注任务详情" titleIcon={Sparkles} className="caption-details-dialog" onClose={onClose}>
        <div className="caption-details-tabs" role="tablist" aria-label="标注任务详情标签">
          <button type="button" role="tab" aria-selected={tab === 'overview'} className="filter" aria-pressed={tab === 'overview'} onClick={() => setTab('overview')}>
            <FileText size={15} aria-hidden="true" />概览与快照
          </button>
          <button type="button" role="tab" aria-selected={tab === 'items'} className="filter" aria-pressed={tab === 'items'} onClick={() => setTab('items')}>
            <ImageIcon size={15} aria-hidden="true" />标注项 ({digits.format(task.summary?.images_total ?? 0)})
          </button>
          <button type="button" role="tab" aria-selected={tab === 'calls'} className="filter" aria-pressed={tab === 'calls'} onClick={() => setTab('calls')}>
            <Sparkles size={15} aria-hidden="true" />调用记录 ({digits.format(task.summary?.calls_total ?? 0)})
          </button>
          <div className="caption-details-jumps">
            <a className="text-link" href={`#/captions/${encodeURIComponent(task.id)}`} onClick={onClose}>
              标注文件阅览
            </a>
            <a className="text-link" href={`#/calls/${encodeURIComponent(task.id)}`} onClick={onClose}>
              打开请求明细页
            </a>
          </div>
        </div>
        <div className="dialog-body caption-details-body">
          {feedback && <RetryFeedback feedback={feedback} />}
          {tab === 'overview' && <OverviewTab task={task} onPreview={setPreview} />}
          {tab === 'items' && (
            <ItemsTab
              taskId={task.id}
              active={isActive}
              onPreview={setPreview}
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
        <div className="dialog-actions">
          <button className="button secondary" type="button" onClick={onClose}>关闭详情</button>
          {canRetry && <RetryButton busy={retrying} className="primary" onClick={onRetry} />}
          <button className="button danger-button" type="button" disabled={task.status === 'running' || retrying} onClick={onDelete}>
            <Trash2 size={16} aria-hidden="true" />删除任务
          </button>
        </div>
      </Dialog>
      {preview && <ImageLightbox image={preview} onClose={() => setPreview(null)} />}
    </>
  )
}
