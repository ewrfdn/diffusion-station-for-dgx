import { serviceError, t } from './i18n'
import PageHeading from './PageHeading'
import { useEffect, useState } from 'react'
import { Activity, ArrowRight, ChevronLeft, ChevronRight, Coins, Cpu, Database, Flame, Layers, LoaderCircle, RefreshCw, Sparkles, Zap } from 'lucide-react'
import { describeError, request } from './api'
import { basename, digits, formatDate, Notice, StatePanel, Status } from './components'
import type { LlmCallRecord, TaskStatus } from './tasks.types'

interface TokenSummary {
  calls_total: number
  calls_succeeded: number
  calls_failed: number
  input_tokens: number
  uncached_input_tokens: number
  cached_tokens: number
  cache_write_tokens: number
  output_tokens: number
  reasoning_tokens: number
  total_tokens: number
  cache_hit_rate: number
  avg_latency_ms: number | null
}

interface TaskTokenSummary extends TokenSummary {
  task_id: string
  input_dir: string
  template_name: string
  task_status: TaskStatus | 'cancelled'
  created_at: string
}

interface CallExplorer {
  summary: TokenSummary
  tasks: TaskTokenSummary[]
  items: LlmCallRecord[]
  total: number
}

type StatusFilter = 'all' | LlmCallRecord['status']

const pageSize = 50

const statusFilters: { value: StatusFilter; label: string }[] = [
  { value: 'all', get label() { return t('全部状态') } },
  { value: 'succeeded', get label() { return t('仅成功') } },
  { value: 'failed', get label() { return t('仅失败') } },
]

function formatRate(numerator: number, denominator: number) {
  return denominator > 0 ? formatPercent(numerator / denominator) : '0%'
}

function formatPercent(rate: number) {
  if (rate == null || Number.isNaN(rate)) return '0%'
  return `${Math.round(rate * 1000) / 10}%`
}

function callUncachedInput(call: LlmCallRecord) {
  if (call.input_tokens == null) return null
  return Math.max(0, call.input_tokens - (call.cached_tokens || 0) - (call.cache_write_tokens || 0))
}

function callTotalTokens(call: LlmCallRecord) {
  if (call.total_tokens != null) return call.total_tokens
  if (call.input_tokens == null && call.output_tokens == null) return null
  return (call.input_tokens || 0) + (call.output_tokens || 0)
}

const tokenMetrics = [
  { key: 'input_tokens', get label() { return t('输入 Token') }, tone: 'amber', icon: Layers, base: 'total_tokens' },
  { key: 'uncached_input_tokens', get label() { return t('未命中输入') }, tone: 'rose', icon: Flame, base: 'input_tokens' },
  { key: 'cached_tokens', get label() { return t('缓存命中') }, tone: 'green', icon: Database, base: 'input_tokens' },
  { key: 'cache_write_tokens', get label() { return t('缓存写入') }, tone: 'amber', icon: Database, base: 'input_tokens' },
  { key: 'output_tokens', get label() { return t('输出 Token') }, tone: 'green', icon: Sparkles, base: 'total_tokens' },
  { key: 'reasoning_tokens', get label() { return t('推理 Token') }, tone: 'fern', icon: Cpu, base: 'total_tokens' },
] as const

function TokenMetricCards({ summary }: { summary: TokenSummary }) {
  const hitPct = Math.min(100, Math.round((summary.cache_hit_rate || 0) * 1000) / 10)
  const avgPerCall = summary.calls_succeeded > 0 ? Math.round(summary.total_tokens / summary.calls_succeeded) : 0

  return (
    <section className="calls-summary-grid" aria-label={t('Token 消耗与缓存统计')}>
      <div className="token-card">
        <div className="token-card-head">
          <span>{t('总 Token 消耗')}</span>
          <span className="token-icon fern"><Coins size={16} aria-hidden="true" /></span>
        </div>
        <strong>{digits.format(summary.total_tokens)}</strong>
        <small>
          {t('{0} 次 · 成功 {1} · 失败 {2}{3}', digits.format(summary.calls_total), digits.format(summary.calls_succeeded), digits.format(summary.calls_failed), avgPerCall > 0 ? t(' · 均耗 {0}', digits.format(avgPerCall)) : '')}
        </small>
      </div>

      <div className="token-card highlight">
        <div className="token-card-head">
          <span>{t('缓存命中率')}</span>
          <span className="token-icon fern"><Zap size={16} aria-hidden="true" /></span>
        </div>
        <strong>{formatPercent(summary.cache_hit_rate)}</strong>
        <small>
          {digits.format(summary.cached_tokens)} / {digits.format(summary.input_tokens)}
          {summary.avg_latency_ms != null ? t(' · 平均 {0} ms', digits.format(summary.avg_latency_ms)) : ''}
        </small>
        <div className="progress-bar" aria-hidden="true"><span style={{ width: `${hitPct}%` }} /></div>
      </div>

      {tokenMetrics.map(({ key, label, tone, icon: Icon, base }) => (
        <div key={key} className="token-card">
          <div className="token-card-head">
            <span>{label}</span>
            <span className={`token-icon ${tone}`}><Icon size={16} aria-hidden="true" /></span>
          </div>
          <strong>{digits.format(summary[key])}</strong>
          <small>{base === 'input_tokens' ? t('占总输入') : t('占总消耗')} {formatRate(summary[key], summary[base])}</small>
        </div>
      ))}
    </section>
  )
}

function TaskRollupTable({ tasks, summary, onSelectTask }: {
  tasks: TaskTokenSummary[]
  summary: TokenSummary
  onSelectTask: (id: string) => void
}) {
  if (!tasks.length) return null
  return (
    <section className="panel" aria-label={t('按任务 Token 汇总')}>
      <div className="panel-heading">
        <h2 className="section-title">{t('任务汇总')}</h2>
      </div>
      <div className="table-scroll">
        <table className="task-table calls-table">
          <thead>
            <tr>
              <th>{t('所属任务')}</th>
              <th>{t('状态')}</th>
              <th>{t('调用次数')}</th>
              <th className="num-col">{t('总 Token')}</th>
              <th className="num-col">{t('输入合计')}</th>
              <th className="num-col">{t('未命中输入')}</th>
              <th className="num-col">{t('缓存命中')}</th>
              <th className="num-col">{t('缓存命中率')}</th>
              <th className="num-col">{t('缓存写入')}</th>
              <th className="num-col">{t('输出 Token')}</th>
              <th className="num-col">{t('思考 Token')}</th>
              <th><span className="sr-only">{t('筛选')}</span></th>
            </tr>
          </thead>
          <tbody>
            {tasks.map((task) => {
              const hitPct = Math.min(100, Math.round((task.cache_hit_rate || 0) * 1000) / 10)
              return (
                <tr key={task.task_id}>
                  <td>
                    <button className="calls-task-btn" type="button" onClick={() => onSelectTask(task.task_id)}>
                      <strong title={task.input_dir}>{basename(task.input_dir)}</strong>
                      <span>{task.template_name ? `${task.template_name} · ` : ''}{formatDate(task.created_at)}</span>
                    </button>
                  </td>
                  <td><Status status={task.task_status} /></td>
                  <td className="num-col">
                    {digits.format(task.calls_total)}
                    {task.calls_failed > 0 && <small className="calls-fail-note">{t(' ({0} 失败)', task.calls_failed)}</small>}
                  </td>
                  <td className="num-col"><strong>{digits.format(task.total_tokens)}</strong></td>
                  <td className="num-col">{digits.format(task.input_tokens)}</td>
                  <td className="num-col">{digits.format(task.uncached_input_tokens)}</td>
                  <td className="num-col"><strong className={task.cached_tokens > 0 ? 'cache-hit-num' : ''}>{digits.format(task.cached_tokens)}</strong></td>
                  <td className="num-col">
                    <div className="rate-cell">
                      <span className={task.cached_tokens > 0 ? 'cache-hit-num' : ''}>{formatPercent(task.cache_hit_rate)}</span>
                      <div className="progress-bar mini-bar" aria-hidden="true"><span style={{ width: `${hitPct}%` }} /></div>
                    </div>
                  </td>
                  <td className="num-col">{digits.format(task.cache_write_tokens)}</td>
                  <td className="num-col">{digits.format(task.output_tokens)}</td>
                  <td className="num-col">{digits.format(task.reasoning_tokens)}</td>
                  <td>
                    <button className="text-link button-reset" type="button" onClick={() => onSelectTask(task.task_id)}>
                      {t('明细')}<ArrowRight size={14} aria-hidden="true" />
                    </button>
                  </td>
                </tr>
              )
            })}
          </tbody>
          <tfoot>
            <tr className="calls-total-row">
              <th scope="row" colSpan={2}>{t('全部任务合计（{0} 个）', digits.format(tasks.length))}</th>
              <td className="num-col">{digits.format(summary.calls_total)}</td>
              <td className="num-col"><strong>{digits.format(summary.total_tokens)}</strong></td>
              <td className="num-col">{digits.format(summary.input_tokens)}</td>
              <td className="num-col">{digits.format(summary.uncached_input_tokens)}</td>
              <td className="num-col"><strong className={summary.cached_tokens > 0 ? 'cache-hit-num' : ''}>{digits.format(summary.cached_tokens)}</strong></td>
              <td className="num-col"><strong className={summary.cached_tokens > 0 ? 'cache-hit-num' : ''}>{formatPercent(summary.cache_hit_rate)}</strong></td>
              <td className="num-col">{digits.format(summary.cache_write_tokens)}</td>
              <td className="num-col">{digits.format(summary.output_tokens)}</td>
              <td className="num-col">{digits.format(summary.reasoning_tokens)}</td>
              <td />
            </tr>
          </tfoot>
        </table>
      </div>
    </section>
  )
}

export default function Calls({ routeId }: { routeId: string | null }) {
  const selectedTaskId = routeId || ''
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all')
  const [page, setPage] = useState(0)
  const [reloadTick, setReloadTick] = useState(0)
  const [data, setData] = useState<CallExplorer | null>(null)
  const [error, setError] = useState('')
  const [prevRouteId, setPrevRouteId] = useState(routeId)

  if (routeId !== prevRouteId) {
    setPrevRouteId(routeId)
    setPage(0)
  }

  useEffect(() => {
    const controller = new AbortController()
    const query = new URLSearchParams({
      offset: String(page * pageSize),
      limit: String(pageSize),
    })
    if (selectedTaskId) query.set('task_id', selectedTaskId)
    if (statusFilter !== 'all') query.set('status', statusFilter)

    request<CallExplorer>(`/llm-calls?${query}`, { signal: controller.signal })
      .then((result) => {
        if (!controller.signal.aborted) {
          setData(result)
          setError('')
        }
      })
      .catch((failure) => {
        if (!controller.signal.aborted) {
          setError(describeError(failure, t('无法读取请求明细，请重试。')))
        }
      })
    return () => controller.abort()
  }, [selectedTaskId, statusFilter, page, reloadTick])

  function selectTask(taskId: string) {
    const nextHash = taskId ? `#/calls/${encodeURIComponent(taskId)}` : '#/calls'
    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash
    }
    setPage(0)
  }

  function changeStatus(nextStatus: StatusFilter) {
    setStatusFilter(nextStatus)
    setPage(0)
  }

  const tasks = data?.tasks || []
  const selectedTask = tasks.find((t) => t.task_id === selectedTaskId)
  const pages = data ? Math.max(1, Math.ceil(data.total / pageSize)) : 1

  return (
    <>
      <PageHeading>
        <h1>{t('请求明细')}</h1>
        <div className="calls-header-controls">
          <label className="calls-task-select">
            <span className="sr-only">{t('按任务筛选')}</span>
            <select
              value={selectedTaskId}
              disabled={!data}
              onChange={(event) => selectTask(event.target.value)}
            >
              <option value="">{t('全部任务（{0} 个）', digits.format(tasks.length))}</option>
              {tasks.map((task) => (
                <option key={task.task_id} value={task.task_id}>
                  {t('{0}{1} ({2} 次)', basename(task.input_dir), task.template_name ? ` · ${task.template_name}` : '', digits.format(task.calls_total))}
                </option>
              ))}
            </select>
          </label>
          <button
            className="button secondary"
            type="button"
            onClick={() => setReloadTick((n) => n + 1)}
            aria-label={t('刷新请求明细')}
          >
            <RefreshCw size={16} aria-hidden="true" />{t('刷新')}
          </button>
        </div>
      </PageHeading>

      {error && (
        <div className="gallery-error panel">
          <Notice>{error}</Notice>
          <button className="button secondary" type="button" onClick={() => setReloadTick((n) => n + 1)}>{t('重试')}</button>
        </div>
      )}

      {!data && !error && (
        <p className="inline-loading" role="status">
          <LoaderCircle size={18} className="spin" aria-hidden="true" />{t('正在读取请求明细与 Token 统计…')}
        </p>
      )}

      {data && (
        <>
          {selectedTask && (
            <div className="panel calls-selected-banner">
              <div className="calls-selected-info">
                <Status status={selectedTask.task_status} />
                <div>
                  <strong>{basename(selectedTask.input_dir)}</strong>
                  <code title={selectedTask.input_dir}>{selectedTask.input_dir}</code>
                </div>
                {selectedTask.template_name && <span className="task-kind-pill">{selectedTask.template_name}</span>}
              </div>
              <button className="button secondary" type="button" onClick={() => selectTask('')}>
                {t('查看全部任务')}
              </button>
            </div>
          )}

          <TokenMetricCards summary={data.summary} />

          {!selectedTaskId && statusFilter === 'all' && (
            <TaskRollupTable tasks={tasks} summary={data.summary} onSelectTask={selectTask} />
          )}

          <section className="panel" aria-label={t('模型请求明细列表')}>
            <div className="panel-heading">
              <div className="calls-table-heading">
                <h2 className="section-title">
                  {t('调用明细')}
                  <span className="muted section-count">{t('（共 {0} 条）', digits.format(data.total))}</span>
                </h2>
              </div>
              <div className="filter-bar" role="group" aria-label={t('调用状态筛选')}>
                {statusFilters.map(({ value, label }) => (
                  <button
                    key={value}
                    type="button"
                    className="filter"
                    aria-pressed={statusFilter === value}
                    onClick={() => changeStatus(value)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {data.items.length > 0 ? (
              <>
                <div className="table-scroll">
                  <table className="task-table calls-table">
                    <thead>
                      <tr>
                        <th>{t('调用时间')}</th>
                        {!selectedTaskId && <th>{t('所属任务')}</th>}
                        <th>{t('图片 / 提示词条目')}</th>
                        <th>{t('模型 / 尝试')}</th>
                        <th>{t('状态')}</th>
                        <th className="num-col">{t('总 Token')}</th>
                        <th className="num-col">{t('输入合计')}</th>
                        <th className="num-col">{t('未命中输入')}</th>
                        <th className="num-col">{t('缓存命中')}</th>
                        <th className="num-col">{t('缓存写入')}</th>
                        <th className="num-col">{t('输出 Token')}</th>
                        <th className="num-col">{t('思考 Token')}</th>
                        <th className="num-col">{t('耗时')}</th>
                        <th>{t('结果 / 错误')}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.items.map((call) => {
                        const uncached = callUncachedInput(call)
                        const total = callTotalTokens(call)
                        const hitRate = call.input_tokens != null && call.input_tokens > 0 && call.cached_tokens != null
                          ? formatRate(call.cached_tokens, call.input_tokens)
                          : null
                        return (
                          <tr key={call.id}>
                            <td>
                              <time dateTime={call.started_at}>{formatDate(call.started_at)}</time>
                              <span className="call-http-code">{t('调用 #{0}', call.id)}</span>
                            </td>
                            {!selectedTaskId && (
                              <td>
                                <button
                                  className="calls-task-inline"
                                  type="button"
                                  title={call.task_input_dir || call.task_id}
                                  onClick={() => selectTask(call.task_id)}
                                >
                                  {call.task_input_dir ? basename(call.task_input_dir) : call.task_id.slice(0, 8)}
                                </button>
                              </td>
                            )}
                            <td>
                              <code className="caption-rel-path" title={call.item_rel_path || ''}>
                                {call.item_rel_path || (call.item_id == null ? '—' : `#${call.item_id}`)}
                              </code>
                            </td>
                            <td>
                              <code>{call.model_key}</code>
                              <span className="call-http-code">{t('第 {0} 次', call.attempt)}</span>
                            </td>
                            <td>
                              <Status status={call.status} />
                              {call.http_status != null && <span className="call-http-code">{call.http_status}</span>}
                            </td>
                            <td className="num-col"><strong>{total != null ? digits.format(total) : '—'}</strong></td>
                            <td className="num-col">{call.input_tokens != null ? digits.format(call.input_tokens) : '—'}</td>
                            <td className="num-col">{uncached != null ? digits.format(uncached) : '—'}</td>
                            <td className="num-col">
                              <strong className={(call.cached_tokens ?? 0) > 0 ? 'cache-hit-num' : ''}>
                                {call.cached_tokens != null ? digits.format(call.cached_tokens) : '—'}
                              </strong>
                              {hitRate && <small className="calls-rate-sub"> ({hitRate})</small>}
                            </td>
                            <td className="num-col">{call.cache_write_tokens != null ? digits.format(call.cache_write_tokens) : '—'}</td>
                            <td className="num-col">{call.output_tokens != null ? digits.format(call.output_tokens) : '—'}</td>
                            <td className="num-col">{call.reasoning_tokens != null ? digits.format(call.reasoning_tokens) : '—'}</td>
                            <td className="num-col">{call.latency_ms != null ? `${digits.format(call.latency_ms)} ms` : '—'}</td>
                            <td className="caption-text-cell">
                              {call.caption ? (
                                <div className="caption-excerpt" title={call.caption}>{call.caption}</div>
                              ) : call.error ? (
                                <span className="caption-error-text">{serviceError(call.error)}</span>
                              ) : '—'}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
                {pages > 1 && (
                  <div className="pager calls-pager">
                    <button className="button secondary" type="button" disabled={page <= 0} onClick={() => setPage(page - 1)}>
                      <ChevronLeft size={15} aria-hidden="true" />{t('上一页')}
                    </button>
                    <span>{t('第 {0} / {1} 页（共 {2} 条）', page + 1, pages, digits.format(data.total))}</span>
                    <button className="button secondary" type="button" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>
                      {t('下一页')}<ChevronRight size={15} aria-hidden="true" />
                    </button>
                  </div>
                )}
              </>
            ) : (
              <StatePanel icon={Activity} title={t('暂无调用记录')} />
            )}
          </section>
        </>
      )}
    </>
  )
}
