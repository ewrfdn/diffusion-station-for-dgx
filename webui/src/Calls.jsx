import { useEffect, useState } from 'react'
import { Activity, ArrowRight, ChevronLeft, ChevronRight, Coins, Cpu, Database, Flame, Layers, LoaderCircle, RefreshCw, Sparkles, Zap } from 'lucide-react'
import { describeError, request } from './api.js'
import { basename, digits, formatDate, Notice, StatePanel, Status } from './components.jsx'

const pageSize = 50

const statusFilters = [
  { value: 'all', label: '全部状态' },
  { value: 'succeeded', label: '仅成功' },
  { value: 'failed', label: '仅失败' },
]

function formatRate(numerator, denominator) {
  if (!denominator || denominator <= 0 || numerator == null) return '0%'
  return `${Math.round((numerator / denominator) * 1000) / 10}%`
}

function formatPercent(rate) {
  if (rate == null || Number.isNaN(rate)) return '0%'
  return `${Math.round(rate * 1000) / 10}%`
}

function callUncachedInput(call) {
  if (call.input_tokens == null) return null
  return Math.max(0, call.input_tokens - (call.cached_tokens || 0) - (call.cache_write_tokens || 0))
}

function callTotalTokens(call) {
  if (call.total_tokens != null) return call.total_tokens
  if (call.input_tokens == null && call.output_tokens == null) return null
  return (call.input_tokens || 0) + (call.output_tokens || 0)
}

function TokenMetricCards({ summary }) {
  const hitPct = Math.min(100, Math.round((summary.cache_hit_rate || 0) * 1000) / 10)
  const avgPerCall = summary.calls_succeeded > 0 ? Math.round(summary.total_tokens / summary.calls_succeeded) : 0

  return (
    <section className="calls-summary-grid" aria-label="Token 消耗与缓存统计">
      <div className="token-card">
        <div className="token-card-head">
          <span>总 Token 消耗</span>
          <span className="token-icon fern"><Coins size={16} aria-hidden="true" /></span>
        </div>
        <strong>{digits.format(summary.total_tokens)}</strong>
        <small>
          共 {digits.format(summary.calls_total)} 次调用（成功 {digits.format(summary.calls_succeeded)} / 失败 {digits.format(summary.calls_failed)}）
          {avgPerCall > 0 ? ` · 单次均耗 ${digits.format(avgPerCall)}` : ''}
        </small>
      </div>

      <div className="token-card highlight">
        <div className="token-card-head">
          <span>总缓存命中率</span>
          <span className="token-icon fern"><Zap size={16} aria-hidden="true" /></span>
        </div>
        <strong>{formatPercent(summary.cache_hit_rate)}</strong>
        <small>
          命中 {digits.format(summary.cached_tokens)} / 输入 {digits.format(summary.input_tokens)}
          {summary.avg_latency_ms != null ? ` · 平均耗时 ${digits.format(summary.avg_latency_ms)} ms` : ''}
        </small>
        <div className="progress-bar" aria-hidden="true"><span style={{ width: `${hitPct}%` }} /></div>
      </div>

      <div className="token-card">
        <div className="token-card-head">
          <span>输入 Token（合计）</span>
          <span className="token-icon amber"><Layers size={16} aria-hidden="true" /></span>
        </div>
        <strong>{digits.format(summary.input_tokens)}</strong>
        <small>占总消耗 {formatRate(summary.input_tokens, summary.total_tokens)}（未命中 + 命中 + 写入）</small>
      </div>

      <div className="token-card">
        <div className="token-card-head">
          <span>未命中输入 Token</span>
          <span className="token-icon rose"><Flame size={16} aria-hidden="true" /></span>
        </div>
        <strong>{digits.format(summary.uncached_input_tokens)}</strong>
        <small>占总输入 {formatRate(summary.uncached_input_tokens, summary.input_tokens)}</small>
      </div>

      <div className="token-card">
        <div className="token-card-head">
          <span>缓存命中 Token</span>
          <span className="token-icon green"><Database size={16} aria-hidden="true" /></span>
        </div>
        <strong>{digits.format(summary.cached_tokens)}</strong>
        <small>缓存读取 · 占总输入 {formatRate(summary.cached_tokens, summary.input_tokens)}</small>
      </div>

      <div className="token-card">
        <div className="token-card-head">
          <span>缓存写入 Token</span>
          <span className="token-icon amber"><Database size={16} aria-hidden="true" /></span>
        </div>
        <strong>{digits.format(summary.cache_write_tokens)}</strong>
        <small>缓存创建 · 占总输入 {formatRate(summary.cache_write_tokens, summary.input_tokens)}</small>
      </div>

      <div className="token-card">
        <div className="token-card-head">
          <span>输出 Token</span>
          <span className="token-icon green"><Sparkles size={16} aria-hidden="true" /></span>
        </div>
        <strong>{digits.format(summary.output_tokens)}</strong>
        <small>占总消耗 {formatRate(summary.output_tokens, summary.total_tokens)}</small>
      </div>

      <div className="token-card">
        <div className="token-card-head">
          <span>思考 / 推理 Token</span>
          <span className="token-icon fern"><Cpu size={16} aria-hidden="true" /></span>
        </div>
        <strong>{digits.format(summary.reasoning_tokens)}</strong>
        <small>占总消耗 {formatRate(summary.reasoning_tokens, summary.total_tokens)}</small>
      </div>
    </section>
  )
}

function TaskRollupTable({ tasks, summary, onSelectTask }) {
  if (!tasks.length) return null
  return (
    <section className="panel" aria-label="按任务 Token 汇总">
      <div className="panel-heading">
        <div>
          <h2 className="section-title">按任务 Token 汇总</h2>
          <p className="muted section-subtitle">按标注任务分别累计各类型 Token 消耗与缓存命中率，点击可筛选下方调用明细。</p>
        </div>
      </div>
      <div className="table-scroll">
        <table className="task-table calls-table">
          <thead>
            <tr>
              <th>标注任务</th>
              <th>状态</th>
              <th>调用次数</th>
              <th className="num-col">总 Token</th>
              <th className="num-col">输入合计</th>
              <th className="num-col">未命中输入</th>
              <th className="num-col">缓存命中</th>
              <th className="num-col">缓存命中率</th>
              <th className="num-col">缓存写入</th>
              <th className="num-col">输出 Token</th>
              <th className="num-col">思考 Token</th>
              <th><span className="sr-only">筛选</span></th>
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
                    {task.calls_failed > 0 && <small className="calls-fail-note"> ({task.calls_failed} 失败)</small>}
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
                      明细<ArrowRight size={14} aria-hidden="true" />
                    </button>
                  </td>
                </tr>
              )
            })}
          </tbody>
          <tfoot>
            <tr className="calls-total-row">
              <th scope="row" colSpan={2}>全部任务合计（{digits.format(tasks.length)} 个）</th>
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

export default function Calls({ routeId }) {
  const selectedTaskId = routeId || ''
  const [statusFilter, setStatusFilter] = useState('all')
  const [page, setPage] = useState(0)
  const [reloadTick, setReloadTick] = useState(0)
  const [data, setData] = useState(null)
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

    request(`/llm-calls?${query}`, { signal: controller.signal })
      .then((result) => {
        if (!controller.signal.aborted) {
          setData(result)
          setError('')
        }
      })
      .catch((failure) => {
        if (!controller.signal.aborted) {
          setError(describeError(failure, '无法读取请求明细，请重试。'))
        }
      })
    return () => controller.abort()
  }, [selectedTaskId, statusFilter, page, reloadTick])

  function selectTask(taskId) {
    const nextHash = taskId ? `#/calls/${encodeURIComponent(taskId)}` : '#/calls'
    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash
    }
    setPage(0)
  }

  function changeStatus(nextStatus) {
    setStatusFilter(nextStatus)
    setPage(0)
  }

  const tasks = data?.tasks || []
  const selectedTask = tasks.find((t) => t.task_id === selectedTaskId)
  const pages = data ? Math.max(1, Math.ceil(data.total / pageSize)) : 1

  return (
    <>
      <header className="page-heading">
        <div>
          <h1>请求明细</h1>
          <p>按标注任务查看每次模型调用记录，分类型累计 Token 消耗与缓存命中率。</p>
        </div>
        <div className="calls-header-controls">
          <label className="calls-task-select">
            <span className="sr-only">按任务筛选</span>
            <select
              value={selectedTaskId}
              disabled={!data}
              onChange={(event) => selectTask(event.target.value)}
            >
              <option value="">全部标注任务（{digits.format(tasks.length)} 个）</option>
              {tasks.map((task) => (
                <option key={task.task_id} value={task.task_id}>
                  {basename(task.input_dir)}{task.template_name ? ` · ${task.template_name}` : ''} ({digits.format(task.calls_total)} 次)
                </option>
              ))}
            </select>
          </label>
          <button
            className="button secondary"
            type="button"
            onClick={() => setReloadTick((n) => n + 1)}
            aria-label="刷新请求明细"
          >
            <RefreshCw size={16} aria-hidden="true" />刷新
          </button>
        </div>
      </header>

      {error && (
        <div className="gallery-error panel">
          <Notice>{error}</Notice>
          <button className="button secondary" type="button" onClick={() => setReloadTick((n) => n + 1)}>重试</button>
        </div>
      )}

      {!data && !error && (
        <p className="inline-loading" role="status">
          <LoaderCircle size={18} className="spin" aria-hidden="true" />正在读取请求明细与 Token 统计…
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
                查看全部任务
              </button>
            </div>
          )}

          <TokenMetricCards summary={data.summary} />

          {!selectedTaskId && statusFilter === 'all' && (
            <TaskRollupTable tasks={tasks} summary={data.summary} onSelectTask={selectTask} />
          )}

          <section className="panel" aria-label="模型请求明细列表">
            <div className="panel-heading">
              <div className="calls-table-heading">
                <h2 className="section-title">
                  调用明细
                  <span className="muted section-count">（共 {digits.format(data.total)} 条）</span>
                </h2>
              </div>
              <div className="filter-bar" role="group" aria-label="调用状态筛选">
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
                        <th>调用时间</th>
                        {!selectedTaskId && <th>所属任务</th>}
                        <th>图片</th>
                        <th>模型 / 尝试</th>
                        <th>状态</th>
                        <th className="num-col">总 Token</th>
                        <th className="num-col">输入合计</th>
                        <th className="num-col">未命中输入</th>
                        <th className="num-col">缓存命中</th>
                        <th className="num-col">缓存写入</th>
                        <th className="num-col">输出 Token</th>
                        <th className="num-col">思考 Token</th>
                        <th className="num-col">耗时</th>
                        <th>结果 / 错误</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.items.map((call) => {
                        const uncached = callUncachedInput(call)
                        const total = callTotalTokens(call)
                        const hitRate = call.input_tokens > 0 && call.cached_tokens != null
                          ? formatRate(call.cached_tokens, call.input_tokens)
                          : null
                        return (
                          <tr key={call.id}>
                            <td><time dateTime={call.started_at}>{formatDate(call.started_at)}</time></td>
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
                                {call.item_rel_path || `#${call.item_id ?? '—'}`}
                              </code>
                            </td>
                            <td>
                              <code>{call.model_key}</code>
                              <span className="call-http-code">#{call.attempt}</span>
                            </td>
                            <td>
                              <Status status={call.status} />
                              {call.http_status != null && <span className="call-http-code">{call.http_status}</span>}
                            </td>
                            <td className="num-col"><strong>{total != null ? digits.format(total) : '—'}</strong></td>
                            <td className="num-col">{call.input_tokens != null ? digits.format(call.input_tokens) : '—'}</td>
                            <td className="num-col">{uncached != null ? digits.format(uncached) : '—'}</td>
                            <td className="num-col">
                              <strong className={call.cached_tokens > 0 ? 'cache-hit-num' : ''}>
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
                                <span className="caption-error-text">{call.error}</span>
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
                      <ChevronLeft size={15} aria-hidden="true" />上一页
                    </button>
                    <span>第 {page + 1} / {pages} 页（共 {digits.format(data.total)} 条）</span>
                    <button className="button secondary" type="button" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>
                      下一页<ChevronRight size={15} aria-hidden="true" />
                    </button>
                  </div>
                )}
              </>
            ) : (
              <StatePanel
                icon={Activity}
                title="暂无调用记录"
                description={selectedTaskId ? '当前筛选的任务还没有模型调用记录。' : '创建并运行图片标注任务后，这里会展示每次请求的 Token 消耗与缓存命中明细。'}
              />
            )}
          </section>
        </>
      )}
    </>
  )
}
