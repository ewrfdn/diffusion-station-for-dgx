import { t } from './i18n'
import { useEffect, useRef, useState, type SubmitEvent } from 'react'
import { Check, Copy, KeyRound, LoaderCircle, Plug, Plus, RefreshCw, Trash2 } from 'lucide-react'
import { describeError, request } from './api'
import { Dialog, formatDate, Notice, StatePanel } from './components'
import './mcp-keys.css'

interface McpKey {
  id: number
  name: string
  masked_key: string
  enabled: boolean
  source: 'managed' | 'env'
  created_at: string
  last_used_at: string | null
}

interface KeyList {
  items: McpKey[]
  public_origin: string
  local_endpoint: string
}

type KeyDialog =
  | { kind: 'create' }
  | { kind: 'delete'; item: McpKey }
  | { kind: 'secret'; name: string; token: string; manual: boolean }

const path = '/mcp-keys'

export function keyNameError(name: string, items: McpKey[]) {
  const trimmed = name.trim()
  if (!trimmed) return name ? t('密钥名称不能为空。') : ''
  if (Array.from(trimmed).length > 80) return t('密钥名称最多 80 个字符。')
  if (items.some(item => item.name.toLowerCase() === trimmed.toLowerCase())) return t('已有同名密钥，请更换名称。')
  return ''
}

export async function copyKeyText(token: string, field?: HTMLTextAreaElement | null) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(token)
      return true
    } catch {
      // Some browsers require a fresh user gesture after the reveal request.
    }
  }
  // Plain HTTP on a LAN may not have the Clipboard API. Remove temporary text immediately.
  const previous = document.activeElement
  const input = field ?? document.createElement('textarea')
  if (!field) {
    input.value = token
    input.readOnly = true
    input.style.cssText = 'position:fixed;left:-9999px;top:0'
    document.body.append(input)
  }
  try {
    input.focus({ preventScroll: true })
    input.select()
    return document.execCommand('copy')
  } catch {
    return false
  } finally {
    if (!field) {
      input.remove()
      if (previous instanceof HTMLElement) previous.focus({ preventScroll: true })
    }
  }
}

function SecretDialog({ name, token, manual, onClose }: Extract<KeyDialog, { kind: 'secret' }> & { onClose: () => void }) {
  const field = useRef<HTMLTextAreaElement>(null)
  const [status, setStatus] = useState<'ready' | 'copied' | 'manual'>(manual ? 'manual' : 'ready')
  useEffect(() => {
    if (status === 'manual') {
      field.current?.focus()
      field.current?.select()
    }
  }, [status])

  return (
    <Dialog title={manual ? t('手动复制密钥') : t('密钥已生成')} titleIcon={KeyRound} onClose={onClose}>
      <div className="dialog-body mcp-secret">
        <label className="field">
          {name}
          <textarea ref={field} aria-label={t('完整 MCP 密钥')} readOnly value={token} rows={3} spellCheck={false}
            autoComplete="off" onFocus={event => event.currentTarget.select()} />
        </label>
        <p className="field-help" role="status">
          {status === 'manual' ? t('浏览器未能自动复制，请选中密钥并手动复制。')
            : status === 'copied' ? t('密钥已复制。') : t('请将密钥保存在可信的 MCP 客户端中。')}
        </p>
      </div>
      <div className="dialog-actions">
        <button className="button secondary" type="button" onClick={onClose}>{t('关闭')}</button>
        <button className="button primary" type="button"
          onClick={async () => setStatus(await copyKeyText(token, field.current) ? 'copied' : 'manual')}>
          {status === 'copied' ? <Check size={16} /> : <Copy size={16} />}{t('复制密钥')}
        </button>
      </div>
    </Dialog>
  )
}

export function McpConnection({ public_origin, local_endpoint }: Pick<KeyList, 'public_origin' | 'local_endpoint'>) {
  return (
    <section className="panel mcp-connection" aria-label={t('MCP 连接信息')}>
      <div className="mcp-connection-title">
        <Plug size={18} aria-hidden="true" />
        <h2>{t('客户端连接')}</h2>
        <span>Streamable HTTP</span>
      </div>
      <div className="mcp-connection-fields">
        <span>{public_origin ? t('服务地址') : t('服务器本机地址')}</span>
        <code>{public_origin ? `${public_origin}/mcp` : local_endpoint}</code>
        <span>{t('请求头')}</span>
        <code>{t('Authorization: Bearer <密钥>')}</code>
      </div>
      <p className="field-help">
        {t('{0}连接后可调用 ', public_origin ? t('远程客户端请使用上述已配置的地址。')
          : t('仅供服务器本机或 SSH 端口转发使用。远程直连需配置 MCP_PUBLIC_ORIGIN。'))}<code>get_usage_doc()</code>{t(' 查看工具指南。')}
      </p>
    </section>
  )
}

interface KeyTableProps {
  items: McpKey[]
  busy: boolean
  onCopy: (item: McpKey) => void
  onToggle: (item: McpKey) => void
  onDelete: (item: McpKey) => void
}

export function KeyTable({ items, busy, onCopy, onToggle, onDelete }: KeyTableProps) {
  const enabled = items.filter(item => item.enabled).length
  return (
    <section className="panel mcp-key-panel">
      <header className="panel-heading">
        <h2>{t('访问密钥 ')}<span className="section-count muted">{t('已启用 {0} / {1}', enabled, items.length)}</span></h2>
        <span className="field-help">{t('每 30 秒自动刷新')}</span>
      </header>
      {!items.length ? (
        <StatePanel icon={KeyRound} title={t('暂无 MCP 密钥')} description={t('为每个客户端单独生成密钥，方便独立停用和追踪使用时间。')} />
      ) : (
        <table className="task-table mcp-key-table">
          <thead>
            <tr>
              <th>{t('名称')}</th><th>{t('密钥')}</th><th>{t('状态')}</th><th>{t('创建时间')}</th><th>{t('最后使用')}</th><th>{t('操作')}</th>
            </tr>
          </thead>
          <tbody>
            {items.map(item => (
              <tr key={item.id}>
                <td>
                  <strong>{item.name}</strong>
                  <div className="field-help">{item.source === 'env' ? t('环境变量') : t('工作台生成')}</div>
                </td>
                <td>
                  <div className="mcp-masked">
                    <code>{item.masked_key}</code>
                    <button className="icon-button" type="button" title={t('复制完整密钥')}
                      aria-label={t('复制密钥 {0}', item.name)} disabled={busy} onClick={() => onCopy(item)}>
                      <Copy size={16} aria-hidden="true" />
                    </button>
                  </div>
                </td>
                <td>
                  <span className={item.enabled ? 'status status-succeeded' : 'status'}>
                    <i />{item.enabled ? t('已启用') : t('已禁用')}
                  </span>
                </td>
                <td data-title={t('创建时间')}><time dateTime={item.created_at}>{formatDate(item.created_at)}</time></td>
                <td data-title={t('最后使用')}>
                  {item.last_used_at ? <time dateTime={item.last_used_at}>{formatDate(item.last_used_at)}</time> : t('暂无记录')}
                </td>
                <td>
                  <div className="row-actions">
                    <button className="button secondary row-retry" type="button" disabled={busy}
                      aria-label={t('{0}密钥 {1}', item.enabled ? t('禁用') : t('启用'), item.name)} onClick={() => onToggle(item)}>
                      {item.enabled ? t('禁用') : t('启用')}
                    </button>
                    <button className="icon-button danger-icon" type="button" disabled={busy} title={t('删除密钥')}
                      aria-label={t('删除密钥 {0}', item.name)} onClick={() => onDelete(item)}>
                      <Trash2 size={16} aria-hidden="true" />
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}

export default function McpKeys() {
  const [data, setData] = useState<KeyList>()
  const [attempt, setAttempt] = useState(0)
  const [refreshing, setRefreshing] = useState(true)
  const [loadError, setLoadError] = useState('')
  const [dialog, setDialog] = useState<KeyDialog | null>(null)
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [feedback, setFeedback] = useState('')
  const action = useRef<AbortController | null>(null)
  const trimmed = name.trim()
  const nameError = keyNameError(name, data?.items ?? [])

  useEffect(() => {
    if (busy) return
    const controller = new AbortController()
    const { signal } = controller
    let loading = false
    async function load() {
      if (loading) return
      loading = true
      try {
        const next = await request<KeyList>(path, { signal })
        if (!signal.aborted) {
          setData(next)
          setLoadError('')
        }
      } catch (failure) {
        if (!signal.aborted) setLoadError(describeError(failure, t('无法刷新密钥列表，请重试。')))
      } finally {
        loading = false
        if (!signal.aborted) setRefreshing(false)
      }
    }
    void load()
    const timer = window.setInterval(() => { if (!document.hidden) void load() }, 30_000)
    return () => {
      window.clearInterval(timer)
      controller.abort()
    }
  }, [attempt, busy])

  useEffect(() => () => action.current?.abort(), [])
  useEffect(() => {
    if (!feedback) return
    const timer = window.setTimeout(() => setFeedback(''), 3500)
    return () => window.clearTimeout(timer)
  }, [feedback])

  function show(next: KeyDialog | null) {
    setDialog(next)
    setError('')
    setName('')
  }

  async function run(operation: (signal: AbortSignal) => Promise<void>) {
    if (action.current) return
    const controller = new AbortController()
    action.current = controller
    setBusy(true)
    setError('')
    setFeedback('')
    try {
      await operation(controller.signal)
    } catch (failure) {
      if (!controller.signal.aborted) setError(describeError(failure, t('密钥操作失败，请重试。')))
    } finally {
      action.current = null
      setBusy(false)
    }
  }

  function create(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!trimmed || nameError) return
    void run(async signal => {
      const { token, ...created } = await request<McpKey & { token: string }>(path, {
        method: 'POST', body: { name: trimmed }, signal,
      })
      setData(prev => prev && { ...prev, items: [created, ...prev.items] })
      show({ kind: 'secret', name: created.name, token, manual: false })
    })
  }

  function copy(item: McpKey) {
    void run(async signal => {
      const { token } = await request<{ token: string }>(`${path}/${item.id}/reveal`, { method: 'POST', body: {}, signal })
      if (signal.aborted) return
      if (await copyKeyText(token)) setFeedback(t('已复制「{0}」的密钥。', item.name))
      else show({ kind: 'secret', name: item.name, token, manual: true })
    })
  }

  function toggle(item: McpKey) {
    void run(async signal => {
      const updated = await request<McpKey>(`${path}/${item.id}`, {
        method: 'PATCH', body: { enabled: !item.enabled }, signal,
      })
      setData(prev => prev && { ...prev, items: prev.items.map(key => key.id === item.id ? updated : key) })
      setFeedback(t(updated.enabled ? '已启用密钥「{0}」。' : '已禁用密钥「{0}」。', item.name))
    })
  }

  function remove(item: McpKey) {
    void run(async signal => {
      await request(`${path}/${item.id}`, { method: 'DELETE', signal })
      setData(prev => prev && { ...prev, items: prev.items.filter(key => key.id !== item.id) })
      show(null)
      setFeedback(t('已删除密钥「{0}」。', item.name))
    })
  }

  return (
    <>
      <header className="page-heading mcp-heading">
        <h1>{t('MCP 密钥管理')}</h1>
        <div className="task-heading-actions">
          <button className="button secondary" type="button" disabled={refreshing || busy}
            aria-label={t('刷新密钥列表')} title={t('刷新密钥列表')} onClick={() => {
              setRefreshing(true)
              setAttempt(n => n + 1)
            }}>
            <RefreshCw size={16} className={refreshing ? 'spin' : undefined} aria-hidden="true" /><span>{t('刷新')}</span>
          </button>
          <button className="button primary" type="button" disabled={!data || busy} onClick={() => show({ kind: 'create' })}>
            <Plus size={17} aria-hidden="true" />{t('新建密钥')}
          </button>
        </div>
      </header>
      {loadError && <Notice>{loadError}</Notice>}
      {!dialog && error && <Notice>{error}</Notice>}
      {feedback && <p className="task-retry-feedback" role="status"><Check size={16} />{feedback}</p>}
      {!data && !loadError && <p className="inline-loading" role="status"><LoaderCircle size={17} className="spin" />{t('正在读取密钥…')}</p>}
      {data && (
        <>
          <KeyTable items={data.items} busy={busy} onCopy={copy} onToggle={toggle}
            onDelete={item => show({ kind: 'delete', item })} />
          <McpConnection public_origin={data.public_origin} local_endpoint={data.local_endpoint} />
        </>
      )}
      {dialog?.kind === 'create' && (
        <Dialog title={t('新建 MCP 密钥')} titleIcon={KeyRound} busy={busy} onClose={() => show(null)}>
          <form onSubmit={create}>
            <fieldset disabled={busy} className="dialog-body">
              <label className="field">
                {t('密钥名称')}
                <input value={name} required autoComplete="off" placeholder={t('标注审阅客户端')}
                  aria-invalid={!!nameError} onChange={event => { setName(event.target.value); setError('') }} />
              </label>
              {nameError && <Notice>{nameError}</Notice>}
              {error && <Notice>{error}</Notice>}
              <p className="field-help">{t('密钥生成后立即启用，可调用全部 MCP 工具，包括修改标注、创建缓存和启动训练。请仅交给可信客户端。')}</p>
            </fieldset>
            <div className="dialog-actions">
              <button type="button" className="button secondary" disabled={busy} onClick={() => show(null)}>{t('取消')}</button>
              <button type="submit" className="button primary" disabled={busy || !trimmed || !!nameError}>
                {busy ? t('正在生成…') : t('生成密钥')}
              </button>
            </div>
          </form>
        </Dialog>
      )}
      {dialog?.kind === 'secret' && <SecretDialog {...dialog} onClose={() => show(null)} />}
      {dialog?.kind === 'delete' && (
        <Dialog title={t('删除 MCP 密钥')} titleIcon={Trash2} busy={busy} onClose={() => show(null)}>
          <div className="dialog-body delete-task-body">
            <p>{t('确定删除密钥「{0}」吗？使用它的客户端将无法继续访问。此操作无法撤销。', dialog.item.name)}</p>
            {dialog.item.source === 'env' && <p className="muted">{t('原环境变量中的密钥在服务重启后仍会失效。')}</p>}
            {error && <Notice>{error}</Notice>}
          </div>
          <div className="dialog-actions">
            <button type="button" className="button secondary" disabled={busy} onClick={() => show(null)}>{t('取消')}</button>
            <button type="button" className="button danger-button" disabled={busy} onClick={() => remove(dialog.item)}>
              {busy ? t('正在删除…') : t('确认删除')}
            </button>
          </div>
        </Dialog>
      )}
    </>
  )
}
