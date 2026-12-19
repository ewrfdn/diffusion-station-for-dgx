import { t } from './i18n'
import { useEffect, useRef, useState, type SubmitEvent } from 'react'
import { Check, KeyRound, LoaderCircle, Pencil, Plus, Star, Trash2 } from 'lucide-react'
import { describeError, request } from './api'
import { Dialog, Notice, StatePanel } from './components'
import type { AuthType, Model, Protocol, ProtocolDefaults, Provider } from './llm.types'

type ModelRow = Omit<Model, 'id'> & { id?: number; row: number }
type ProviderForm = Omit<Provider, 'id' | 'has_api_key' | 'models'> & {
  api_key: string
  models: ModelRow[]
}

interface ProviderEditorProps {
  provider?: Provider
  protocols: ProtocolDefaults
  defaultModel?: Model
  onClose: () => void
  onSaved: () => void
}

interface ProviderCardProps {
  provider: Provider
  onEdit: () => void
  onDelete: () => void
  onTest: (model: Model) => void
  testingId: number | null
}

const protocolNames = { openai: 'OpenAI', anthropic: 'Anthropic', gemini: 'Gemini' }
const protocolDefaultAuth = { openai: 'Authorization: Bearer', anthropic: 'x-api-key', gemini: 'x-goog-api-key' }
const authTypeNames = {
  get default() { return t('协议默认') },
  bearer: 'Authorization: Bearer',
  'x-api-key': 'x-api-key',
  'x-goog-api-key': 'x-goog-api-key',
  both: 'Bearer + x-api-key',
}
const modelStatuses = { get enabled() { return t('启用') }, get disabled() { return t('停用') }, get default() { return t('默认') } }
const providersPath = '/llm/providers'

function emptyModel(row: number): ModelRow {
  return { row, name: '', model_key: '', status: 'enabled' }
}

function StatusBadge({ status }: { status: Model['status'] }) {
  return <span className={`status model-status-${status}`}><i />{modelStatuses[status]}</span>
}

export function providerPayload({ name, protocol, base_url, endpoint, auth_type, status, stream, api_key, models }: ProviderForm) {
  return {
    name, protocol, base_url, endpoint, auth_type, status, stream,
    ...(api_key.trim() ? { api_key } : {}),
    models: models.map(({ id, name, model_key, status }) => ({ id, name, model_key, status })),
  }
}

export function ProviderEditor({ provider, protocols, defaultModel, onClose, onSaved }: ProviderEditorProps) {
  const [form, setForm] = useState<ProviderForm>(() => ({
    protocol: 'openai', name: '', ...protocols.openai, auth_type: 'default', status: 'enabled', ...provider, api_key: '',
    stream: !provider || provider.stream === true,
    models: provider?.models.map((model) => ({ ...model, row: model.id })) ?? [emptyModel(-1)],
  }))
  const nextDraftRow = useRef(-2)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const selectedDefault = form.models.find((model) => model.status === 'default')

  function updateField<K extends 'name' | 'base_url' | 'endpoint' | 'api_key' | 'auth_type' | 'stream'>(field: K, value: ProviderForm[K]) {
    setForm((current) => ({ ...current, [field]: value }))
  }

  function updateProtocol(protocol: Protocol) {
    setForm((current) => ({
      ...current, protocol,
      base_url: current.base_url === protocols[current.protocol].base_url ? protocols[protocol].base_url : current.base_url,
      endpoint: protocols[protocol].endpoint,
    }))
  }

  function updateStatus(status: Provider['status']) {
    setForm((current) => ({
      ...current, status,
      models: status === 'enabled' ? current.models : current.models.map((model) => (
        model.status === 'default' ? { ...model, status: 'enabled' } : model
      )),
    }))
  }

  function updateModel<K extends 'name' | 'model_key' | 'status'>(row: number, field: K, value: Model[K]) {
    setForm((current) => ({ ...current, models: current.models.map((model) => {
      if (model.row === row) return { ...model, [field]: value }
      if (field === 'status' && value === 'default' && model.status === 'default') return { ...model, status: 'enabled' }
      return model
    }) }))
  }

  function addModel() {
    const model = emptyModel(nextDraftRow.current--)
    setForm((current) => ({ ...current, models: [...current.models, model] }))
  }

  async function save(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      await request(provider ? `${providersPath}/${provider.id}` : providersPath, {
        method: provider ? 'PUT' : 'POST', body: providerPayload(form),
      })
      onSaved()
    } catch (failure) {
      setError(describeError(failure, t('保存失败，请重试。')))
      setBusy(false)
    }
  }

  return (
    <Dialog title={provider ? t('编辑供应商') : t('添加供应商')} className="provider-dialog" onClose={onClose} busy={busy}>
      <form onSubmit={save}>
        <fieldset disabled={busy} className="dialog-body provider-form">
          <div className="provider-fields">
            <label className="field">
              {t('供应商名称')}
              <input value={form.name} onChange={(event) => updateField('name', event.target.value)} required maxLength={120} />
            </label>
            <label className="field">
              {t('接口协议')}
              <select value={form.protocol} onChange={(event) => updateProtocol(event.target.value as Protocol)}>
                {Object.entries(protocolNames).map(([value, name]) => <option key={value} value={value}>{name}</option>)}
              </select>
            </label>
            <label className="field">
              Base URL
              <input type="url" value={form.base_url} onChange={(event) => updateField('base_url', event.target.value)} required maxLength={2048} spellCheck={false} />
            </label>
            <div className="field">
              <label htmlFor="provider-endpoint">Endpoint</label>
              <input id="provider-endpoint" value={form.endpoint} onChange={(event) => updateField('endpoint', event.target.value)} required maxLength={512}
                spellCheck={false} aria-describedby={form.protocol === 'gemini' ? 'gemini-endpoint-help' : undefined} />
              {form.protocol === 'gemini' && <span id="gemini-endpoint-help" className="field-help">{t('使用 {0} 作为模型 ID 的占位符。', '{model}')}</span>}
            </div>
            <label className="field">
              API Key
              <input type="password" autoComplete="new-password" value={form.api_key} required={!provider} maxLength={4096}
                placeholder={provider?.has_api_key ? t('留空保留原密钥') : t('输入供应商 API Key')}
                onChange={(event) => updateField('api_key', event.target.value)} />
            </label>
            <div className="field">
              <label htmlFor="provider-auth-type">{t('鉴权方式')}</label>
              <select id="provider-auth-type" value={form.auth_type} onChange={(event) => updateField('auth_type', event.target.value as AuthType)}>
                {Object.entries(authTypeNames).map(([value, label]) => (
                  <option key={value} value={value}>
                    {value === 'default' ? t('{0}（{1}）', label, protocolDefaultAuth[form.protocol]) : label}
                  </option>
                ))}
              </select>
            </div>
            <label className="field">
              {t('供应商状态')}
              <select value={form.status} onChange={(event) => updateStatus(event.target.value as Provider['status'])}>
                <option value="enabled">{t('启用')}</option>
                <option value="disabled">{t('停用')}</option>
              </select>
            </label>
            <div className="field">
              <label htmlFor="provider-stream">{t('响应模式')}</label>
              <select id="provider-stream" value={form.stream ? 'stream' : 'standard'}
                onChange={(event) => updateField('stream', event.target.value === 'stream')}
                aria-describedby={form.stream ? 'provider-stream-help' : undefined}>
                <option value="stream">{t('流式响应（SSE）')}</option>
                <option value="standard">{t('非流式响应')}</option>
              </select>
              {form.stream && (
                <span id="provider-stream-help" className="field-help">
                  {form.protocol === 'gemini'
                    ? t('请求时自动使用 {0}，无需修改 Endpoint。', 'streamGenerateContent?alt=sse')
                    : t('分段接收模型输出，完整校验后保存标注。')}
                </span>
              )}
            </div>
          </div>
          <section className="model-form-section" aria-label={t('模型列表')}>
            <header className="provider-heading">
              <h3>{t('模型列表')}</h3>
              <button className="button secondary" type="button" disabled={form.models.length >= 200}
                onClick={addModel}>
                <Plus size={16} aria-hidden="true" />{t('添加模型')}
              </button>
            </header>
            {form.models.map((model, index) => (
              <fieldset key={model.row} className="model-form-row" aria-label={t('模型 {0}', index + 1)}>
                <label className="field">
                  {t('显示名称')}
                  <input value={model.name} onChange={(event) => updateModel(model.row, 'name', event.target.value)} required maxLength={120} />
                </label>
                <label className="field">
                  {t('模型 ID')}
                  <input value={model.model_key} onChange={(event) => updateModel(model.row, 'model_key', event.target.value)} required maxLength={256} spellCheck={false} />
                </label>
                <label className="field">
                  {t('模型状态')}
                  <select value={model.status} onChange={(event) => updateModel(model.row, 'status', event.target.value as Model['status'])}>
                    {Object.entries(modelStatuses).map(([value, name]) => (
                      <option key={value} value={value} disabled={value === 'default' && form.status !== 'enabled'}>{name}</option>
                    ))}
                  </select>
                </label>
                <button className="icon-button" type="button" aria-label={t('移除模型 {0}', model.name || index + 1)} title={t('移除模型')}
                  onClick={() => setForm((current) => ({ ...current, models: current.models.filter((entry) => entry.row !== model.row) }))}>
                  <Trash2 size={17} aria-hidden="true" />
                </button>
              </fieldset>
            ))}
            {selectedDefault && defaultModel && selectedDefault.id !== defaultModel.id && (
              <p className="field-help">{t('保存后，原默认模型「{0}」会自动回到启用状态。', defaultModel.name)}</p>
            )}
            {!selectedDefault && defaultModel && provider?.models.some((model) => model.id === defaultModel.id) && (
              <p className="field-help">{t('保存后将清除当前默认标注模型。')}</p>
            )}
          </section>
          {error && <Notice>{error}</Notice>}
        </fieldset>
        <div className="dialog-actions">
          <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
          <button className="button primary" disabled={busy}>{busy ? t('正在保存…') : t('保存配置')}</button>
        </div>
      </form>
    </Dialog>
  )
}

function DeleteProvider({ provider, onClose, onDeleted }: { provider: Provider; onClose: () => void; onDeleted: () => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function remove() {
    setBusy(true)
    setError('')
    try {
      await request(`${providersPath}/${provider.id}`, { method: 'DELETE' })
      onDeleted()
    } catch (failure) {
      setError(describeError(failure, t('删除失败，请重试。')))
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('删除供应商')} onClose={onClose} busy={busy}>
      <div className="dialog-body">
        <p>{t('删除「{0}」会同时删除该供应商的 API Key 和 {1} 个模型。', provider.name, provider.models.length)}</p>
        {provider.models.some((model) => model.status === 'default') && <p>{t('此操作会清除默认标注模型。')}</p>}
        {error && <Notice>{error}</Notice>}
      </div>
      <div className="dialog-actions">
        <button className="button secondary" onClick={onClose} disabled={busy}>{t('取消')}</button>
        <button className="button secondary delete-provider" onClick={remove} disabled={busy}>{busy ? t('正在删除…') : t('删除供应商')}</button>
      </div>
    </Dialog>
  )
}

export function ProviderCard({ provider, onEdit, onDelete, onTest, testingId }: ProviderCardProps) {
  return (
    <article className="panel provider-card">
      <header className="provider-heading panel-heading">
        <div className="provider-identity">
          <h2>{provider.name}</h2>
          <StatusBadge status={provider.status} />
        </div>
        <div className="row-actions">
          <button className="button secondary" onClick={onEdit}><Pencil size={15} aria-hidden="true" />{t('编辑')}</button>
          <button className="icon-button" onClick={onDelete} title={t('删除供应商')} aria-label={t('删除供应商 {0}', provider.name)}>
            <Trash2 size={17} aria-hidden="true" />
          </button>
        </div>
      </header>
      <div className="provider-meta">
        <span>{protocolNames[provider.protocol]}</span>
        <span>{provider.stream ? t('流式响应（SSE）') : t('非流式响应')}</span>
        <span>{t('鉴权：{0}', provider.auth_type === 'default' ? t('默认（{0}）', protocolDefaultAuth[provider.protocol]) : (authTypeNames[provider.auth_type] || provider.auth_type))}</span>
        <code>{provider.base_url}{provider.endpoint}</code>
        {provider.has_api_key && <span className="provider-key"><KeyRound size={13} aria-hidden="true" />{t('API Key 已配置')}</span>}
      </div>
      {provider.models.length ? (
        <div className="table-scroll">
          <table className="task-table provider-table" aria-label={t('{0}的模型', provider.name)}>
            <thead><tr><th>{t('显示名称')}</th><th>{t('模型 ID')}</th><th>{t('状态')}</th><th>{t('操作')}</th></tr></thead>
            <tbody>
              {provider.models.map((model) => (
                <tr key={model.id}>
                  <td><strong>{model.name}</strong></td>
                  <td><code>{model.model_key}</code></td>
                  <td><StatusBadge status={model.status} /></td>
                  <td>
                    <button className="button secondary row-retry" type="button" aria-label={t('测试模型 {0}', model.name)}
                      title={t('向供应商发送一张示例图进行测试')} onClick={() => onTest(model)}
                      disabled={testingId !== null || provider.status !== 'enabled' || model.status === 'disabled'}>
                      {testingId === model.id && <LoaderCircle size={15} className="spin" aria-hidden="true" />}
                      {testingId === model.id ? t('正在测试…') : t('测试模型')}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : <p className="provider-meta muted">{t('尚未添加模型')}</p>}
    </article>
  )
}

export default function Models() {
  const [data, setData] = useState<{ providers: Provider[]; protocols: ProtocolDefaults } | null>(null)
  const [loadError, setLoadError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [editor, setEditor] = useState<Provider | 'new' | null>(null)
  const [toDelete, setToDelete] = useState<Provider | null>(null)
  const [testingId, setTestingId] = useState<number | null>(null)
  const [feedback, setFeedback] = useState<{ text: string; error?: boolean } | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    const options = { signal: controller.signal }
    Promise.all([request<Provider[]>(providersPath, options), request<ProtocolDefaults>('/llm/protocols', options)])
      .then(([providers, protocols]) => { if (!controller.signal.aborted) setData({ providers, protocols }) })
      .catch((failure) => {
        if (!controller.signal.aborted) setLoadError(describeError(failure, t('无法读取模型配置。')))
      })
    return () => controller.abort()
  }, [attempt])

  function reload() {
    setLoadError('')
    setAttempt((current) => current + 1)
  }

  async function testModel(model: Model) {
    setTestingId(model.id)
    setFeedback(null)
    try {
      await request(`/llm/models/${model.id}/test`, { method: 'POST' })
      setFeedback({ text: t('「{0}」已成功处理测试图片。', model.name) })
    } catch (failure) {
      setFeedback({ error: true, text: t('「{0}」{1}', model.name, describeError(failure, t('测试失败，请重试。'))) })
    } finally {
      setTestingId(null)
    }
  }

  const defaultProvider = data?.providers.find((provider) => provider.models.some((model) => model.status === 'default'))
  const defaultModel = defaultProvider?.models.find((model) => model.status === 'default')

  return (
    <>
      <header className="page-heading">
        <h1>{t('大模型配置')}</h1>
        <button className="button primary" onClick={() => setEditor('new')} disabled={!data}>
          <Plus size={18} aria-hidden="true" />{t('添加供应商')}
        </button>
      </header>
      {loadError && <div className="gallery-error panel"><Notice>{loadError}</Notice><button className="button secondary" onClick={reload}>{t('重试')}</button></div>}
      {!data && !loadError && <p className="inline-loading" role="status"><LoaderCircle size={17} className="spin" aria-hidden="true" />{t('正在读取模型配置…')}</p>}
      {data && (
        <>
          <div className="panel default-model">
            <span className="stat-icon fern"><Star size={19} aria-hidden="true" /></span>
            <div>
              <span>{t('默认标注模型')}</span>
              <strong>{defaultModel && defaultProvider ? `${defaultModel.name} · ${defaultProvider.name}` : t('尚未设置')}</strong>
            </div>
          </div>
          {feedback && (feedback.error ? <Notice>{feedback.text}</Notice> : (
            <p className="task-retry-feedback" role="status"><Check size={16} aria-hidden="true" />{feedback.text}</p>
          ))}
          {data.providers.length ? <div className="provider-list">
            {data.providers.map((provider) => (
              <ProviderCard key={provider.id} provider={provider} testingId={testingId} onTest={testModel}
                onEdit={() => setEditor(provider)} onDelete={() => setToDelete(provider)} />
            ))}
          </div> : <div className="panel"><StatePanel icon={KeyRound} title={t('尚未配置供应商')} /></div>}
          {editor && <ProviderEditor provider={editor === 'new' ? undefined : editor} protocols={data.protocols} defaultModel={defaultModel}
            onClose={() => setEditor(null)} onSaved={() => { setEditor(null); setFeedback({ text: t('模型配置已保存。') }); reload() }} />}
          {toDelete && <DeleteProvider provider={toDelete} onClose={() => setToDelete(null)}
            onDeleted={() => { setToDelete(null); setFeedback({ text: t('供应商已删除。') }); reload() }} />}
        </>
      )}
    </>
  )
}
