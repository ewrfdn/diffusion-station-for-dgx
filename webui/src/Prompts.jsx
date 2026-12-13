import { useEffect, useState } from 'react'
import { Check, FileText, LoaderCircle, Pencil, Plus, Trash2 } from 'lucide-react'
import { describeError, request } from './api.js'
import { Dialog, digits, formatDate, Notice, StatePanel } from './components.jsx'

const templatesPath = '/prompt-templates'
const maxContentLength = 50000
const roleLabels = {
  system: '系统提示词',
  user: 'User 提示词',
}

function TemplateEditor({ template, onClose, onSaved }) {
  const [name, setName] = useState(template.name || '')
  const [description, setDescription] = useState(template.description || '')
  const [role, setRole] = useState(template.role === 'user' ? 'user' : 'system')
  const [content, setContent] = useState(template.content || '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const canSubmit = name.trim().length > 0 && content.trim().length > 0 && content.length <= maxContentLength

  async function save(event) {
    event.preventDefault()
    if (!canSubmit || busy) return
    setBusy(true)
    setError('')
    try {
      await request(template.id ? `${templatesPath}/${template.id}` : templatesPath, {
        method: template.id ? 'PUT' : 'POST',
        body: { name, description, role, content },
      })
      onSaved()
    } catch (failure) {
      setError(describeError(failure, '保存失败，请重试。'))
      setBusy(false)
    }
  }

  return (
    <Dialog
      title={template.id ? '编辑提示词模板' : '新建提示词模板'}
      titleIcon={FileText}
      className="prompt-dialog"
      onClose={onClose}
      busy={busy}
    >
      <form onSubmit={save}>
        <fieldset disabled={busy} className="dialog-body prompt-form">
          {error && <Notice>{error}</Notice>}
          <label className="field">
            模板名称
            <input
              value={name}
              onChange={(event) => setName(event.target.value)}
              placeholder="例如：动画截图标注 v1"
              required
              maxLength={120}
            />
          </label>
          <label className="field">
            用途说明（可选）
            <input
              value={description}
              onChange={(event) => setDescription(event.target.value)}
              placeholder="简短备注该模板适用的场景或输出风格"
              maxLength={500}
            />
          </label>
          <div className="field">
            <span>注入位置</span>
            <div className="task-type-switch" role="radiogroup" aria-label="提示词注入位置">
              <button
                type="button"
                role="radio"
                aria-checked={role === 'system'}
                className={`task-type-tab ${role === 'system' ? 'active' : ''}`}
                onClick={() => setRole('system')}
              >
                系统提示词（System）
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={role === 'user'}
                className={`task-type-tab ${role === 'user' ? 'active' : ''}`}
                onClick={() => setRole('user')}
              >
                User 提示词（随图片发送）
              </button>
            </div>
            <span className="field-help">
              {role === 'user'
                ? '不发送 system / systemInstruction 字段，将模板（及参考图）拆分为独立前置 User/Assistant 固定轮次以保障前缀缓存命中，目标图片放在后续 User 消息中发送，兼容会丢弃系统提示词的中转接口。'
                : '将模板注入到模型的 system / systemInstruction 字段，适合官方直连及标准兼容接口。'}
            </span>
          </div>
          <div className="field">
            <div className="field-label-row">
              <label htmlFor="prompt-content">{role === 'user' ? 'User 提示词全文' : '系统提示词全文'}</label>
              <span className="field-counter">{digits.format(content.length)} / {digits.format(maxContentLength)} 字</span>
            </div>
            <textarea
              id="prompt-content"
              className="prompt-textarea"
              rows={12}
              value={content}
              onChange={(event) => setContent(event.target.value)}
              placeholder={role === 'user'
                ? '填写放入 User 消息开头随图片一起发送的完整标注指令…'
                : '填写注入到系统提示词（system prompt）的完整内容…'}
              required
              maxLength={maxContentLength}
            />
            <span className="field-help">创建标注任务时会固化模板与注入位置快照，之后修改模板不会影响已创建的任务。</span>
          </div>
        </fieldset>
        <div className="dialog-actions">
          <button className="button secondary" type="button" onClick={onClose} disabled={busy}>取消</button>
          <button className="button primary" type="submit" disabled={busy || !canSubmit}>
            {busy && <LoaderCircle size={17} className="spin" aria-hidden="true" />}
            {busy ? '正在保存…' : '保存模板'}
          </button>
        </div>
      </form>
    </Dialog>
  )
}

function DeleteTemplate({ template, onClose, onDeleted }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function remove() {
    setBusy(true)
    setError('')
    try {
      await request(`${templatesPath}/${template.id}`, { method: 'DELETE' })
      onDeleted()
    } catch (failure) {
      setError(describeError(failure, '删除失败，请重试。'))
      setBusy(false)
    }
  }

  return (
    <Dialog title="删除提示词模板" onClose={onClose} busy={busy}>
      <div className="dialog-body delete-task-body">
        <p>确定删除提示词模板「{template.name}」吗？此操作无法撤销。</p>
        {error && <Notice>{error}</Notice>}
      </div>
      <div className="dialog-actions">
        <button className="button secondary" type="button" onClick={onClose} disabled={busy}>取消</button>
        <button className="button danger-button" type="button" onClick={remove} disabled={busy}>
          {busy ? '正在删除…' : '确认删除'}
        </button>
      </div>
    </Dialog>
  )
}

function TemplateCard({ template, onEdit, onDelete }) {
  const inUse = template.task_count > 0
  const roleLabel = roleLabels[template.role] || roleLabels.system
  return (
    <article className="panel prompt-card">
      <header className="provider-heading panel-heading">
        <div className="provider-identity">
          <h2>{template.name}</h2>
          <span className="task-kind-pill">{roleLabel}</span>
          <span className={`status ${inUse ? 'model-status-default' : ''}`}>
            <i />{inUse ? `已关联 ${digits.format(template.task_count)} 个任务` : '未被任务引用'}
          </span>
        </div>
        <div className="row-actions">
          <button className="button secondary" type="button" onClick={onEdit}>
            <Pencil size={15} aria-hidden="true" />编辑
          </button>
          <button
            className="icon-button"
            type="button"
            onClick={onDelete}
            disabled={inUse}
            aria-label={`删除提示词模板 ${template.name}`}
            title={inUse ? `已被 ${template.task_count} 个标注任务使用，无法删除` : '删除模板'}
          >
            <Trash2 size={17} aria-hidden="true" />
          </button>
        </div>
      </header>
      <div className="prompt-meta">
        {template.description && <p className="prompt-description">{template.description}</p>}
        <div className="prompt-stats">
          <span>{digits.format(template.content.length)} 字</span>
          <span>更新于 {formatDate(template.updated_at)}</span>
        </div>
      </div>
      <pre className="prompt-preview">{template.content}</pre>
    </article>
  )
}

export default function Prompts() {
  const [templates, setTemplates] = useState(null)
  const [loadError, setLoadError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [editor, setEditor] = useState(null)
  const [toDelete, setToDelete] = useState(null)
  const [feedback, setFeedback] = useState(null)

  useEffect(() => {
    const controller = new AbortController()
    request(templatesPath, { signal: controller.signal })
      .then((items) => { if (!controller.signal.aborted) setTemplates(items) })
      .catch((failure) => {
        if (!controller.signal.aborted) setLoadError(describeError(failure, '无法读取提示词模板。'))
      })
    return () => controller.abort()
  }, [attempt])

  function reload() {
    setLoadError('')
    setAttempt((current) => current + 1)
  }

  return (
    <>
      <header className="page-heading">
        <div>
          <h1>提示词模板</h1>
          <p>管理图片标注使用的提示词模板，可按需选择注入系统提示词或 User 提示词。</p>
        </div>
        <button className="button primary" type="button" onClick={() => setEditor({})} disabled={!templates}>
          <Plus size={18} aria-hidden="true" />新建模板
        </button>
      </header>
      {loadError && (
        <div className="gallery-error panel">
          <Notice>{loadError}</Notice>
          <button className="button secondary" type="button" onClick={reload}>重试</button>
        </div>
      )}
      {!templates && !loadError && (
        <p className="inline-loading" role="status">
          <LoaderCircle size={17} className="spin" aria-hidden="true" />正在读取提示词模板…
        </p>
      )}
      {feedback && (
        <p className="task-retry-feedback" role="status">
          <Check size={16} aria-hidden="true" />{feedback}
        </p>
      )}
      {templates && (
        templates.length ? (
          <div className="provider-list">
            {templates.map((template) => (
              <TemplateCard
                key={template.id}
                template={template}
                onEdit={() => setEditor(template)}
                onDelete={() => setToDelete(template)}
              />
            ))}
          </div>
        ) : (
          <div className="panel">
            <StatePanel
              icon={FileText}
              title="还没有提示词模板"
              description="录入系统提示词模板后，即可在新建图片标注任务时选择使用。"
            >
              <button className="button primary" type="button" onClick={() => setEditor({})}>
                <Plus size={17} aria-hidden="true" />新建模板
              </button>
            </StatePanel>
          </div>
        )
      )}
      {editor && (
        <TemplateEditor
          template={editor}
          onClose={() => setEditor(null)}
          onSaved={() => {
            setEditor(null)
            setFeedback(editor.id ? '提示词模板已更新。' : '提示词模板已创建。')
            reload()
          }}
        />
      )}
      {toDelete && (
        <DeleteTemplate
          template={toDelete}
          onClose={() => setToDelete(null)}
          onDeleted={() => {
            setToDelete(null)
            setFeedback(`提示词模板「${toDelete.name}」已删除。`)
            reload()
          }}
        />
      )}
    </>
  )
}
