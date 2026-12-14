import { useEffect, useState, type SubmitEvent } from 'react'
import { Check, FileText, LoaderCircle, Pencil, Plus, Trash2 } from 'lucide-react'
import { describeError, request } from './api'
import { Dialog, digits, formatDate, Notice, StatePanel } from './components'
import type { PromptTemplate } from './llm.types'

const templatesPath = '/prompt-templates'
const maxContentLength = 50000
const roleLabels = {
  system: '系统提示词',
  user: '用户提示词',
}

interface TemplateEditorProps {
  template?: PromptTemplate
  onClose: () => void
  onSaved: () => void
}

function TemplateEditor({ template, onClose, onSaved }: TemplateEditorProps) {
  const [name, setName] = useState(template?.name ?? '')
  const [description, setDescription] = useState(template?.description ?? '')
  const [role, setRole] = useState<PromptTemplate['role']>(template?.role ?? 'system')
  const [content, setContent] = useState(template?.content ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const canSubmit = name.trim().length > 0 && content.trim().length > 0 && content.length <= maxContentLength

  async function save(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!canSubmit || busy) return
    setBusy(true)
    setError('')
    try {
      await request(template ? `${templatesPath}/${template.id}` : templatesPath, {
        method: template ? 'PUT' : 'POST',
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
      title={template ? '编辑提示词模板' : '新建提示词模板'}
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
              placeholder="适用场景或输出风格"
              maxLength={500}
            />
          </label>
          <div className="field">
            <span>注入位置</span>
            <div className="prompt-role-switch" role="radiogroup" aria-label="提示词注入位置">
              <button
                type="button"
                role="radio"
                aria-checked={role === 'system'}
                onClick={() => setRole('system')}
              >
                系统（System）
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={role === 'user'}
                onClick={() => setRole('user')}
              >
                用户（User）
              </button>
            </div>
            {role === 'user' && <span className="field-help">先发送模板和参考图，再发送目标图片。适用于不支持系统提示词的接口。</span>}
          </div>
          <div className="field">
            <div className="field-label-row">
              <label htmlFor="prompt-content">{roleLabels[role]}</label>
              <span className="field-counter">{digits.format(content.length)} / {digits.format(maxContentLength)} 字</span>
            </div>
            <textarea
              id="prompt-content"
              className="prompt-textarea"
              rows={12}
              value={content}
              onChange={(event) => setContent(event.target.value)}
              placeholder="输入标注指令…"
              required
              maxLength={maxContentLength}
            />
            {template && template.task_count > 0 && <span className="field-help">修改仅对新任务生效。</span>}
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

function DeleteTemplate({ template, onClose, onDeleted }: {
  template: PromptTemplate
  onClose: () => void
  onDeleted: () => void
}) {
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

function TemplateCard({ template, onEdit, onDelete }: {
  template: PromptTemplate
  onEdit: () => void
  onDelete: () => void
}) {
  const inUse = template.task_count > 0
  const roleLabel = roleLabels[template.role] || roleLabels.system
  return (
    <article className="panel prompt-card">
      <header className="provider-heading panel-heading">
        <div className="provider-identity">
          <h2>{template.name}</h2>
          <span className="task-kind-pill">{roleLabel}</span>
          <span className={`status ${inUse ? 'model-status-default' : ''}`}>
            <i />{inUse ? `${digits.format(template.task_count)} 个任务` : '未使用'}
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
  const [templates, setTemplates] = useState<PromptTemplate[] | null>(null)
  const [loadError, setLoadError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [editor, setEditor] = useState<PromptTemplate | 'new' | null>(null)
  const [toDelete, setToDelete] = useState<PromptTemplate | null>(null)
  const [feedback, setFeedback] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    request<PromptTemplate[]>(templatesPath, { signal: controller.signal })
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
        <h1>提示词模板</h1>
        <button className="button primary" type="button" onClick={() => setEditor('new')} disabled={!templates}>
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
            <StatePanel icon={FileText} title="暂无提示词模板" />
          </div>
        )
      )}
      {editor && (
        <TemplateEditor
          template={editor === 'new' ? undefined : editor}
          onClose={() => setEditor(null)}
          onSaved={() => {
            setEditor(null)
            setFeedback(editor === 'new' ? '提示词模板已创建。' : '提示词模板已更新。')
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
