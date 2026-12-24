import { t } from './i18n'
import { useEffect, useState, type SubmitEvent } from 'react'
import { Check, FileText, LoaderCircle, Pencil, Plus, Trash2 } from 'lucide-react'
import { describeError, request } from './api'
import { Dialog, digits, formatDate, Notice, StatePanel } from './components'
import DpoScoringHint from './DpoScoringHint'
import type { PromptTemplate, TemplateType } from './llm.types'

const templatesPath = '/prompt-templates'
const maxContentLength = 50000
const typeLabels = {
  get all() { return t('全部') },
  get caption() { return t('单图标注') },
  get dpo() { return t('DPO 标注') },
}
const roleLabels = {
  get system() { return t('系统提示词') },
  get user() { return t('用户提示词') },
}

interface TemplateEditorProps {
  template?: PromptTemplate
  initialType: TemplateType
  onClose: () => void
  onSaved: (type: TemplateType) => void
}

export function TemplateEditor({ template, initialType, onClose, onSaved }: TemplateEditorProps) {
  const [type, setType] = useState(template?.template_type ?? initialType)
  const dpo = type === 'dpo'
  const [name, setName] = useState(template?.name ?? '')
  const [description, setDescription] = useState(template?.description ?? '')
  const [role, setRole] = useState<PromptTemplate['role']>(template?.role ?? 'system')
  const [drafts, setDrafts] = useState({ caption: '', dpo: '', [type]: template?.content ?? '' })
  const content = drafts[type]
  function setContent(value: string) {
    setDrafts(previous => ({ ...previous, [type]: value }))
  }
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
        body: { name, description, template_type: type, role, content },
      })
      onSaved(type)
    } catch (failure) {
      setError(describeError(failure, t('保存失败，请重试。')))
      setBusy(false)
    }
  }

  return (
    <Dialog
      title={template ? t('编辑提示词模板') : t('新建提示词模板')}
      titleIcon={FileText}
      className="prompt-dialog"
      onClose={onClose}
      busy={busy}
    >
      <form onSubmit={save}>
        <fieldset disabled={busy} className="dialog-body prompt-form">
          {error && <Notice>{error}</Notice>}
          <div className="prompt-identity">
            <label className="field">
              {t('模板类型')}
              <select disabled={!!template} value={type} onChange={event => setType(event.target.value as TemplateType)}>
                <option value="caption">{typeLabels.caption}</option>
                <option value="dpo">{typeLabels.dpo}</option>
              </select>
            </label>
            <label className="field">
              {t('模板名称')}
              <input
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder={dpo ? t('例如：画风与角色一致性') : t('例如：动画截图标注 v1')}
                required
                maxLength={120}
              />
            </label>
          </div>
          <label className="field">
            {t('用途说明（可选）')}
            <input
              value={description}
              onChange={(event) => setDescription(event.target.value)}
              placeholder={t('适用场景或输出风格')}
              maxLength={500}
            />
          </label>
          <div className="field">
            <span>{t('注入位置')}</span>
            <div className="prompt-role-switch" role="radiogroup" aria-label={t('提示词注入位置')}>
              <button
                type="button"
                role="radio"
                aria-checked={role === 'system'}
                onClick={() => setRole('system')}
              >
                {t('系统（System）')}
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={role === 'user'}
                onClick={() => setRole('user')}
              >
                {t('用户（User）')}
              </button>
            </div>
            {role === 'user' && !dpo && <span className="field-help">{t('先发送模板和参考图，再发送目标图片。适用于不支持系统提示词的接口。')}</span>}
          </div>
          <div className="field">
            <div className="field-label-row">
              <label htmlFor="prompt-content">{roleLabels[role]}</label>
              <span className="field-counter">{t('{0} / {1} 字', digits.format(content.length), digits.format(maxContentLength))}</span>
            </div>
            <div className="field-help prompt-guidance">
              {dpo ? t('写明同一提示词下多张候选图的评审标准。系统会附上原始提示词和选优劣或逐图评分的输出规则。')
                : t('写明目标图片的标注要求。系统会附上单图标注示例和 JSON Schema。')}
              {dpo && !template && !content.trim() && (
                <button type="button" className="button-reset text-link" onClick={() => setContent(
                  t('先比较题意、人物数量、动作和景别。优先考虑角色特征归属准确、脸型稳定、线条干净、分色和阴影符合动画截图风格的图片。留意发饰、发色和瞳色是否错配。不要仅因高光或细节更多就判为更好。构图差异过大时跳过，判断时简述可见依据。')
                )}>{t('填入画风与角色示例')}</button>
              )}
            </div>
            {dpo && <DpoScoringHint content={content} />}
            <textarea
              id="prompt-content"
              className="prompt-textarea"
              rows={12}
              value={content}
              onChange={(event) => setContent(event.target.value)}
              placeholder={dpo ? t('输入候选图的比较标准…') : t('输入标注指令…')}
              required
              maxLength={maxContentLength}
            />
            {template && template.task_count > 0 && <span className="field-help">{t('修改仅对新任务生效。')}</span>}
          </div>
        </fieldset>
        <div className="dialog-actions">
          <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
          <button className="button primary" type="submit" disabled={busy || !canSubmit}>
            {busy && <LoaderCircle size={17} className="spin" aria-hidden="true" />}
            {busy ? t('正在保存…') : t('保存模板')}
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
      setError(describeError(failure, t('删除失败，请重试。')))
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('删除提示词模板')} onClose={onClose} busy={busy}>
      <div className="dialog-body delete-task-body">
        <p>{t('确定删除提示词模板「{0}」吗？此操作无法撤销。', template.name)}</p>
        {error && <Notice>{error}</Notice>}
      </div>
      <div className="dialog-actions">
        <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
        <button className="button danger-button" type="button" onClick={remove} disabled={busy}>
          {busy ? t('正在删除…') : t('确认删除')}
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
          <span className="task-kind-pill">{typeLabels[template.template_type]}</span>
          <span className="task-kind-pill">{roleLabel}</span>
          <span className={`status ${inUse ? 'model-status-default' : ''}`}>
            <i />{inUse ? t('{0} 个任务', digits.format(template.task_count)) : t('未使用')}
          </span>
        </div>
        <div className="row-actions">
          <button className="button secondary" type="button" onClick={onEdit}>
            <Pencil size={15} aria-hidden="true" />{t('编辑')}
          </button>
          <button
            className="icon-button"
            type="button"
            onClick={onDelete}
            disabled={inUse}
            aria-label={t('删除提示词模板 {0}', template.name)}
            title={inUse ? t('已被 {0} 个标注任务使用，无法删除', template.task_count) : t('删除模板')}
          >
            <Trash2 size={17} aria-hidden="true" />
          </button>
        </div>
      </header>
      <div className="prompt-meta">
        {template.description && <p className="prompt-description">{template.description}</p>}
        <div className="prompt-stats">
          <span>{t('{0} 字', digits.format(template.content.length))}</span>
          <span>{t('更新于 {0}', formatDate(template.updated_at))}</span>
        </div>
      </div>
      <pre className="prompt-preview">{template.content}</pre>
    </article>
  )
}

export default function Prompts({ initialType }: { initialType?: string | null }) {
  const [filter, setFilter] = useState<TemplateType | 'all'>(
    initialType === 'dpo' || initialType === 'caption' ? initialType : 'all',
  )
  const [templates, setTemplates] = useState<PromptTemplate[] | null>(null)
  const visible = templates?.filter(item => filter === 'all' || item.template_type === filter)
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
        if (!controller.signal.aborted) setLoadError(describeError(failure, t('无法读取提示词模板。')))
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
        <h1>{t('提示词模板')}</h1>
        <button className="button primary" type="button" onClick={() => setEditor('new')} disabled={!templates}>
          <Plus size={18} aria-hidden="true" />{t('新建模板')}
        </button>
      </header>
      {templates && (
        <div className="filter-bar" role="group" aria-label={t('模板类型')}>
          {(['all', 'caption', 'dpo'] as const).map(type => (
            <button key={type} className="filter" type="button" aria-pressed={filter === type}
              onClick={() => setFilter(type)}>
              {typeLabels[type]} · {type === 'all' ? templates.length : templates.filter(item => item.template_type === type).length}
            </button>
          ))}
        </div>
      )}
      {loadError && (
        <div className="gallery-error panel">
          <Notice>{loadError}</Notice>
          <button className="button secondary" type="button" onClick={reload}>{t('重试')}</button>
        </div>
      )}
      {!templates && !loadError && (
        <p className="inline-loading" role="status">
          <LoaderCircle size={17} className="spin" aria-hidden="true" />{t('正在读取提示词模板…')}
        </p>
      )}
      {feedback && (
        <p className="task-retry-feedback" role="status">
          <Check size={16} aria-hidden="true" />{feedback}
        </p>
      )}
      {visible && (
        visible.length ? (
          <div className="provider-list">
            {visible.map((template) => (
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
            <StatePanel icon={FileText} title={t('暂无提示词模板')}
              description={filter === 'dpo' ? t('可在这里新建 DPO 标注模板。未选择自定义模板时，模型按内置的手部与接触规则评审。') : undefined} />
          </div>
        )
      )}
      {editor && (
        <TemplateEditor
          template={editor === 'new' ? undefined : editor}
          initialType={filter === 'dpo' ? 'dpo' : 'caption'}
          onClose={() => setEditor(null)}
          onSaved={(type) => {
            setEditor(null)
            if (filter !== 'all') setFilter(type)
            setFeedback(editor === 'new' ? t('提示词模板已创建。') : t('提示词模板已更新。'))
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
            setFeedback(t('提示词模板「{0}」已删除。', toDelete.name))
            reload()
          }}
        />
      )}
    </>
  )
}
