import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { ExternalLink } from 'lucide-react'
import { describeError, request } from '../api'
import { Notice } from '../components'
import { t } from '../i18n'
import type { PromptTemplate, Provider } from '../llm.types'
import DpoScoringHint from '../DpoScoringHint'

// Share the selection within an open group, including across pages. No model
// configuration is requested until the batch form or a suggestion panel is opened.
function useReviewSettings() {
  const [enabled, setEnabled] = useState(false)
  const [options, setOptions] = useState<{
    models: { id: number; title: string }[]
    templates: PromptTemplate[]
  }>()
  const [modelId, setModelId] = useState('')
  const [templateId, setTemplateId] = useState('')
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    const { signal } = controller
    Promise.all([
      request<Provider[]>('/llm/providers', { signal }),
      request<PromptTemplate[]>('/prompt-templates?template_type=dpo', { signal }),
    ]).then(([providers, templates]) => {
      if (signal.aborted) return
      const models = providers.filter((provider) => provider.status === 'enabled')
        .flatMap((provider) => provider.models.filter((model) => model.status !== 'disabled')
          .map((model) => ({ id: model.id, title: provider.name + ' · ' + (model.name || model.model_key) })))
      setOptions({ models, templates: templates.filter(tpl => tpl.template_type === 'dpo') })
      setError('')
    }).catch((failure) => {
      if (!signal.aborted) setError(describeError(failure, t('无法读取评审模型或 DPO 模板。')))
    })
    window.addEventListener('focus', () => setAttempt(n => n + 1), { signal })
    return () => controller.abort()
  }, [enabled, attempt])
  return { setEnabled, options, modelId, setModelId, templateId, setTemplateId, error, retry: () => setAttempt(n => n + 1) }
}

const ReviewContext = createContext<ReturnType<typeof useReviewSettings> | null>(null)

export function ReviewSettings({ children }: { children: ReactNode }) {
  const settings = useReviewSettings()
  return <ReviewContext.Provider value={settings}>{children}</ReviewContext.Provider>
}

export type ReviewChoice = { model_id: number; template_id?: number }

export function ReviewFields({ children }: { children: (choice: ReviewChoice | null) => ReactNode }) {
  const settings = useContext(ReviewContext)
  const enable = settings?.setEnabled
  useEffect(() => { enable?.(true) }, [enable])
  if (settings?.error) return (
    <Notice>{settings.error} <button className="button-reset text-link" type="button" onClick={settings.retry}>{t('重试')}</button></Notice>
  )
  if (!settings?.options) return <div className="inline-loading compact">{t('加载中…')}</div>
  const { modelId, setModelId, templateId, setTemplateId, options: { models, templates } } = settings
  if (!models.length) return <a href="#/models" className="text-link">{t('暂无可用模型，前往配置')}</a>
  const selected = templates.find(tpl => tpl.id === Number(templateId))
  const missing = !!templateId && !selected
  const model = models.find(item => item.id === Number(modelId))
  return (
    <div className="pref-model">
      <label className="field">
        {t('评审模型')}
        <select value={model ? modelId : ''} onChange={(event) => setModelId(event.target.value)}>
          <option value="">{t('选择评审模型')}</option>
          {models.map(({ id, title }) => <option key={id} value={id}>{title}</option>)}
        </select>
      </label>
      <div className="field">
        <div className="field-label-row">
          <span>{t('DPO 标注模板')}</span>
          <a className="text-link" href="#/prompts/dpo" target="_blank" rel="noopener noreferrer">
            {t('管理模板')} <ExternalLink size={12} aria-hidden="true" />
          </a>
        </div>
        <select aria-label={t('DPO 标注模板')} value={templateId} onChange={event => setTemplateId(event.target.value)}>
          <option value="">{t('内置 · 手部与接触')}</option>
          {missing && <option value={templateId} disabled>{t('模板已不可用，请重新选择')}</option>}
          {templates.map(tpl => <option key={tpl.id} value={tpl.id}>{tpl.name}</option>)}
        </select>
      </div>
      {children(model && !missing ? { model_id: model.id, template_id: selected?.id } : null)}
      {selected && <DpoScoringHint content={selected.content} />}
      {selected?.description && <p className="field-help">{selected.description}</p>}
    </div>
  )
}
