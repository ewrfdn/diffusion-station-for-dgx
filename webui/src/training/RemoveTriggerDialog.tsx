import { useState, type SubmitEvent } from 'react'
import { Scissors } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice } from '../components'
import { t } from '../i18n'
import type { ValPromptSet } from './types'
import { triggerCopyItems, triggerCopyRequest } from './triggerCopies'
import './validation-inputs.css'

interface Props {
  set: ValPromptSet
  sets: ValPromptSet[]
  onSaved: (group: ValPromptSet) => void
  onClose: () => void
}

export default function RemoveTriggerDialog({ set, sets, onSaved, onClose }: Props) {
  const suffix = ` · ${t('通用')}`
  const [name, setName] = useState(set.name.slice(0, 120 - suffix.length) + suffix)
  const [word, setWord] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const items = triggerCopyItems(set, word)
  const count = items.filter((item, i) => item.prompt_text !== set.items[i].prompt_text).length
  const invalid = items.findIndex(item => !item.prompt_text.trim())
  const conflict = sets.some(group => group.name === name.trim())
  const canSave = !busy && count > 0 && invalid < 0 && !!name.trim() && !conflict

  async function save(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!canSave) return
    setBusy(true)
    setError('')
    const { path, body } = triggerCopyRequest(set, name, items)
    try {
      onSaved(await request<ValPromptSet>(path, { method: 'POST', body }))
    } catch (failure) {
      setError(describeError(failure, t('保存集合失败，请重试。')))
    } finally {
      setBusy(false)
    }
  }

  return <Dialog title={t('移除旧触发词并另存')} titleIcon={Scissors} className="training-wide-dialog validation-import"
    onClose={onClose} busy={busy}>
    <form onSubmit={save}>
      <fieldset className="dialog-body" disabled={busy}>
        <div className="training-two-col">
          <label className="field">{t('旧触发词')}
            <input required value={word} maxLength={4000} onChange={e => setWord(e.target.value)} />
          </label>
          <label className="field">{t('新集合名称')}
            <input required maxLength={120} value={name} aria-invalid={conflict} onChange={e => setName(e.target.value)} />
          </label>
        </div>
        <p className="field-help">{t('仅移除句首的指定词和紧随的中英文逗号，匹配项将启用触发词。其他条目、原集合和旧缓存保持不变。')}</p>
        {conflict && <Notice>{t('集合名称已存在，请更换名称。')}</Notice>}
        {invalid >= 0 && <Notice>{t('第 {0} 条移除后没有正文，请先编辑原提示词。', invalid + 1)}</Notice>}
        <div className="validation-stats" role="status">
          <strong>{set.name}</strong>
          <span>{t('已匹配 {0} / {1} 条', count, items.length)}</span>
        </div>
        <ol className="validation-case-list">
          {items.map((item, i) => {
            const source = set.items[i]
            const removed = source.prompt_text.slice(0, source.prompt_text.length - item.prompt_text.length)
            return <li key={source.id}>
              <div>
                <code>#{i + 1}</code>
                <strong>{item.label}</strong>
                <span>{item.use_trigger ? t('使用触发词') : t('仅用原文')}</span>
                <span>{t('种子 {0}', item.seed)}</span>
              </div>
              <p>{removed && <del>{removed}</del>}{item.prompt_text}</p>
            </li>
          })}
        </ol>
        {error && <Notice>{error}</Notice>}
      </fieldset>
      <div className="dialog-actions">
        <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
        <button className="button primary" disabled={!canSave}>{busy ? t('保存中…') : t('另存为通用集合')}</button>
      </div>
    </form>
  </Dialog>
}
