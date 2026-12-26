import { useState, type SubmitEvent } from 'react'
import { FileArchive, Upload } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice, formatBytes } from '../components'
import { t } from '../i18n'
import type { ImageMode, ValPromptSet } from './types'
import { collectionPath, modeLabel } from './validationImages'
import './validation-inputs.css'

interface Preview {
  name: string
  description: string
  kind: 'text' | 'image'
  name_conflict: boolean
  item_count: number
  reference_count: number
  unique_count: number
  reused_count: number
  new_count: number
  unused_images: string[]
  items: { filename: string; mode: 't2i' | ImageMode; label: string; prompt_text: string; use_trigger?: boolean; seed: string; images?: string[] }[]
}

interface Props {
  sets: ValPromptSet[]
  onSaved: (group: ValPromptSet) => void
  onClose: () => void
}

const endpoint = `${collectionPath}/import`

export default function ImportValidationDialog({ sets, onSaved, onClose }: Props) {
  const [file, setFile] = useState<File>()
  const [preview, setPreview] = useState<Preview>()
  const [name, setName] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const conflict = !!preview && ((name.trim() === preview.name && preview.name_conflict) ||
    sets.some(s => s.name === name.trim()))

  async function inspect(next?: File) {
    setError('')
    setPreview(undefined)
    setFile(next)
    if (!next) return
    setBusy(true)
    const body = new FormData()
    body.append('file', next)
    body.append('preview', 'true')
    try {
      const result = await request<Preview>(endpoint, { method: 'POST', body })
      setName(result.name)
      setPreview(result)
    } catch (failure) {
      setError(describeError(failure, t('无法预检验证集合。')))
    } finally {
      setBusy(false)
    }
  }

  async function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file || !preview || conflict || busy) return
    setError('')
    setBusy(true)
    const body = new FormData()
    body.append('file', file)
    body.append('name', name.trim())
    try {
      onSaved(await request<ValPromptSet>(endpoint, { method: 'POST', body }))
    } catch (failure) {
      setError(describeError(failure, t('导入验证集合失败。')))
    } finally {
      setBusy(false)
    }
  }

  return <Dialog title={t('导入验证集合')} titleIcon={FileArchive} className="training-wide-dialog validation-import"
    onClose={onClose} busy={busy}>
    <form onSubmit={submit}>
      <fieldset disabled={busy} className="dialog-body">
        <label className="validation-picker validation-zip">
          <Upload size={19} />
          <strong>{file ? file.name : t('选择一个 ZIP 文件')}</strong>
          <span className="field-help">{file ? formatBytes(file.size) : t('一个 ZIP 对应一个集合')}</span>
          <input aria-label={t('选择一个 ZIP 文件')} type="file" accept=".zip,application/zip"
            onChange={e => {
              const next = e.target.files?.[0]
              e.target.value = ''
              if (next) void inspect(next)
            }} />
        </label>
        <p className="field-help">{t('根目录每个 JSON 是一条用例。图像用例按顺序引用 images/ 内的文件，T2I 只放 JSON。')}</p>
        {busy && !preview && <p role="status">{t('正在预检文件…')}</p>}
        {preview && <>
          <label className="field">{t('集合名称')}
            <input required maxLength={120} value={name} aria-invalid={conflict} onChange={e => setName(e.target.value)} />
          </label>
          {conflict && <Notice>{t('集合名称已存在，请改名后导入。')}</Notice>}
          {preview.description && <p className="field-help">{preview.description}</p>}
          <div className="validation-stats" role="status">
            <strong>{preview.kind === 'image' ? t('图像验证') : 'T2I'}</strong>
            <span>{t('{0} 条用例', preview.item_count)}</span>
            {preview.kind === 'image' && <>
              <span>{t('{0} 次引用', preview.reference_count)}</span>
              <span>{t('{0} 张不同图片', preview.unique_count)}</span>
              <span>{t('新增 {0} 张，复用 {1} 张', preview.new_count, preview.reused_count)}</span>
            </>}
          </div>
          {preview.unused_images.length > 0 && <details>
            <summary>{t('将跳过 {0} 张未引用的图片', preview.unused_images.length)}</summary>
            <p className="field-help">{preview.unused_images.join(' · ')}</p>
          </details>}
          <ol className="validation-case-list">
            {preview.items.map(item => <li key={item.filename}>
              <div><code>{item.filename}</code><strong>{modeLabel(item.mode, item.images?.length ?? 0)}</strong>
                {item.label && <span>{item.label}</span>}
                <span>{item.use_trigger ? t('使用触发词') : t('仅用原文')}</span>
                <span>{t('种子 {0}', item.seed)}</span>
              </div>
              <p>{item.prompt_text}</p>
              {item.images && <p className="field-help">{item.images.map((path, i) => t('图 {0} · {1}', i + 1, path)).join('  /  ')}</p>}
            </li>)}
          </ol>
        </>}
        {error && <Notice>{error}</Notice>}
      </fieldset>
      <div className="dialog-actions">
        <button className="button secondary" disabled={busy} type="button" onClick={onClose}>{t('取消')}</button>
        <button className="button primary" disabled={busy || !preview || !name.trim() || conflict}>
          {busy && preview ? t('正在导入…') : t('确认导入')}
        </button>
      </div>
    </form>
  </Dialog>
}
