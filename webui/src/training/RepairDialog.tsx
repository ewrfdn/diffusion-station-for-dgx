import { useEffect, useRef, useState, type SubmitEvent } from 'react'
import { ImagePlus, LoaderCircle } from 'lucide-react'
import { describeError, upload } from '../api'
import { Dialog, Notice } from '../components'
import { t } from '../i18n'
import Thumbnail from '../Thumbnail'
import { available, groupPath, requestIdentity, type Candidate, type PromptReview, type RequestIdentity } from './preferences'

interface Props {
  groupId: string
  promptId: string
  review: PromptReview
  blocked: boolean
  setBusy: (value: boolean) => void
  onClose: () => void
  onSaved: () => void
}

interface RepairFields {
  prompt_item_id: string
  source_candidate_id: string
  expected_revision: number
  score: number
  evidence: string
}

export function repairForm(file: File, values: RepairFields, previous?: RequestIdentity) {
  const fields = { ...values, evidence: values.evidence.trim() }
  const identity = requestIdentity(fields, previous)
  const form = new FormData()
  form.set('file', file)
  form.set('request_id', identity.id)
  for (const [key, value] of Object.entries(fields)) {
    if (value !== '') form.set(key, String(value))
  }
  return { form, identity }
}

export function repairFileError(file: File) {
  if (!file.size || file.size > 16 * 1024 * 1024) return t('请选择大小不超过 16 MiB 的非空图片。')
  if (file.type ? !['image/png', 'image/jpeg', 'image/webp'].includes(file.type) : !/\.(png|jpe?g|webp)$/i.test(file.name)) {
    return t('仅支持 PNG、JPEG 和 WebP 图片。')
  }
  return ''
}

interface Preview {
  url: string
  file: File
  width?: number
  height?: number
  error?: string
}

export default function RepairDialog({ groupId, promptId, review, blocked, setBusy, onClose, onSaved }: Props) {
  const originals = review.items.filter(item => !item.source_candidate_id)
  const [sourceId, setSourceId] = useState(originals.length === 1 ? originals[0].id : '')
  const [file, setFile] = useState<File>()
  const [score, setScore] = useState('')
  const [evidence, setEvidence] = useState('')
  const [preview, setPreview] = useState<Preview>()
  const [error, setError] = useState('')
  const [percent, setPercent] = useState<number>()
  const previous = useRef<RequestIdentity>(undefined)
  const controller = useRef<AbortController>(undefined)
  const busy = percent !== undefined
  const source = originals.find(item => item.id === sourceId && available(item) &&
    item.group_id === groupId && item.prompt_item_id === promptId)
  const local = preview?.file === file ? preview : undefined
  const sizeError = source?.width && source.height && local?.width &&
    (local.width !== source.width || local.height !== source.height)
    ? t('修复图尺寸须与来源图一致（{0} × {1}）。', source.width, source.height) : ''
  const problem = (file && repairFileError(file)) || local?.error || sizeError
  const ready = !blocked && !busy && !!source && !!local?.width && !problem &&
    !!score.trim() && Number(score) >= 0 && Number(score) <= 100

  useEffect(() => {
    if (!file || repairFileError(file)) return
    const url = URL.createObjectURL(file)
    setPreview({ file, url })
    return () => URL.revokeObjectURL(url)
  }, [file])
  useEffect(() => () => controller.current?.abort(), [])

  async function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!ready || !file || !source || controller.current) return
    const { form, identity } = repairForm(file, {
      prompt_item_id: promptId, source_candidate_id: source.id, expected_revision: review.revision,
      score: Number(score), evidence,
    }, previous.current)
    previous.current = identity
    const uploadController = new AbortController()
    controller.current = uploadController
    setError('')
    setPercent(0)
    setBusy(true)
    try {
      await upload<Candidate>(groupPath(groupId) + '/repairs', form, uploadController.signal, setPercent)
      onSaved()
    } catch (failure) {
      if (!uploadController.signal.aborted) setError(describeError(failure, t('上传修复图失败，请重试。')))
    } finally {
      controller.current = undefined
      setBusy(false)
      setPercent(undefined)
    }
  }

  return (
    <Dialog title={t('添加修复图')} titleIcon={ImagePlus} busy={busy} onClose={onClose} className="pref-repair-dialog">
      <form onSubmit={submit}>
        <fieldset className="dialog-body" disabled={busy}>
          <p className="field-help">{t('修复图会作为本条提示词的新候选，保留原图。仅使用人工评分，与原图一起参与导出配对。')}</p>
          <label className="field">
            {t('来源候选图')}
            <select value={sourceId} required onChange={event => { setSourceId(event.target.value); setError('') }}>
              <option value="">{t('选择被修复的原图')}</option>
              {originals.map((item, index) => (
                <option key={item.id} value={item.id} disabled={!available(item)}>
                  {t('候选 {0}', index + 1)}{item.width && item.height ? ' · ' + item.width + ' × ' + item.height : ''}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            {t('本地修复图')}
            <input required type="file" accept="image/png,image/jpeg,image/webp,.png,.jpg,.jpeg,.webp"
              onChange={event => {
                previous.current = undefined
                setFile(event.target.files?.[0])
                setError('')
              }} />
            <span className="field-help">{t('PNG、JPEG 或 WebP，最大 16 MiB。须为无透明区域的静态图片，尺寸与来源图一致。')}</span>
          </label>
          {(source || local) && (
            <div className="pref-repair-compare">
              <figure>
                {source && <Thumbnail type="preference_candidate" id={source.id} alt={t('来源候选图')} />}
                <figcaption>{t('来源候选图')}</figcaption>
              </figure>
              <figure>
                {local && !local.error && <img key={local.url} src={local.url} alt={t('本地修复图')}
                  onLoad={({ currentTarget: image }) => setPreview({ ...local, width: image.naturalWidth, height: image.naturalHeight })}
                  onError={() => setPreview({ ...local, error: t('无法读取修复图，请选择其他文件。') })} />}
                <figcaption>{t('本地修复图')}{local?.width && ' · ' + local.width + ' × ' + local.height}</figcaption>
              </figure>
            </div>
          )}
          {problem && <Notice>{problem}</Notice>}
          <label className="field">
            {t('修复图评分（0–100）')}
            <input required type="number" min="0" max="100" step="any" inputMode="decimal" value={score}
              onChange={event => setScore(event.target.value)} />
          </label>
          <label className="field">
            {t('评分依据（可选）')}
            <textarea rows={2} maxLength={2000} value={evidence} onChange={event => setEvidence(event.target.value)} />
          </label>
          {blocked && <Notice>{t('请在原图全部就绪且评分结束后添加修复图。')}</Notice>}
          {error && <Notice>{error}</Notice>}
        </fieldset>
        <footer className="dialog-actions">
          <button type="button" className="button secondary" onClick={onClose} disabled={busy}>{t('取消')}</button>
          <button type="submit" className="button primary" disabled={!ready}>
            {busy && <LoaderCircle className="spin" size={15} />}
            {percent === undefined ? t('上传并保存评分') : t('正在上传 {0}%', percent)}
          </button>
        </footer>
      </form>
    </Dialog>
  )
}
