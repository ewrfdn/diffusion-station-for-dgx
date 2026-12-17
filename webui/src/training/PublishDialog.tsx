import { t } from '../i18n'
import { useState, type SubmitEvent } from 'react'
import { Dialog, Notice } from '../components'
import { request, describeError } from '../api'
import type { Checkpoint, TrainJob } from './jobs'

interface PublishProps {
  job: TrainJob
  checkpoint: Checkpoint
  onClose: () => void
  onRefresh: () => void
}

export default function PublishDialog({ job, checkpoint, onClose, onRefresh }: PublishProps) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [pubForm, setPubForm] = useState({
    name: job.display_name,
    version: `s${checkpoint.step}`,
    trigger_word: '',
    recommended_weight: '0.85',
    notes: t('源自 {0} Step {1}', job.id, checkpoint.step),
    link_to_comfyui: false,
  })

  async function submitPublish(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    const name = pubForm.name.trim()
    const version = pubForm.version.trim()
    if (!name || name.length > 120) {
      setError(t('资产名称需为 1 到 120 个字符。'))
      return
    }
    if (!version || version.length > 40) {
      setError(t('版本号需为 1 到 40 个字符。'))
      return
    }
    setBusy(true)
    setError('')
    try {
      await request('/loras/assets/publish', {
        method: 'POST',
        body: {
          checkpoint_id: checkpoint.id,
          name,
          version,
          trigger_word: pubForm.trigger_word || null,
          recommended_weight: pubForm.recommended_weight === '' ? 0.85 : Number(pubForm.recommended_weight),
          notes: pubForm.notes,
          link_to_comfyui: pubForm.link_to_comfyui,
        },
      })
      onClose()
      onRefresh()
    } catch (failure) {
      setError(describeError(failure, t('发布正式 LoRA 失败')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('发布正式 LoRA（Step {0}）', checkpoint.step)} onClose={onClose} busy={busy}>
      <form onSubmit={submitPublish}>
        <fieldset disabled={busy} className="dialog-body">
          <div className="training-two-col">
            <label className="field">
              {t('资产名称')}
              <input required maxLength={120} value={pubForm.name}
                onChange={(e) => setPubForm({ ...pubForm, name: e.target.value })} />
            </label>
            <label className="field">
              {t('版本号')}
              <input required maxLength={40} value={pubForm.version}
                onChange={(e) => setPubForm({ ...pubForm, version: e.target.value })} />
            </label>
          </div>
          <div className="training-two-col">
            <label className="field">
              {t('触发词')}
              <input placeholder={t('留空继承数据集触发词')} value={pubForm.trigger_word}
                onChange={(e) => setPubForm({ ...pubForm, trigger_word: e.target.value })} />
            </label>
            <label className="field">
              {t('推荐推理权重')}
              <input type="number" step="0.05" min={0} max={2} placeholder="0.85" value={pubForm.recommended_weight}
                onChange={(e) => setPubForm({ ...pubForm, recommended_weight: e.target.value })} />
            </label>
          </div>
          <label className="field">
            {t('评测笔记')}
            <textarea rows={2} value={pubForm.notes} onChange={(e) => setPubForm({ ...pubForm, notes: e.target.value })} />
          </label>
          <label className="training-check-row">
            <input
              type="checkbox"
              checked={pubForm.link_to_comfyui}
              onChange={(e) => setPubForm({ ...pubForm, link_to_comfyui: e.target.checked })}
            />
            <span>{t('同步到 ComfyUI')}</span>
          </label>
        </fieldset>
        {error && <Notice>{error}</Notice>}
        <div className="dialog-actions">
          <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
          <button className="button primary" type="submit" disabled={busy}>{busy ? t('发布中…') : t('确认发布')}</button>
        </div>
      </form>
    </Dialog>
  )
}
