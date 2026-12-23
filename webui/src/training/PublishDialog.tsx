import { t } from '../i18n'
import { useRef, useState, type SubmitEvent } from 'react'
import { Dialog, Notice } from '../components'
import { ApiError, request, describeError } from '../api'
import { canPublishJob, isResuming, type Checkpoint, type TrainJob } from './jobs'
import type { ModelProfile } from './types'
import { QwenLicense } from './GenerationFields'

interface PublishProps {
  job: TrainJob
  profile?: ModelProfile
  checkpoint: Checkpoint
  onClose: () => void
  onRefresh: () => void
  onPublished: () => void
}

export default function PublishDialog({ job, profile, checkpoint, onClose, onRefresh, onPublished }: PublishProps) {
  const submitting = useRef(false)
  const [busy, setBusy] = useState(false)
  const supported = canPublishJob(job, profile)
  const blocked = !supported || !!checkpoint.published_once || !!checkpoint.is_pruned || isResuming(job)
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
    if (submitting.current || blocked) return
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
    submitting.current = true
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
      onPublished()
    } catch (failure) {
      setError(describeError(failure, t('发布正式 LoRA 失败')))
      if (failure instanceof ApiError && failure.status === 409) onRefresh()
    } finally {
      submitting.current = false
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('发布正式 LoRA（Step {0}）', checkpoint.step)} onClose={onClose} busy={busy}>
      <form onSubmit={submitPublish}>
        <fieldset disabled={busy || blocked} className="dialog-body">
          <p className="field-help">{t('每个 Checkpoint 只能发布一次。发布后将保留该权重，原训练任务将无法删除。')}</p>
          {job.model_profile_id === 'qwen_image_21' && (
            <div className="field">
              <span>{profile?.display_name} · {job.model_id}</span>
              <span className="field-help">{t('发布时转换为 ComfyUI 格式，原生 Checkpoint 保留供训练和评测使用。')}</span>
              <QwenLicense />
            </div>
          )}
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
        {blocked ? <Notice>{!supported ? t('当前插件或原任务的权重格式不支持发布。') : checkpoint.published_once ? t('该 Checkpoint 已发布过 LoRA，不能重复发布')
          : checkpoint.is_pruned ? t('已清理') : t('原地续训结束后可发布。')}</Notice> : error && <Notice>{error}</Notice>}
        <div className="dialog-actions">
          <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
          <button className="button primary" type="submit" disabled={busy || blocked}>{busy ? t('发布中…') : t('确认发布')}</button>
        </div>
      </form>
    </Dialog>
  )
}
