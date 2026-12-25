import { useEffect, useState, type SubmitEvent } from 'react'
import { GitCompareArrows, LoaderCircle, PackageOpen } from 'lucide-react'
import { describeError } from '../api'
import { Dialog, formatDate, Notice, StatePanel } from '../components'
import { t } from '../i18n'
import {
  exportPreferenceDataset, listPreferenceSources, previewPreferenceDataset,
  type PreferenceExport, type PreferencePreview, type PreferenceSource,
} from './preferenceDatasets'

interface Props {
  onClose: () => void
  onExported: (result: PreferenceExport) => void
}

export function PreferencePreviewSummary({ preview }: { preview: PreferencePreview }) {
  return (
    <div className="dpo-preview" role="status">
      <strong>{preview.pair_count === 1 ? t('1 对 · 2 张图') : t('{0} 对 · {1} 张图', preview.pair_count, preview.sample_count)}</strong>
      <span>{t('共 {0} 条提示词 · 完整评分 {1} 条 · 评分不完整 {2} 条', preview.prompt_count, preview.scored_count, preview.incomplete_count)}</span>
      <span>{t('全同分跳过 {0} 条 · 沿用历史人工配对 {1} 条', preview.tied_count, preview.legacy_count)}</span>
    </div>
  )
}

export default function PreferenceExportDialog({ onClose, onExported }: Props) {
  const [groups, setGroups] = useState<PreferenceSource[] | null>(null)
  const [selected, setSelected] = useState('')
  const [customName, setCustomName] = useState<string | null>(null)
  const [shardMB, setShardMB] = useState('768')
  const [preview, setPreview] = useState<PreferencePreview | null>(null)
  const [refresh, setRefresh] = useState(0)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const source = groups?.find(g => g.id === selected) ?? groups?.[0]
  const groupId = source?.id
  const name = customName ?? (source ? `${source.set_name} · DPO · ${source.lora_weight}`.slice(0, 120) : '')

  useEffect(() => {
    const controller = new AbortController()
    listPreferenceSources(controller.signal).then(items => {
      if (!controller.signal.aborted) setGroups(items)
    }).catch(failure => {
      if (!controller.signal.aborted) setError(describeError(failure, t('加载素材组失败')))
    })
    return () => controller.abort()
  }, [refresh])

  useEffect(() => {
    if (!groupId) return
    const controller = new AbortController()
    previewPreferenceDataset(groupId, controller.signal).then(plan => {
      if (!controller.signal.aborted) setPreview(plan)
    }).catch(failure => {
      if (!controller.signal.aborted) setError(describeError(failure, t('质检预览失败')))
    })
    return () => controller.abort()
  }, [groupId])

  const ready = !!preview?.pair_count && preview.group_id === groupId && !!name.trim()
  async function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!ready || busy || !preview) return
    setBusy(true)
    setError('')
    try {
      onExported(await exportPreferenceDataset(preview, name, Number(shardMB)))
    } catch (failure) {
      setError(describeError(failure, t('导出数据集失败')))
      setPreview(null)
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('导出 DPO 数据集')} titleIcon={PackageOpen} onClose={onClose} busy={busy}>
      <form onSubmit={submit}>
        <fieldset className="dialog-body" disabled={busy}>
          {error && <Notice>{error}</Notice>}
          {source && (
            <>
              <label className="field">
                {t('DPO 素材组')}
                <select value={groupId} onChange={e => {
                  setSelected(e.target.value)
                  setPreview(null)
                  setCustomName(null)
                  setError('')
                }}>
                  {groups?.map(g => <option key={g.id} value={g.id}>
                    {g.set_name} · LoRA {g.lora_weight} · {g.pair_count === 1 ? t('1 对') : t('{0} 对', g.pair_count)} · {formatDate(g.created_at)} · {g.id}
                  </option>)}
                </select>
              </label>
              {preview && <PreferencePreviewSummary preview={preview} />}
              <label className="field">{t('数据集名称')}
                <input value={name} onChange={e => setCustomName(e.target.value)} required maxLength={120} />
              </label>
              <label className="field">{t('分片大小（MB）')}
                <input type="number" value={shardMB} onChange={e => setShardMB(e.target.value)} required min="1" max="4096" />
              </label>
              <p className="field-help">{t('同一提示词的原始候选图和修复图一起比较。全部评分后各取一张最高分图和最低分图。并列时按候选顺序取第一张，全同分则跳过。无评分时可沿用历史人工配对。')}</p>
            </>
          )}
          {!error && (!groups || (source && !preview)) && (
            <div className="inline-loading"><LoaderCircle className="spin" size={16} />{t('加载中…')}</div>
          )}
          {groups?.length === 0 && (
            <StatePanel icon={GitCompareArrows} title={t('暂无可导出的偏好对')}
              description={t('在「生图验证」中打开 DPO 素材组，为同一条提示词的所有候选图评分。至少两张图片分数不同才能配对。')}>
              <a className="text-link" href="#/training-validation">{t('前往生图验证')}</a>
            </StatePanel>
          )}
        </fieldset>
        <div className="dialog-actions">
          <button type="button" className="button secondary" disabled={busy} onClick={onClose}>{t('取消')}</button>
          {error || groups?.length === 0 || preview?.pair_count === 0 ? (
            <button type="button" className="button secondary" onClick={() => {
              setGroups(null)
              setPreview(null)
              setError('')
              setRefresh(n => n + 1)
            }}>{t('重新预览')}</button>
          ) : (
            <button type="submit" className="button primary" disabled={busy || !ready}>
              {busy ? t('导出中…') : t('导出 DPO 数据集')}
            </button>
          )}
        </div>
      </form>
    </Dialog>
  )
}
