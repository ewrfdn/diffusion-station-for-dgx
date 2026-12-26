import { useEffect, useState, type SubmitEvent } from 'react'
import { GitCompareArrows, LoaderCircle, PackageOpen } from 'lucide-react'
import { describeError } from '../api'
import { Dialog, formatDate, Notice, StatePanel } from '../components'
import { t } from '../i18n'
import {
  exportPreferenceDataset, listPreferenceSources, matchesPreferencePreview, maxPreferenceGroups,
  previewPreferenceDataset, samePreferenceModel,
  type PreferenceExport, type PreferencePreview, type PreferenceSource,
} from './preferenceDatasets'

interface Props {
  onClose: () => void
  onExported: (result: PreferenceExport) => void
}

interface GroupPickerProps {
  groups: PreferenceSource[]
  selected: string[]
  onChange: (ids: string[]) => void
}

export function PreferenceGroupPicker({ groups, selected, onChange }: GroupPickerProps) {
  const chosen = groups.filter(g => selected.includes(g.id))
  const mixed = new Set(chosen.map(g => g.lora_weight ? g.lora_sha256 : null)).size > 1
  return (
    <div className="field">
      <div className="field-label-row">
        <span>{t('DPO 素材组')} · {t('已选 {0} 个', selected.length)}</span>
        <button type="button" className="button-reset text-link" disabled={!selected.length}
          onClick={() => onChange([])}>{t('清空选择')}</button>
      </div>
      <p className="field-help">{t('最多合并 {0} 个基模版本相同的素材组。每组独立配对，不跨组比较图片。', maxPreferenceGroups)}</p>
      <div className="training-checklist dpo-sources" role="group" aria-label={t('DPO 素材组')}>
        {groups.map(g => {
          const checked = selected.includes(g.id)
          const mismatch = !checked && chosen.length > 0 && !samePreferenceModel(chosen[0], g)
          return (
            <label className="training-check-row" key={g.id}>
              <input type="checkbox" checked={checked} value={g.id}
                disabled={mismatch || (!checked && selected.length >= maxPreferenceGroups)}
                onChange={() => onChange(checked ? selected.filter(id => id !== g.id) : [...selected, g.id])} />
              <span>
                <strong>{g.set_name}</strong>
                <span>{g.lora_weight
                  ? [g.lora_name, `LoRA ${g.lora_weight}`, g.lora_sha256?.slice(0, 8)].filter(Boolean).join(' · ')
                  : t('基模 (0)')}</span>
                <span className="field-help">{formatDate(g.created_at)} · {g.id}</span>
              </span>
              <span className="dpo-source-count">{mismatch ? t('基模版本不同')
                : g.pair_count === 1 ? t('1 对') : t('{0} 对', g.pair_count)}</span>
            </label>
          )
        })}
      </div>
      {chosen.length > 1 && <p className="field-help">{t('使用合并数据集训练时，请选择原生 LoRA 检查点作为起点。')}</p>}
      {mixed && <p className="field-help scan-warning" role="status">
        {t('所选素材来自不同权重。混合画风或触发词可能削弱目标 LoRA 的风格，请核对各组的提示词和评分标准。')}
      </p>}
    </div>
  )
}

export function PreferencePreviewSummary({ preview }: { preview: PreferencePreview }) {
  return (
    <div className="dpo-preview" role="status">
      <strong>{preview.pair_count === 1 ? t('1 对 · 2 张图') : t('{0} 对 · {1} 张图', preview.pair_count, preview.sample_count)}</strong>
      <span>{t('共 {0} 条提示词 · 完整评分 {1} 条 · 图片不足或评分不完整 {2} 条', preview.prompt_count, preview.scored_count, preview.incomplete_count)}</span>
      <span>{t('全同分跳过 {0} 条 · 沿用历史人工配对 {1} 条', preview.tied_count, preview.legacy_count)}</span>
    </div>
  )
}

export default function PreferenceExportDialog({ onClose, onExported }: Props) {
  const [groups, setGroups] = useState<PreferenceSource[] | null>(null)
  const [selected, setSelected] = useState<string[]>([])
  const [customName, setCustomName] = useState<string | null>(null)
  const [shardMB, setShardMB] = useState('768')
  const [preview, setPreview] = useState<PreferencePreview | null>(null)
  const [refresh, setRefresh] = useState(0)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const source = groups?.find(g => g.id === selected[0])
  const name = customName ?? (source ? (selected.length > 1
    ? t('DPO 合并 · {0} 组 · {1}', selected.length, source.set_name)
    : `${source.set_name} · DPO · ${source.lora_weight}`).slice(0, 120) : '')

  useEffect(() => {
    const controller = new AbortController()
    listPreferenceSources(controller.signal).then(items => {
      if (controller.signal.aborted) return
      setGroups(items)
      setSelected(previous => {
        if (!previous.length) return items.length === 1 ? [items[0].id] : []
        // Never silently substitute another group if one disappeared during a refresh.
        return previous.every(id => items.some(g => g.id === id)) ? [...previous] : []
      })
    }).catch(failure => {
      if (!controller.signal.aborted) setError(describeError(failure, t('加载素材组失败')))
    })
    return () => controller.abort()
  }, [refresh])

  useEffect(() => {
    if (!selected.length || !groups) return
    const controller = new AbortController()
    previewPreferenceDataset(selected, controller.signal).then(plan => {
      if (controller.signal.aborted) return
      if (matchesPreferencePreview(plan, selected)) setPreview(plan)
      else setError(t('预览与所选素材组不一致，请重新预览。'))
    }).catch(failure => {
      if (!controller.signal.aborted) setError(describeError(failure, t('质检预览失败')))
    })
    return () => controller.abort()
  }, [groups, selected])

  const ready = !!preview?.pair_count && matchesPreferencePreview(preview, selected) && !!name.trim()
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
    <Dialog title={t('导出 DPO 数据集')} titleIcon={PackageOpen} className="training-wide-dialog" onClose={onClose} busy={busy}>
      <form onSubmit={submit}>
        <fieldset className="dialog-body" disabled={busy}>
          {error && <Notice>{error}</Notice>}
          {!!groups?.length && <PreferenceGroupPicker groups={groups} selected={selected} onChange={ids => {
            setSelected(ids)
            setPreview(null)
            setError('')
          }} />}
          {source && (
            <>
              {preview && <PreferencePreviewSummary preview={preview} />}
              <div className="training-two-col">
                <label className="field">{t('数据集名称')}
                  <input value={name} onChange={e => setCustomName(e.target.value)} required maxLength={120} />
                </label>
                <label className="field">{t('分片大小（MB）')}
                  <input type="number" value={shardMB} onChange={e => setShardMB(e.target.value)} required min="1" max="4096" />
                </label>
              </div>
              <p className="field-help">{t('同一提示词的原图和修复图合计至少 2 张。全部评分后取最高分和最低分各一张，并列时取第一张，全同分则跳过。无评分时可沿用历史人工配对。')}</p>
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
