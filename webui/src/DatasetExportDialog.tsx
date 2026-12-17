import { t } from './i18n'
import { useState, type SubmitEvent } from 'react'
import { Eye, PackageOpen } from 'lucide-react'
import { describeError, request } from './api'
import { Dialog, digits, formatBytes, Notice } from './components'
import { canExportCollection } from './datasetSources'
import type { CaptionCollection } from './tasks.types'
import type { ExportedDataset } from './training/types'

interface ExportDialogProps {
  collections: CaptionCollection[]
  initialCollectionIds?: string[]
  onClose: () => void
  onExported: (dataset: ExportedDataset) => void
}

interface DatasetPreview {
  preview_snapshot_id: string
  valid_count: number
  estimated_total_bytes: number
  rejected_counts: Record<string, number>
  sample_preview: {
    image_path: string
    width: number
    height: number
    ext: string
    caption: string
  }[]
}

export default function DatasetExportDialog({
  collections,
  initialCollectionIds = [],
  onClose,
  onExported,
}: ExportDialogProps) {
  const [pending, setPending] = useState<'preview' | 'export' | null>(null)
  const busy = pending !== null
  const [error, setError] = useState('')
  const [customName, setCustomName] = useState<string | null>(null)
  const [exportForm, setExportForm] = useState({
    collection_ids: [...initialCollectionIds],
    trigger_word: '',
    blacklist_text: '',
    target_shard_mb: '768',
  })
  const [preview, setPreview] = useState<DatasetPreview | null>(null)
  const [choosing, setChoosing] = useState(initialCollectionIds.length === 0)

  function toggleCollection(id: string) {
    setPreview(null)
    setExportForm((cur) => ({
      ...cur,
      collection_ids: cur.collection_ids.includes(id)
        ? cur.collection_ids.filter((item) => item !== id)
        : [...cur.collection_ids, id],
    }))
  }

  const sources = {
    collection_ids: exportForm.collection_ids,
    filter_rules: {
      trigger_word: exportForm.trigger_word,
      min_caption_chars: 8,
      max_caption_chars: 4000,
      blacklist_words: exportForm.blacklist_text
        .split(/[\n,，]/)
        .map((s) => s.trim())
        .filter(Boolean),
    },
  }

  const fromGallery = initialCollectionIds.length > 0
  const selectedIds = new Set(sources.collection_ids)
  const available = collections.filter(item => item.status === 'active')
  const selectedCollections = available.filter(item => selectedIds.has(item.id) && canExportCollection(item))
  const sourceChanged = selectedIds.size !== selectedCollections.length
  const hasSource = !sourceChanged && selectedIds.size > 0
  const merge = selectedIds.size > 1
  const displayName = customName ?? (!fromGallery || !hasSource ? ''
    : merge ? t('合并标注_{0}个集合', selectedIds.size) : `${selectedCollections[0].name}_dataset`)

  function reselect() {
    setPreview(null)
    setError('')
    setExportForm({ ...exportForm, collection_ids: selectedCollections.map(item => item.id) })
    setChoosing(true)
  }

  async function runPreview() {
    if (busy || !hasSource) return
    setPreview(null)
    setPending('preview')
    setError('')
    try {
      const res = await request<DatasetPreview>('/training/datasets/preview', {
        method: 'POST',
        body: sources,
      })
      setPreview(res)
    } catch (failure) {
      setError(describeError(failure, t('质检预览失败')))
    } finally {
      setPending(null)
    }
  }

  async function runExport(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || !displayName.trim() || !hasSource || preview?.valid_count === 0) return
    setPending('export')
    setError('')
    try {
      const exported = await request<ExportedDataset>('/training/datasets/export', {
        method: 'POST',
        body: {
          ...sources,
          display_name: displayName.trim(),
          preview_snapshot_id: preview?.preview_snapshot_id || null,
          target_shard_mb: Number(exportForm.target_shard_mb) || 768,
        },
      })
      onExported(exported)
    } catch (failure) {
      setError(describeError(failure, t('导出数据集失败')))
      setPending(null)
    }
  }

  return (
    <Dialog
      title={fromGallery ? (merge ? t('合并导出标注集合') : t('导出标注集合')) : t('导出训练集')}
      titleIcon={PackageOpen}
      className="training-wide-dialog dataset-export-dialog"
      onClose={onClose}
      busy={busy}
    >
      <form onSubmit={runExport}>
        <fieldset disabled={busy} className="dialog-body">
          {sourceChanged && (
            <Notice>
              <div className="training-inline-actions">
                {t('有 {0} 个集合已删除、为空或正在处理。', selectedIds.size - selectedCollections.length)}
                <button type="button" className="button secondary" onClick={reselect}>{t('移除不可用集合并重选')}</button>
              </div>
            </Notice>
          )}
          {error && <Notice>{error}</Notice>}
          {!choosing && (
            <div className="export-sources">
              <div className="export-source-heading">
                <strong>{t('已选 {0} 个集合', selectedCollections.length)}</strong>
                <span>{t('仅导出正常标注')}</span>
              </div>
              <ul>
                {selectedCollections.map(item => (
                  <li key={item.id} title={item.id}>
                    <span>{item.name}</span>
                    <code>{t('{0} 张', digits.format(item.active_total))}</code>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <label className="field">
            {t('数据集名称')}
            <input
              value={displayName}
              onChange={(e) => setCustomName(e.target.value)}
              placeholder={t('例如：二次元柔光画风_10k_v1')}
              maxLength={120}
              required
            />
          </label>

          {choosing && (
            <div className="field">
              <span>{t('标注集合 ')}<span className="field-help">{t('可多选，已选 {0} 个，仅导出正常标注', selectedIds.size)}</span></span>
              {available.length ? (
                <div className="training-checklist">
                  {available.map(item => (
                    <label className="training-check-row" key={item.id}>
                      <input type="checkbox"
                        checked={selectedIds.has(item.id)}
                        disabled={!selectedIds.has(item.id) && !canExportCollection(item)}
                        onChange={() => toggleCollection(item.id)}
                      />
                      <span className="export-task-option" title={item.id}>
                        <strong>{item.name}</strong>
                        <span className="muted">{t('{0} 张', digits.format(item.active_total))}</span>
                        {item.busy && <span className="export-task-tag warn">{t('任务进行中')}</span>}
                        {item.deleted_total > 0 && <span className="export-task-tag danger">{t('已软删 {0}', digits.format(item.deleted_total))}</span>}
                      </span>
                    </label>
                  ))}
                </div>
              ) : (
                <p className="field-help">{t('暂无可选集合，请前往 ')}<a href="#/caption-collections" className="text-link">{t('标注集合管理')}</a>{t(' 新建集合。')}</p>
              )}
            </div>
          )}

          <div className="training-two-col">
            <label className="field">
              {t('句首触发词（可选）')}
              <input
                value={exportForm.trigger_word}
                onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, trigger_word: e.target.value }) }}
                placeholder={t('例如：xyz_style，')}
              />
            </label>
            <label className="field">
              {t('分片大小（MB）')}
              <input
                type="number"
                min={1}
                max={4096}
                value={exportForm.target_shard_mb}
                onChange={(e) => setExportForm({ ...exportForm, target_shard_mb: e.target.value })}
              />
            </label>
          </div>

          <label className="field">
            {t('排除含以下词语的标注（逗号分隔）')}
            <input
              value={exportForm.blacklist_text}
              onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, blacklist_text: e.target.value }) }}
              placeholder={t('watermark, subtitle, 字幕')}
            />
          </label>

          <div className="training-inline-actions">
            <button className="button secondary" type="button" onClick={runPreview} disabled={busy || !hasSource} title={t('预览后锁定样本清单')}>
              <Eye size={16} aria-hidden="true" />{pending === 'preview' ? t('预览中…') : t('质检预览')}
            </button>
            {preview && !sourceChanged && (
              <span className="training-pill">
                {t('已锁定 {0} 张 · 约 {1}', digits.format(preview.valid_count), formatBytes(preview.estimated_total_bytes))}
              </span>
            )}
          </div>

          {preview && !sourceChanged && (
            <div className="training-preview-box">
              <div className="training-preview-stats">
                <span className={(preview.rejected_counts.soft_deleted ?? 0) > 0 ? 'preview-stat-soft-deleted' : ''}>
                  {t('已软删除 {0}', digits.format(preview.rejected_counts.soft_deleted ?? 0))}
                </span>
                <span>{t('过短/空标注：{0}', digits.format(preview.rejected_counts.empty_or_short_caption ?? 0))}</span>
                <span>{t('标注过长：{0}', digits.format(preview.rejected_counts.too_long_caption ?? 0))}</span>
                <span>{t('拒答/黑名单：{0}', digits.format(preview.rejected_counts.refusal_or_blacklist ?? 0))}</span>
                <span>{t('损坏/尺寸过小：{0}', digits.format(preview.rejected_counts.unreadable_or_small_image ?? 0))}</span>
                <span>{t('重复路径：{0}', digits.format(preview.rejected_counts.duplicate_path ?? 0))}</span>
              </div>
              {preview.sample_preview?.slice(0, 3).map((item) => (
                <div className="training-preview-item" key={item.image_path}>
                  <code>{item.width}×{item.height} {item.ext}</code>
                  <span>{item.caption}</span>
                </div>
              ))}
            </div>
          )}
        </fieldset>
        <div className="dialog-actions">
          <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
          <button
            className="button primary"
            type="submit"
            disabled={busy || !displayName.trim() || !hasSource || preview?.valid_count === 0}
          >
            {pending === 'export' ? t('导出中…') : merge ? t('合并打包 (.tar)') : t('导出 WebDataset (.tar)')}
          </button>
        </div>
      </form>
    </Dialog>
  )
}
