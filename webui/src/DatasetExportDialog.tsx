import { useState, type SubmitEvent } from 'react'
import { Eye, FolderOpen, PackageOpen } from 'lucide-react'
import { describeError, request } from './api'
import { basename, Dialog, digits, formatBytes, Notice } from './components'
import { canExportCollection } from './datasetSources'
import type { Task } from './tasks.types'
import type { ExportedDataset } from './training/types'

interface ExportDialogProps {
  captionTasks?: Task[]
  initialTaskIds?: string[]
  initialDisplayName?: string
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
  captionTasks = [],
  initialTaskIds = [],
  initialDisplayName = '',
  onClose,
  onExported,
}: ExportDialogProps) {
  const [pending, setPending] = useState<'preview' | 'export' | null>(null)
  const busy = pending !== null
  const [error, setError] = useState('')
  const [exportForm, setExportForm] = useState({
    display_name: initialDisplayName,
    source_task_ids: [...initialTaskIds],
    source_dirs_text: '',
    trigger_word: '',
    blacklist_text: '',
    target_shard_mb: '768',
  })
  const [preview, setPreview] = useState<DatasetPreview | null>(null)

  function toggleTaskId(id: string) {
    setPreview(null)
    setExportForm((cur) => ({
      ...cur,
      source_task_ids: cur.source_task_ids.includes(id)
        ? cur.source_task_ids.filter((item) => item !== id)
        : [...cur.source_task_ids, id],
    }))
  }

  const sources = {
    source_task_ids: exportForm.source_task_ids,
    source_dirs: exportForm.source_dirs_text.split('\n').map((path) => path.trim()).filter(Boolean),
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

  const fromGallery = initialTaskIds.length > 0
  const selectedIds = new Set(sources.source_task_ids)
  const selectedTasks = captionTasks.filter((task) => selectedIds.has(task.id) && canExportCollection(task))
  const sourceChanged = selectedIds.size !== selectedTasks.length
  const hasSource = !sourceChanged && (selectedIds.size > 0 || sources.source_dirs.length > 0)
  const merge = selectedIds.size + sources.source_dirs.length > 1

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
      setError(describeError(failure, '质检预览失败'))
    } finally {
      setPending(null)
    }
  }

  async function runExport(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || !exportForm.display_name.trim() || !hasSource || preview?.valid_count === 0) return
    setPending('export')
    setError('')
    try {
      const exported = await request<ExportedDataset>('/training/datasets/export', {
        method: 'POST',
        body: {
          ...sources,
          display_name: exportForm.display_name.trim(),
          preview_snapshot_id: preview?.preview_snapshot_id || null,
          target_shard_mb: Number(exportForm.target_shard_mb) || 768,
        },
      })
      onExported(exported)
    } catch (failure) {
      setError(describeError(failure, '导出数据集失败'))
      setPending(null)
    }
  }

  const directoryField = (
    <label className="field">
      <span><FolderOpen size={14} aria-hidden="true" /> 图片目录（每行一个绝对路径）</span>
      <textarea
        rows={2}
        value={exportForm.source_dirs_text}
        onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, source_dirs_text: e.target.value }) }}
        placeholder="/path/to/datasets/anime_frames_01"
        spellCheck={false}
      />
    </label>
  )

  return (
    <Dialog
      title={fromGallery ? (merge ? '合并导出标注集合' : '导出标注集合') : '导出训练集'}
      titleIcon={PackageOpen}
      className="training-wide-dialog dataset-export-dialog"
      onClose={onClose}
      busy={busy}
    >
      <form onSubmit={runExport}>
        <fieldset disabled={busy} className="dialog-body">
          {sourceChanged && <Notice>所选集合已变更或正在处理，请重新选择。</Notice>}
          {error && <Notice>{error}</Notice>}
          {fromGallery && (
            <div className="export-sources">
              <div className="export-source-heading">
                <strong>已选 {selectedIds.size} 个集合</strong>
                <span>跳过已软删除文件</span>
              </div>
              <ul>
                {selectedTasks.map((task) => (
                  <li key={task.id} title={`${task.input_dir} · ${task.id}`}>
                    <span>{basename(task.input_dir)}</span>
                    <code>{task.id.slice(0, 8)}</code>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <label className="field">
            数据集名称
            <input
              value={exportForm.display_name}
              onChange={(e) => setExportForm({ ...exportForm, display_name: e.target.value })}
              placeholder="例如：二次元柔光画风_10k_v1"
              maxLength={120}
              required
            />
          </label>

          {!fromGallery && (
            <div className="field">
              <span>标注任务（跳过已软删除文件）</span>
              {captionTasks.length ? (
                <div className="training-checklist">
                  {captionTasks.map((t) => {
                    const deletedCount = t.summary?.deleted ?? 0
                    return (
                      <label className="training-check-row" key={t.id}>
                        <input
                          type="checkbox"
                          checked={exportForm.source_task_ids.includes(t.id)}
                          onChange={() => toggleTaskId(t.id)}
                        />
                        <span className="export-task-option">
                          <strong>{basename(t.input_dir)}</strong>
                          <code>{t.id.slice(0, 8)}</code>
                          <span className="muted" title={t.input_dir}>{t.input_dir}</span>
                          {t.status === 'failed' && <span className="export-task-tag warn">部分失败</span>}
                          {deletedCount > 0 && <span className="export-task-tag danger">已软删 {digits.format(deletedCount)}</span>}
                        </span>
                      </label>
                    )
                  })}
                </div>
              ) : (
                <p className="field-help">暂无任务，可直接填写含同名 .json 的图片目录。</p>
              )}
            </div>
          )}

          {fromGallery ? (
            <details className="export-extra">
              <summary>添加图片目录{sources.source_dirs.length > 0 && `（${sources.source_dirs.length}）`}</summary>
              {directoryField}
            </details>
          ) : directoryField}

          <div className="training-two-col">
            <label className="field">
              句首触发词（可选）
              <input
                value={exportForm.trigger_word}
                onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, trigger_word: e.target.value }) }}
                placeholder="例如：xyz_style，"
              />
            </label>
            <label className="field">
              分片大小（MB）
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
            排除含以下词语的标注（逗号分隔）
            <input
              value={exportForm.blacklist_text}
              onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, blacklist_text: e.target.value }) }}
              placeholder="watermark, subtitle, 字幕"
            />
          </label>

          <div className="training-inline-actions">
            <button className="button secondary" type="button" onClick={runPreview} disabled={busy || !hasSource} title="预览后锁定样本清单">
              <Eye size={16} aria-hidden="true" />{pending === 'preview' ? '预览中…' : '质检预览'}
            </button>
            {preview && !sourceChanged && (
              <span className="training-pill">
                已锁定 {digits.format(preview.valid_count)} 张 · 约 {formatBytes(preview.estimated_total_bytes)}
              </span>
            )}
          </div>

          {preview && !sourceChanged && (
            <div className="training-preview-box">
              <div className="training-preview-stats">
                <span className={(preview.rejected_counts.soft_deleted ?? 0) > 0 ? 'preview-stat-soft-deleted' : ''}>
                  已软删除 {digits.format(preview.rejected_counts.soft_deleted ?? 0)}
                </span>
                <span>缺 JSON：{digits.format(preview.rejected_counts.missing_sidecar ?? 0)}</span>
                <span>JSON 无效：{digits.format(preview.rejected_counts.invalid_sidecar ?? 0)}</span>
                <span>过短/空标注：{digits.format(preview.rejected_counts.empty_or_short_caption ?? 0)}</span>
                <span>拒答/黑名单：{digits.format(preview.rejected_counts.refusal_or_blacklist ?? 0)}</span>
                <span>损坏/尺寸过小：{digits.format(preview.rejected_counts.unreadable_or_small_image ?? 0)}</span>
                <span>重复路径：{digits.format(preview.rejected_counts.duplicate_path ?? 0)}</span>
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
          <button className="button secondary" type="button" onClick={onClose} disabled={busy}>取消</button>
          <button
            className="button primary"
            type="submit"
            disabled={busy || !exportForm.display_name.trim() || !hasSource || preview?.valid_count === 0}
          >
            {pending === 'export' ? '导出中…' : fromGallery && merge ? '合并打包 (.tar)' : '导出 WebDataset (.tar)'}
          </button>
        </div>
      </form>
    </Dialog>
  )
}
