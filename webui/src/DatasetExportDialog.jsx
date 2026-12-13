import { useState } from 'react'
import { Eye, FolderOpen } from 'lucide-react'
import { describeError, request } from './api.js'
import { basename, Dialog, digits, Notice } from './components.jsx'

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let idx = 0
  let val = Number(bytes)
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024
    idx += 1
  }
  return `${val.toFixed(val >= 100 || idx === 0 ? 0 : 1)} ${units[idx]}`
}

export default function DatasetExportDialog({
  captionTasks = [],
  initialTaskIds = [],
  initialDisplayName = '',
  onClose,
  onExported,
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [exportForm, setExportForm] = useState({
    display_name: initialDisplayName,
    source_task_ids: [...initialTaskIds],
    source_dirs_text: '',
    trigger_word: '',
    min_caption_chars: 8,
    max_caption_chars: 4000,
    blacklist_text: '',
    target_shard_mb: 768,
  })
  const [preview, setPreview] = useState(null)

  function toggleTaskId(id) {
    setPreview(null)
    setExportForm((cur) => ({
      ...cur,
      source_task_ids: cur.source_task_ids.includes(id)
        ? cur.source_task_ids.filter((item) => item !== id)
        : [...cur.source_task_ids, id],
    }))
  }

  function buildFilterRules() {
    return {
      trigger_word: exportForm.trigger_word,
      min_caption_chars: Number(exportForm.min_caption_chars) || 8,
      max_caption_chars: Number(exportForm.max_caption_chars) || 4000,
      blacklist_words: exportForm.blacklist_text
        .split(/[\n,，]/)
        .map((s) => s.trim())
        .filter(Boolean),
    }
  }

  function parsedSourceDirs() {
    return exportForm.source_dirs_text
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean)
  }

  const hasSource = exportForm.source_task_ids.length > 0 || parsedSourceDirs().length > 0

  async function runPreview() {
    if (busy || !hasSource) return
    setBusy(true)
    setError('')
    try {
      const res = await request('/training/datasets/preview', {
        method: 'POST',
        body: {
          source_task_ids: exportForm.source_task_ids,
          source_dirs: parsedSourceDirs(),
          filter_rules: buildFilterRules(),
        },
      })
      setPreview(res)
    } catch (failure) {
      setError(describeError(failure, '质检预览失败'))
    } finally {
      setBusy(false)
    }
  }

  async function runExport(event) {
    event.preventDefault()
    if (busy || !exportForm.display_name.trim() || !hasSource) return
    setBusy(true)
    setError('')
    try {
      const exported = await request('/training/datasets/export', {
        method: 'POST',
        body: {
          display_name: exportForm.display_name.trim(),
          preview_snapshot_id: preview?.preview_snapshot_id || null,
          source_task_ids: exportForm.source_task_ids,
          source_dirs: parsedSourceDirs(),
          filter_rules: buildFilterRules(),
          target_shard_mb: Number(exportForm.target_shard_mb) || 768,
        },
      })
      onExported?.(exported)
    } catch (failure) {
      setError(describeError(failure, '导出数据集失败'))
      setBusy(false)
    }
  }

  return (
    <Dialog
      title="质检预览与导出训练文件（WebDataset .tar）"
      className="training-wide-dialog"
      onClose={onClose}
      busy={busy}
    >
      <form onSubmit={runExport}>
        <fieldset disabled={busy} className="dialog-body">
          {error && <Notice>{error}</Notice>}

          <p className="field-help">
            导出时以磁盘原图与同名 <code>.json</code> 为真源，并自动结合数据库查询结果过滤已软删除的标注文件，打包为无压缩 WebDataset <code>.tar</code> 训练分片。
          </p>

          <label className="field">
            数据集快照名称
            <input
              value={exportForm.display_name}
              onChange={(e) => setExportForm({ ...exportForm, display_name: e.target.value })}
              placeholder="例如：二次元柔光画风_10k_v1"
              required
            />
          </label>

          <div className="field">
            <span>选择自动标注任务（导出自动过滤任务内已软删除文件）</span>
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
              <p className="field-help">暂无可选的 image_caption 任务，可在下方直接填写含同名 .json 的磁盘目录。</p>
            )}
          </div>

          <label className="field">
            <span><FolderOpen size={14} aria-hidden="true" /> 附加磁盘目录（每行一个绝对路径，可选）</span>
            <textarea
              rows={2}
              value={exportForm.source_dirs_text}
              onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, source_dirs_text: e.target.value }) }}
              placeholder="/path/to/datasets/anime_frames_01"
              spellCheck={false}
            />
          </label>

          <div className="training-two-col">
            <label className="field">
              风格触发词（自动拼在句首，可选）
              <input
                value={exportForm.trigger_word}
                onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, trigger_word: e.target.value }) }}
                placeholder="例如：xyz_style，"
              />
            </label>
            <label className="field">
              单分片目标体积（MB）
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
            黑名单过滤词（逗号或换行分隔，命中整条剔除）
            <input
              value={exportForm.blacklist_text}
              onChange={(e) => { setPreview(null); setExportForm({ ...exportForm, blacklist_text: e.target.value }) }}
              placeholder="watermark, subtitle, 字幕"
            />
          </label>

          <div className="training-inline-actions">
            <button className="button secondary" type="button" onClick={runPreview} disabled={busy || !hasSource}>
              <Eye size={16} aria-hidden="true" />质检预览（锁定样本清单）
            </button>
            {preview && (
              <span className="training-pill">
                有效样本：{digits.format(preview.valid_count)} 张 · 约 {formatBytes(preview.estimated_total_bytes)}
              </span>
            )}
          </div>

          {preview && (
            <div className="training-preview-box">
              <div className="training-preview-stats">
                <span className={(preview.rejected_counts.soft_deleted ?? 0) > 0 ? 'preview-stat-soft-deleted' : ''}>
                  已软删除过滤：{digits.format(preview.rejected_counts.soft_deleted ?? 0)}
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
            disabled={busy || !exportForm.display_name.trim() || !hasSource}
          >
            {busy ? '打包导出中…' : '确认打包导出 .tar'}
          </button>
        </div>
      </form>
    </Dialog>
  )
}
