import { FileArchive, Film, FolderOpen, Upload, X } from 'lucide-react'
import { useId } from 'react'
import { formatBytes, Notice } from './components'
import { t } from './i18n'

export type CaptionSourceMode = 'directory' | 'archive'

export function archiveError(file: File) {
  if (!file.name.toLowerCase().endsWith('.zip')) return t('请选择一个 ZIP 压缩包')
  if (!file.size) return t('请选择一个非空的 ZIP 压缩包')
  if (file.size > 2 * 1024 ** 3) return t('ZIP 压缩包不能超过 2 GB')
  return ''
}

interface Props {
  mode: CaptionSourceMode
  source: { path: string; name?: string }
  archive: File | null
  busy: boolean
  onMode: (mode: CaptionSourceMode) => void
  onArchive: (file: File | null) => void
  onJob: () => void
  onDirectory: () => void
}

export function CaptionArchivePicker({ archive, busy, onArchive, help }: Pick<Props, 'archive' | 'busy' | 'onArchive'> & { help: string }) {
  const id = useId()
  const error = archive && archiveError(archive)
  return (
    <>
      <div className="caption-archive-row">
        <label className="caption-archive-picker">
          <input type="file" accept=".zip,application/zip,application/x-zip-compressed" title={archive?.name || t('选择 ZIP 文件')}
            aria-label={archive ? t('更换 ZIP 文件') : t('选择 ZIP 文件')} aria-describedby={`${id}-name ${id}-help`}
            disabled={busy} aria-invalid={!!error} onChange={event => {
              const file = event.currentTarget.files?.[0]
              if (file) onArchive(file)
              event.currentTarget.value = ''
            }} />
          <FileArchive size={21} aria-hidden="true" />
          <span className="caption-archive-name" id={`${id}-name`} aria-live="polite">
            {archive ? archive.name : t('选择 ZIP 文件或拖放到这里')}
          </span>
          {archive && <span className="field-help">{formatBytes(archive.size)}</span>}
        </label>
        {archive && (
          <button type="button" className="icon-button" aria-label={t('移除压缩包')} title={t('移除压缩包')}
            disabled={busy} onClick={() => onArchive(null)}><X size={17} aria-hidden="true" /></button>
        )}
      </div>
      <span className="field-help" id={`${id}-help`}>{help}</span>
      {error && <Notice>{error}</Notice>}
    </>
  )
}

export default function CaptionSourceField({ mode, source, archive, busy, onMode, onArchive, onJob, onDirectory }: Props) {
  return (
    <div className="field">
      <div className="caption-source-heading">
        <span id="caption-source-label">{t('图片来源')}</span>
        <div className="caption-source-switch" role="radiogroup" aria-labelledby="caption-source-label">
          <label>
            <input type="radio" name="caption-source" value="directory" checked={mode === 'directory'}
              disabled={busy} onChange={() => onMode('directory')} />
            <FolderOpen size={15} aria-hidden="true" />{t('服务器目录')}
          </label>
          <label>
            <input type="radio" name="caption-source" value="archive" checked={mode === 'archive'}
              disabled={busy} onChange={() => onMode('archive')} />
            <Upload size={15} aria-hidden="true" />{t('上传 ZIP')}
          </label>
        </div>
      </div>
      {mode === 'directory' ? (
        <>
          <div className="path-field caption-source">
            <input id="input-directory" aria-label={t('标注目录')} readOnly value={source.path} title={source.path}
              placeholder={t('选择图片目录（含子目录）')} aria-describedby="input-directory-help" />
            <button type="button" className="button secondary" disabled={busy} onClick={onJob}>
              <Film size={17} aria-hidden="true" />{t('选择任务')}
            </button>
            <button type="button" className="button secondary" disabled={busy} onClick={onDirectory}>
              <FolderOpen size={17} aria-hidden="true" />{t('选择目录')}
            </button>
          </div>
          <span className="field-help" id="input-directory-help">
            {source.name ? t('来自抽帧任务「{0}」。', source.name) : t('可选择已完成的抽帧任务，或浏览服务器上的图片文件夹。')}
            {source.path && t('标注将保存到所选集合。')}
          </span>
        </>
      ) : (
        <CaptionArchivePicker archive={archive} busy={busy} onArchive={onArchive}
          help={t('最大 2 GB。创建任务时自动上传并解压，标注所有子目录中的 JPG、JPEG、PNG 和 WebP 图片。')} />
      )}
    </div>
  )
}
