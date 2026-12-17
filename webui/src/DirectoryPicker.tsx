import { t } from './i18n'
import { Fragment, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type SubmitEvent } from 'react'
import { ArrowLeft, ArrowRight, ArrowUp, ChevronRight, FileBox, Folder, FolderOpen, HardDrive, Image as ImageIcon, LoaderCircle, Monitor, Pencil, X } from 'lucide-react'
import { describeError, request } from './api'
import { Dialog, formatBytes, Notice } from './components'

const FILE_EXT_PATTERNS = {
  image: /\.(jpe?g|png|webp|gif)$/i,
  safetensors: /\.safetensors$/i,
}

type DirectoryKind = 'input' | 'output'
type FileFilter = keyof typeof FILE_EXT_PATTERNS

interface DirectoryEntry {
  name: string
  path: string
  size: number | null
}

export interface DirectoryListing {
  path: string | null
  parent: string | null
  directories: DirectoryEntry[]
  files: DirectoryEntry[]
}

interface PickerProps {
  kind: DirectoryKind
  mode?: 'file' | 'directory'
  fileFilter?: FileFilter
  initialPath?: string
  title?: string
  onChoose: (path: string) => void
  onClose: () => void
}

interface Navigation {
  paths: Array<string | null>
  index: number
}

type Visit = Navigation | number
type DirectoryResult = { visit: Visit } & (
  | { directory: DirectoryListing; error?: never }
  | { directory?: never; error: string }
)

interface LocationsProps {
  entries: DirectoryEntry[]
  kind: DirectoryKind
  activeLocation: DirectoryEntry | null
  atHome: boolean
  onBrowse: (path: string | null) => void
}

function useDirectory(kind: DirectoryKind, path: string | null, visit: Visit | null, files: FileFilter | null) {
  const [result, setResult] = useState<DirectoryResult | null>(null)

  useEffect(() => {
    if (visit === null) return
    const controller = new AbortController()
    const query = new URLSearchParams({ kind })
    if (path) query.set('path', path)
    if (files) query.set('files', files)
    request<DirectoryListing>('/directories?' + query, { signal: controller.signal })
      .then((directory) => {
        if (!controller.signal.aborted) setResult({ visit, directory })
      })
      .catch((error) => {
        if (!controller.signal.aborted) {
          setResult({ visit, error: describeError(error, t('读取目录失败，请重试。')) })
        }
      })
    return () => controller.abort()
  }, [kind, path, visit, files])

  return result?.visit === visit ? result : null
}

function isWindowsPath(path: string) {
  return /^[A-Za-z]:[\\/]/.test(path) || path.startsWith('\\\\')
}

function filesystemRoot(path: string) {
  if (path.startsWith('/')) return '/'
  if (path.startsWith('\\\\')) {
    const parts = path.slice(2).split('\\')
    const count = parts[0] === '?' && /^unc$/i.test(parts[1]) ? 4 : 2
    const anchor = '\\\\' + parts.slice(0, count).join('\\')
    return parts.length > count ? anchor + '\\' : anchor
  }
  return /^[A-Za-z]:[\\/]/.test(path) ? path.slice(0, 3) : path
}

function parentOfFile(path: string, extRe: RegExp) {
  if (!path || !extRe.test(path)) return path
  const separator = isWindowsPath(path) ? '\\' : '/'
  const normalized = isWindowsPath(path) ? path.replaceAll('/', '\\') : path
  const idx = normalized.lastIndexOf(separator)
  if (idx < 0) return null
  const parent = normalized.slice(0, idx)
  if (isWindowsPath(path) && /^[A-Za-z]:$/.test(parent)) return parent + '\\'
  return parent || '/'
}

function insideLocation(path: string, root: string) {
  if (isWindowsPath(path)) {
    const normalize = (value: string) => value.replaceAll('/', '\\').replace(/\\+$/, '').toLowerCase()
    const current = normalize(path)
    const prefix = normalize(root)
    return current === prefix || current.startsWith(prefix + '\\')
  }
  return path === root || path.startsWith(root.replace(/\/+$/, '') + '/')
}

function closestLocation(path: string | null, entries: DirectoryEntry[]) {
  if (!path) return null
  return entries.reduce<DirectoryEntry | null>((closest, entry) => (
    insideLocation(path, entry.path) && (!closest || entry.path.length > closest.path.length)
      ? entry
      : closest
  ), null)
}

function isDrive({ path }: DirectoryEntry) {
  return path === filesystemRoot(path) && (path.startsWith('/') ? path === '/' : isWindowsPath(path))
}

function breadcrumbs(path: string | null, anchor: string | null, anchorName: string | null) {
  if (!path) return []
  if (!anchor) return [{ name: path, path }]
  const separator = isWindowsPath(path) ? '\\' : '/'
  let current = anchor
  const segments = path.slice(anchor.length).split(separator).filter(Boolean)
  return [
    { name: anchorName, path: anchor },
    ...segments.map((name) => {
      current += (current.endsWith(separator) ? '' : separator) + name
      return { name, path: current }
    }),
  ]
}

function PickerLocations({ entries, kind, activeLocation, atHome, onBrowse }: LocationsProps) {
  const shortcuts = entries.filter((entry) => !isDrive(entry))
  const drives = entries.filter(isDrive)

  return (
    <aside className="picker-sidebar" aria-label={t('服务器位置')}>
      <button className="picker-side-item" type="button" aria-current={atHome ? 'location' : undefined} onClick={() => onBrowse(null)}>
        <Monitor size={16} aria-hidden="true" /><span>{t('所有位置')}</span>
      </button>
      {[
        { label: kind === 'input' ? t('快捷位置') : t('可选目录'), entries: shortcuts, icon: Folder },
        { label: t('磁盘'), entries: drives, icon: HardDrive },
      ].map(({ label, entries: group, icon: Icon }, index) => group.length > 0 && (
        <div className="picker-side-group" key={index}>
          <div className="picker-side-label">{label}</div>
          {group.map((entry) => (
            <button
              key={entry.path}
              className="picker-side-item"
              type="button"
              title={entry.path}
              aria-current={entry === activeLocation ? 'location' : undefined}
              onClick={() => onBrowse(entry.path)}
            >
              <Icon size={16} aria-hidden="true" /><span>{entry.name}</span>
            </button>
          ))}
        </div>
      ))}
    </aside>
  )
}

export default function DirectoryPicker({ kind, mode = 'directory', fileFilter = 'image', initialPath, title, onChoose, onClose }: PickerProps) {
  const fileMode = mode === 'file'
  const isWeightFile = fileMode && fileFilter === 'safetensors'
  const extRe = FILE_EXT_PATTERNS[fileFilter]
  const startPath = fileMode ? parentOfFile(initialPath || '', extRe) : (initialPath || null)
  const [navigation, setNavigation] = useState<Navigation>(() => ({ paths: [startPath || null], index: 0 }))
  const [selectedFile, setSelectedFile] = useState(() => (fileMode && initialPath && extRe.test(initialPath) ? initialPath : null))
  const [rootAttempt, setRootAttempt] = useState(0)
  const [pathDraft, setPathDraft] = useState<string | null>(null)
  const editButton = useRef<HTMLButtonElement>(null)
  const addressTrail = useRef<HTMLElement>(null)
  const list = useRef<HTMLDivElement>(null)
  const { paths, index } = navigation
  const path = paths[index]
  const input = kind === 'input'
  const editing = pathDraft !== null
  const enteredPath = pathDraft?.startsWith('"') && pathDraft.endsWith('"') ? pathDraft.slice(1, -1) : pathDraft
  const roots = useDirectory(kind, null, rootAttempt, fileMode ? fileFilter : null)
  const loaded = useDirectory(kind, path, path === null ? null : navigation, fileMode ? fileFilter : null)
  const current = path === null ? roots : loaded
  const directory = current?.directory
  const locations = roots?.directory?.directories || []
  const selectedPath = directory?.path ?? null
  const activeLocation = closestLocation(selectedPath, locations)
  const anchor = selectedPath && (input ? filesystemRoot(selectedPath) : activeLocation?.path || selectedPath)
  const anchorName = input ? anchor : activeLocation?.name || anchor
  const crumbs = breadcrumbs(selectedPath || path, anchor, anchorName)
  const showPaths = path === null
  const fileEntries = fileMode ? (directory?.files || []) : []
  const emptyList = directory && directory.directories.length === 0 && fileEntries.length === 0

  useLayoutEffect(() => {
    const trail = addressTrail.current
    if (trail) trail.scrollLeft = trail.scrollWidth
  }, [path, selectedPath, anchor, editing])

  function browse(nextPath: string | null) {
    setPathDraft(null)
    if (fileMode) setSelectedFile(null)
    list.current?.scrollTo(0, 0)
    setNavigation((previous) => {
      if (previous.paths[previous.index] === nextPath) return { ...previous }
      return { paths: [...previous.paths.slice(0, previous.index + 1), nextPath], index: previous.index + 1 }
    })
  }

  function moveHistory(delta: -1 | 1) {
    setPathDraft(null)
    if (fileMode) setSelectedFile(null)
    list.current?.scrollTo(0, 0)
    setNavigation((previous) => ({ ...previous, index: previous.index + delta }))
  }

  function submitPath(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!enteredPath) return
    browse(enteredPath)
    restoreEditFocus()
  }

  function restoreEditFocus() {
    window.requestAnimationFrame(() => editButton.current?.focus())
  }

  function closeEditor() {
    setPathDraft(null)
    restoreEditFocus()
  }

  function cancelEdit(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key !== 'Escape') return
    event.preventDefault()
    closeEditor()
  }

  function retry() {
    if (path === null) setRootAttempt((previous) => previous + 1)
    else browse(path)
  }

  const dialogTitle = title || (fileMode ? (isWeightFile ? t('选择权重文件 (.safetensors)') : t('选择参考图片')) : (input ? t('选择输入目录') : t('选择输出目录')))
  const chosenValue = fileMode ? selectedFile : selectedPath
  const FileHeaderIcon = isWeightFile ? FileBox : ImageIcon

  return (
    <Dialog title={dialogTitle} titleIcon={fileMode ? FileHeaderIcon : FolderOpen} onClose={onClose} className="directory-dialog">
      <div className="picker-toolbar">
        <nav className="picker-nav" aria-label={t('目录导航')}>
          <button className="picker-control" type="button" aria-label={t('后退')} title={t('后退')} disabled={index === 0} onClick={() => moveHistory(-1)}>
            <ArrowLeft size={17} aria-hidden="true" />
          </button>
          <button className="picker-control" type="button" aria-label={t('前进')} title={t('前进')} disabled={index === paths.length - 1} onClick={() => moveHistory(1)}>
            <ArrowRight size={17} aria-hidden="true" />
          </button>
          <button className="picker-control" type="button" aria-label={t('上一级')} title={t('上一级')} disabled={!selectedPath} onClick={() => browse(directory?.parent ?? null)}>
            <ArrowUp size={17} aria-hidden="true" />
          </button>
        </nav>
        <div className="picker-address">
          {editing ? (
            <form className="picker-path-form" onSubmit={submitPath}>
              <input
                type="text"
                aria-label={t('服务器目录路径')}
                placeholder={t('输入或粘贴绝对路径')}
                value={pathDraft}
                autoComplete="off"
                autoCapitalize="none"
                spellCheck={false}
                autoFocus
                onChange={(event) => setPathDraft(event.target.value)}
                onKeyDown={cancelEdit}
              />
              <button className="button secondary" type="submit" disabled={!enteredPath}>{t('前往')}</button>
              <button className="picker-control picker-edit-cancel" type="button" aria-label={t('取消输入路径')} title={t('取消输入路径')} onClick={closeEditor}>
                <X size={16} aria-hidden="true" />
              </button>
            </form>
          ) : (
            <>
              <nav className="picker-crumbs" ref={addressTrail} aria-label={t('当前路径')}>
                {path === null ? <span className="picker-crumb" aria-current="location"><span>{t('所有位置')}</span></span> : (
                  <button className="picker-crumb" type="button" onClick={() => browse(null)}><span>{t('所有位置')}</span></button>
                )}
                {crumbs.map((crumb, crumbIndex) => (
                  <Fragment key={crumb.path}>
                    <ChevronRight className="picker-crumb-separator" size={14} aria-hidden="true" />
                    {crumbIndex === crumbs.length - 1 ? (
                      <span className="picker-crumb" title={crumb.path} aria-current="location"><span>{crumb.name}</span></span>
                    ) : (
                      <button className="picker-crumb" type="button" title={crumb.path} onClick={() => browse(crumb.path)}><span>{crumb.name}</span></button>
                    )}
                  </Fragment>
                ))}
              </nav>
              {input && (
                <button className="picker-control picker-edit" type="button" ref={editButton} onClick={() => setPathDraft(selectedPath || path || '')}>
                  <Pencil size={15} aria-hidden="true" /><span>{t('输入路径')}</span>
                </button>
              )}
            </>
          )}
        </div>
      </div>
      <div className="picker-workspace">
        <PickerLocations kind={kind} entries={locations} activeLocation={activeLocation} atHome={path === null} onBrowse={browse} />
        <section className="picker-content" aria-label={fileMode ? (isWeightFile ? t('服务器目录与权重文件') : t('服务器目录与图片')) : t('服务器目录')}>
          <div className={'picker-list-header' + (showPaths ? ' picker-has-paths' : '')}>
            <span>{t('名称')}</span>{showPaths && <span>{t('位置')}</span>}
          </div>
          <div className="picker-list" ref={list} tabIndex={-1} aria-busy={!current}>
            {!current && (
              <div className="picker-state" role="status">
                <LoaderCircle className="spin" size={21} aria-hidden="true" /><span>{t('正在读取目录…')}</span>
              </div>
            )}
            {current?.error && (
              <div className="picker-state picker-state-error">
                <Notice>{current.error}</Notice>
                <button className="button secondary" type="button" onClick={retry}>{t('重试')}</button>
              </div>
            )}
            {emptyList && (
              <div className="picker-state">
                <FolderOpen size={28} aria-hidden="true" />
                <span>{selectedPath ? (fileMode ? (isWeightFile ? t('没有下级文件夹或 .safetensors 权重文件') : t('没有下级文件夹或支持的图片')) : t('没有下级文件夹')) : t('没有可选目录')}</span>
              </div>
            )}
            {directory?.directories.map((entry) => (
              <button
                className={'picker-row' + (showPaths ? ' picker-has-paths' : '')}
                key={entry.path}
                type="button"
                title={entry.path}
                onClick={(event) => {
                  if (event.detail === 0) list.current?.focus()
                  browse(entry.path)
                }}
              >
                <span className="picker-row-name">
                  {showPaths && isDrive(entry) ? (
                    <HardDrive className="picker-drive-icon" size={19} aria-hidden="true" />
                  ) : (
                    <Folder className="picker-folder-icon" size={19} aria-hidden="true" />
                  )}
                  <span>{entry.name}</span>
                </span>
                {showPaths && <code className="picker-row-path">{entry.path === entry.name ? '' : entry.path}</code>}
                <ChevronRight className="picker-row-arrow" size={16} aria-hidden="true" />
              </button>
            ))}
            {fileEntries.map((entry) => {
              const isSelected = selectedFile === entry.path
              return (
                <button
                  className={'picker-row picker-file-row' + (isSelected ? ' picker-row-selected' : '')}
                  key={entry.path}
                  type="button"
                  title={entry.path}
                  aria-pressed={isSelected}
                  onClick={() => setSelectedFile(entry.path)}
                  onDoubleClick={() => onChoose(entry.path)}
                >
                  <span className="picker-row-name">
                    {isWeightFile ? (
                      <FileBox className="picker-folder-icon" size={19} aria-hidden="true" />
                    ) : (
                      <img
                        className="picker-file-thumb"
                        src={`/api/files/preview?path=${encodeURIComponent(entry.path)}`}
                        alt=""
                        loading="lazy"
                      />
                    )}
                    <span>{entry.name}</span>
                  </span>
                  <span className="picker-file-tag">
                    {isSelected ? t('已选') : (isWeightFile ? (entry.size == null ? t('权重') : formatBytes(entry.size)) : t('图片'))}
                  </span>
                </button>
              )
            })}
          </div>
        </section>
      </div>
      <div className="picker-footer">
        <div className="picker-selection">
          {fileMode ? <FileHeaderIcon size={19} aria-hidden="true" /> : <FolderOpen size={19} aria-hidden="true" />}
          <div>
            <span className="picker-selection-label">{fileMode ? (isWeightFile ? t('当前权重文件') : t('当前图片')) : t('当前目录')}</span>
            <code title={chosenValue || ''}>{chosenValue || t('尚未选择')}</code>
          </div>
        </div>
        <div className="picker-actions">
          <button className="button secondary" type="button" onClick={onClose}>{t('取消')}</button>
          <button className="button primary" type="button" disabled={!chosenValue || editing} onClick={() => chosenValue && onChoose(chosenValue)}>
            {fileMode ? (isWeightFile ? t('选择该文件') : t('选择图片')) : t('选择当前目录')}
          </button>
        </div>
      </div>
    </Dialog>
  )
}
