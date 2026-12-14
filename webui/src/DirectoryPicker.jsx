import { Fragment, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowRight, ArrowUp, ChevronRight, FileBox, Folder, FolderOpen, HardDrive, Image as ImageIcon, LoaderCircle, Monitor, Pencil, X } from 'lucide-react'
import { describeError, request } from './api.js'
import { Dialog, Notice } from './components.jsx'

const FILE_EXT_PATTERNS = {
  image: /\.(jpe?g|png|webp|gif)$/i,
  safetensors: /\.safetensors$/i,
}

function formatFileSize(bytes) {
  if (bytes == null || !Number.isFinite(bytes)) return ''
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let v = Number(bytes)
  let idx = 0
  while (v >= 1024 && idx < units.length - 1) {
    v /= 1024
    idx += 1
  }
  return `${v.toFixed(v >= 100 || idx === 0 ? 0 : 1)} ${units[idx]}`
}

function useDirectory(kind, path, visit, files) {
  const [result, setResult] = useState(null)

  useEffect(() => {
    if (visit === null) return
    const controller = new AbortController()
    const query = new URLSearchParams({ kind })
    if (path) query.set('path', path)
    if (files) query.set('files', files)
    request('/directories?' + query, { signal: controller.signal })
      .then((directory) => {
        if (!controller.signal.aborted) setResult({ visit, directory })
      })
      .catch((error) => {
        if (!controller.signal.aborted) {
          setResult({ visit, error: describeError(error, '读取目录失败，请重试。') })
        }
      })
    return () => controller.abort()
  }, [kind, path, visit, files])

  return result?.visit === visit ? result : null
}

function isWindowsPath(path) {
  return /^[A-Za-z]:[\\/]/.test(path) || path.startsWith('\\\\')
}

function filesystemRoot(path) {
  if (path.startsWith('/')) return '/'
  if (path.startsWith('\\\\')) {
    const parts = path.slice(2).split('\\')
    const count = parts[0] === '?' && /^unc$/i.test(parts[1]) ? 4 : 2
    const anchor = '\\\\' + parts.slice(0, count).join('\\')
    return parts.length > count ? anchor + '\\' : anchor
  }
  return /^[A-Za-z]:[\\/]/.test(path) ? path.slice(0, 3) : path
}

function parentOfFile(path, extRe) {
  if (!path || !extRe.test(path)) return path
  const separator = isWindowsPath(path) ? '\\' : '/'
  const normalized = isWindowsPath(path) ? path.replaceAll('/', '\\') : path
  const idx = normalized.lastIndexOf(separator)
  if (idx < 0) return null
  const parent = normalized.slice(0, idx)
  if (isWindowsPath(path) && /^[A-Za-z]:$/.test(parent)) return parent + '\\'
  return parent || '/'
}

function insideLocation(path, root) {
  if (isWindowsPath(path)) {
    const normalize = (value) => value.replaceAll('/', '\\').replace(/\\+$/, '').toLowerCase()
    const current = normalize(path)
    const prefix = normalize(root)
    return current === prefix || current.startsWith(prefix + '\\')
  }
  return path === root || path.startsWith(root.replace(/\/+$/, '') + '/')
}

function closestLocation(path, entries) {
  if (!path) return null
  return entries.reduce((closest, entry) => (
    insideLocation(path, entry.path) && (!closest || entry.path.length > closest.path.length)
      ? entry
      : closest
  ), null)
}

function isDrive({ path }) {
  return path === filesystemRoot(path) && (path.startsWith('/') ? path === '/' : isWindowsPath(path))
}

function breadcrumbs(path, anchor, anchorName) {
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

function PickerLocations({ entries, kind, activeLocation, atHome, onBrowse }) {
  const shortcuts = entries.filter((entry) => !isDrive(entry))
  const drives = entries.filter(isDrive)

  return (
    <aside className="picker-sidebar" aria-label="服务器位置">
      <button className="picker-side-item" type="button" aria-current={atHome ? 'location' : undefined} onClick={() => onBrowse(null)}>
        <Monitor size={16} aria-hidden="true" /><span>所有位置</span>
      </button>
      {[
        { label: kind === 'input' ? '快捷位置' : '可选目录', entries: shortcuts, icon: Folder },
        { label: '磁盘', entries: drives, icon: HardDrive },
      ].map(({ label, entries: group, icon: Icon }) => group.length > 0 && (
        <div className="picker-side-group" key={label}>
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

export default function DirectoryPicker({ kind, mode = 'directory', fileFilter = 'image', initialPath, title, onChoose, onClose }) {
  const fileMode = mode === 'file'
  const isWeightFile = fileMode && fileFilter === 'safetensors'
  const extRe = FILE_EXT_PATTERNS[fileFilter] || FILE_EXT_PATTERNS.image
  const startPath = fileMode ? parentOfFile(initialPath || '', extRe) : (initialPath || null)
  const [navigation, setNavigation] = useState(() => ({ paths: [startPath || null], index: 0 }))
  const [selectedFile, setSelectedFile] = useState(() => (fileMode && initialPath && extRe.test(initialPath) ? initialPath : null))
  const [rootAttempt, setRootAttempt] = useState(0)
  const [pathDraft, setPathDraft] = useState(null)
  const editButton = useRef(null)
  const addressTrail = useRef(null)
  const list = useRef(null)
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
  const selectedPath = directory?.path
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

  function browse(nextPath) {
    setPathDraft(null)
    if (fileMode) setSelectedFile(null)
    list.current?.scrollTo(0, 0)
    setNavigation((previous) => {
      if (previous.paths[previous.index] === nextPath) return { ...previous }
      return { paths: [...previous.paths.slice(0, previous.index + 1), nextPath], index: previous.index + 1 }
    })
  }

  function moveHistory(delta) {
    setPathDraft(null)
    if (fileMode) setSelectedFile(null)
    list.current?.scrollTo(0, 0)
    setNavigation((previous) => ({ ...previous, index: previous.index + delta }))
  }

  function submitPath(event) {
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

  function cancelEdit(event) {
    if (event.key !== 'Escape') return
    event.preventDefault()
    closeEditor()
  }

  function retry() {
    if (path === null) setRootAttempt((previous) => previous + 1)
    else browse(path)
  }

  const dialogTitle = title || (fileMode ? (isWeightFile ? '选择权重文件 (.safetensors)' : '选择参考图片') : (input ? '选择输入目录' : '选择输出目录'))
  const chosenValue = fileMode ? selectedFile : selectedPath
  const FileHeaderIcon = isWeightFile ? FileBox : ImageIcon

  return (
    <Dialog title={dialogTitle} titleIcon={fileMode ? FileHeaderIcon : FolderOpen} onClose={onClose} className="directory-dialog">
      <div className="picker-toolbar">
        <nav className="picker-nav" aria-label="目录导航">
          <button className="picker-control" type="button" aria-label="后退" title="后退" disabled={index === 0} onClick={() => moveHistory(-1)}>
            <ArrowLeft size={17} aria-hidden="true" />
          </button>
          <button className="picker-control" type="button" aria-label="前进" title="前进" disabled={index === paths.length - 1} onClick={() => moveHistory(1)}>
            <ArrowRight size={17} aria-hidden="true" />
          </button>
          <button className="picker-control" type="button" aria-label="上一级" title="上一级" disabled={!selectedPath} onClick={() => browse(directory.parent || null)}>
            <ArrowUp size={17} aria-hidden="true" />
          </button>
        </nav>
        <div className="picker-address">
          {editing ? (
            <form className="picker-path-form" onSubmit={submitPath}>
              <input
                type="text"
                aria-label="服务器目录路径"
                placeholder="输入或粘贴绝对路径"
                value={pathDraft}
                autoComplete="off"
                autoCapitalize="none"
                spellCheck={false}
                autoFocus
                onChange={(event) => setPathDraft(event.target.value)}
                onKeyDown={cancelEdit}
              />
              <button className="button secondary" type="submit" disabled={!enteredPath}>前往</button>
              <button className="picker-control picker-edit-cancel" type="button" aria-label="取消输入路径" title="取消输入路径" onClick={closeEditor}>
                <X size={16} aria-hidden="true" />
              </button>
            </form>
          ) : (
            <>
              <nav className="picker-crumbs" ref={addressTrail} aria-label="当前路径">
                {path === null ? <span className="picker-crumb" aria-current="location"><span>所有位置</span></span> : (
                  <button className="picker-crumb" type="button" onClick={() => browse(null)}><span>所有位置</span></button>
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
                  <Pencil size={15} aria-hidden="true" /><span>输入路径</span>
                </button>
              )}
            </>
          )}
        </div>
      </div>
      <div className="picker-workspace">
        <PickerLocations kind={kind} entries={locations} activeLocation={activeLocation} atHome={path === null} onBrowse={browse} />
        <section className="picker-content" aria-label={fileMode ? (isWeightFile ? '服务器目录与权重文件' : '服务器目录与图片') : '服务器目录'}>
          <div className={'picker-list-header' + (showPaths ? ' picker-has-paths' : '')}>
            <span>名称</span>{showPaths && <span>位置</span>}
          </div>
          <div className="picker-list" ref={list} tabIndex={-1} aria-busy={!current}>
            {!current && (
              <div className="picker-state" role="status">
                <LoaderCircle className="spin" size={21} aria-hidden="true" /><span>正在读取目录…</span>
              </div>
            )}
            {current?.error && (
              <div className="picker-state picker-state-error">
                <Notice>{current.error}</Notice>
                <button className="button secondary" type="button" onClick={retry}>重试</button>
              </div>
            )}
            {emptyList && (
              <div className="picker-state">
                <FolderOpen size={28} aria-hidden="true" />
                <span>{selectedPath ? (fileMode ? (isWeightFile ? '没有下级文件夹或 .safetensors 权重文件' : '没有下级文件夹或支持的图片') : '没有下级文件夹') : '没有可选目录'}</span>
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
                    {isSelected ? '已选' : (isWeightFile ? (formatFileSize(entry.size) || '权重') : '图片')}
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
            <span className="picker-selection-label">{fileMode ? (isWeightFile ? '当前权重文件' : '当前图片') : '当前目录'}</span>
            <code title={chosenValue || ''}>{chosenValue || '尚未选择'}</code>
          </div>
        </div>
        <div className="picker-actions">
          <button className="button secondary" type="button" onClick={onClose}>取消</button>
          <button className="button primary" type="button" disabled={!chosenValue || editing} onClick={() => onChoose(chosenValue)}>
            {fileMode ? (isWeightFile ? '选择该文件' : '选择图片') : '选择当前目录'}
          </button>
        </div>
      </div>
    </Dialog>
  )
}
