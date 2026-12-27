import { t } from './i18n'
import { useEffect, useRef, useState, type SubmitEvent } from 'react'
import { Download, FolderPlus, LoaderCircle, Pencil, Trash2 } from 'lucide-react'
import { collectionPath, describeError, request, upload } from './api'
import { archiveError, CaptionArchivePicker } from './CaptionSourceField'
import { Dialog, digits, Notice } from './components'
import { listCollections } from './datasetSources'
import type { CaptionCollection } from './tasks.types'

export function useCollections(enabled = true) {
  const [items, setItems] = useState<CaptionCollection[] | null>(null)
  const [error, setError] = useState('')
  const [reload, setReload] = useState(0)

  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    let timer: number | undefined
    async function load() {
      let delay = 12000
      try {
        const data = await listCollections(controller.signal)
        if (controller.signal.aborted) return
        setItems(data)
        setError('')
        if (data.some(item => item.busy)) delay = 3000
      } catch (failure) {
        if (controller.signal.aborted) return
        setError(describeError(failure, t('读取标注集合失败，请重试。')))
      }
      timer = window.setTimeout(load, delay)
    }
    load()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [enabled, reload])

  function refresh(updated?: CaptionCollection) {
    if (updated) setItems(prev => [updated, ...(prev ?? []).filter(item => item.id !== updated.id)])
    setReload(value => value + 1)
  }

  return { items, error, refresh }
}

export type CollectionAction = { type: 'create' } |
  { type: 'edit' | 'delete' | 'restore'; collection: CaptionCollection }

interface CollectionDialogProps {
  action: CollectionAction
  onClose: () => void
  onSaved: (collection: CaptionCollection, importMessage?: string) => void
}

interface CollectionImport {
  collection: CaptionCollection
  imported: number
  unannotated: number
  skipped: number
  renamed: number
}

export function importSummary({ collection, imported, unannotated, skipped, renamed }: CollectionImport) {
  return [
    t('已向「{0}」导入 {1} 张图片', collection.name, digits.format(imported)),
    unannotated > 0 && t('其中 {0} 张为空标注', digits.format(unannotated)),
    skipped > 0 && t('已跳过 {0} 张无标注图片', digits.format(skipped)),
    renamed > 0 && t('已重命名 {0} 张同名图片', digits.format(renamed)),
  ].filter(Boolean).join(' · ')
}

export function collectionFields(name: string, description: string) {
  const fields = { name: name.trim(), description: description.trim() }
  const length = Array.from(fields.name).length
  const valid = length > 0 && length <= 80 && Array.from(fields.description).length <= 2000
  return { fields, valid }
}

export default function CollectionDialog({ action, onClose, onSaved }: CollectionDialogProps) {
  const target = action.type === 'create' ? undefined : action.collection
  const [name, setName] = useState(target?.name ?? '')
  const [description, setDescription] = useState(target?.description ?? '')
  const [archive, setArchive] = useState<File | null>(null)
  const [allowUnannotated, setAllowUnannotated] = useState(false)
  const [progress, setProgress] = useState<number | null>(null)
  const controller = useRef<AbortController | null>(null)
  const uploading = progress !== null && progress < 100
  useEffect(() => () => controller.current?.abort(), [])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const { fields, valid } = collectionFields(name, description)
  const deleting = action.type === 'delete'
  const changingStatus = deleting || action.type === 'restore'
  const title = { create: t('新建标注集合'), edit: t('编辑标注集合'), delete: t('移入回收站'), restore: t('恢复标注集合') }[action.type]
  const submitLabel = {
    create: archive ? t('创建并导入') : t('创建集合'),
    edit: t('保存'),
    delete: title,
    restore: t('确认恢复'),
  }[action.type]
  const disabled = busy || target?.busy || (!changingStatus && !valid) || !!(archive && archiveError(archive))

  async function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (disabled) return
    setBusy(true)
    setError('')
    try {
      if (action.type === 'create' && archive) {
        const form = new FormData()
        form.set('name', fields.name)
        form.set('description', fields.description)
        form.set('allow_unannotated', String(allowUnannotated))
        form.set('archive', archive)
        controller.current = new AbortController()
        setProgress(0)
        const result = await upload<CollectionImport>('/caption-collections/import', form, controller.current.signal, setProgress)
        onSaved(result.collection, importSummary(result))
        return
      }
      const saved = await request<CaptionCollection>(target ? collectionPath(target.id) : '/caption-collections', {
        method: target ? 'PATCH' : 'POST',
        body: changingStatus ? { status: deleting ? 'deleted' : 'active' } : fields,
      })
      onSaved(saved)
    } catch (failure) {
      if (!controller.current?.signal.aborted) setError(describeError(failure, t('保存集合失败，请重试。')))
      setProgress(null)
      setBusy(false)
    } finally {
      controller.current = null
    }
  }

  return (
    <Dialog title={title} className="collection-dialog" titleIcon={deleting ? Trash2 : action.type === 'edit' ? Pencil : FolderPlus} onClose={onClose} busy={busy}>
      <form onSubmit={submit}>
        <fieldset className="dialog-body delete-task-body" disabled={busy}>
          {target && changingStatus ? (
            <>
              <p><strong>{t('「{0}」', target.name)}</strong>{t('包含 {0} 条正常标注和 {1} 条已软删除标注。', digits.format(target.active_total), digits.format(target.deleted_total))}</p>
              <p className="muted">{deleting
                ? t('移入回收站后将无法选择该集合进行标注或导出。原图和标注都会保留，可随时恢复集合。')
                : t('恢复后可以继续标注和导出，已软删除的标注仍保持原状态。')}</p>
            </>
          ) : (
            <>
              <label className="field">
                <span>{t('集合名称 ')}<span className="field-help">{t('1 至 80 字')}</span></span>
                <input required autoFocus value={name} onChange={event => setName(event.target.value)}
                  placeholder={t('例如：场景素材 · 城市夜景')} />
              </label>
              <label className="field">
                <span>{t('描述 ')}<span className="field-help">{t('可选，最多 2,000 字')}</span></span>
                <textarea rows={target ? 4 : 3} value={description} onChange={event => setDescription(event.target.value)}
                  placeholder={t('记录用途、来源或标注要求')} />
              </label>
              {(name || description) && !valid && <p className="caption-error-text">{t('请检查名称和描述的长度，名称不能为空。')}</p>}
              {action.type === 'create' && (
                <div className="field collection-import">
                  <div className="caption-source-heading">
                    <span>{t('导入 ZIP')} <span className="field-help">{t('可选，最大 2 GB')}</span></span>
                    <a className="text-link" href="/caption-example.json" download>
                      <Download size={14} aria-hidden="true" />{t('下载 JSON 示例')}
                    </a>
                  </div>
                  <CaptionArchivePicker archive={archive} busy={busy} onArchive={file => {
                    setArchive(file)
                    if (!file) setAllowUnannotated(false)
                    setError('')
                  }} help={t('JPG、JPEG、PNG、WebP 图片与同名 JSON 配对。所有子目录合并到当前集合，重名图片自动编号。')} />
                  <label className="checkbox-label">
                    <input type="checkbox" name="allow_unannotated" checked={allowUnannotated}
                      onChange={event => { setAllowUnannotated(event.target.checked); setError('') }} />
                    {t('允许导入无标注图片')}
                  </label>
                  <span className="field-help">{allowUnannotated
                    ? t('没有同名 JSON 的图片将创建空标注。已有 JSON 仍须包含全部必填字段。')
                    : t('默认跳过没有同名 JSON 的图片。已有 JSON 缺少必填字段时会提示修正。')}</span>
                </div>
              )}
            </>
          )}
        </fieldset>
        <div className="dialog-actions">
          {error && <Notice>{error}</Notice>}
          {uploading ? (
            <button className="button secondary" type="button" onClick={() => controller.current?.abort()}>{t('取消上传')}</button>
          ) : (
            <button className="button secondary" type="button" disabled={busy} onClick={onClose}>{t('取消')}</button>
          )}
          <button className={deleting ? 'button danger-button' : 'button primary'} type="submit" disabled={disabled} aria-live="polite">
            {busy && <LoaderCircle className="spin" size={16} aria-hidden="true" />}
            {uploading ? t('正在上传 {0}%', progress) : progress === 100 ? t('正在校验并导入…') : busy ? t('正在保存…') : submitLabel}
          </button>
        </div>
      </form>
    </Dialog>
  )
}
