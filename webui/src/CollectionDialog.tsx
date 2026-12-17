import { t } from './i18n'
import { useEffect, useState, type SubmitEvent } from 'react'
import { FolderPlus, Pencil, Trash2 } from 'lucide-react'
import { collectionPath, describeError, request } from './api'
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
  onSaved: (collection: CaptionCollection) => void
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
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const { fields, valid } = collectionFields(name, description)
  const deleting = action.type === 'delete'
  const changingStatus = deleting || action.type === 'restore'
  const title = { create: t('新建标注集合'), edit: t('编辑标注集合'), delete: t('移入回收站'), restore: t('恢复标注集合') }[action.type]
  const disabled = busy || target?.busy || (!changingStatus && !valid)

  async function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (disabled) return
    setBusy(true)
    setError('')
    try {
      const saved = await request<CaptionCollection>(target ? collectionPath(target.id) : '/caption-collections', {
        method: target ? 'PATCH' : 'POST',
        body: changingStatus ? { status: deleting ? 'deleted' : 'active' } : fields,
      })
      onSaved(saved)
    } catch (failure) {
      setError(describeError(failure, t('保存集合失败，请重试。')))
      setBusy(false)
    }
  }

  return (
    <Dialog title={title} titleIcon={deleting ? Trash2 : action.type === 'edit' ? Pencil : FolderPlus} onClose={onClose} busy={busy}>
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
                <textarea rows={4} value={description} onChange={event => setDescription(event.target.value)}
                  placeholder={t('记录用途、来源或标注要求')} />
              </label>
              {(name || description) && !valid && <p className="caption-error-text">{t('请检查名称和描述的长度，名称不能为空。')}</p>}
            </>
          )}
          {error && <Notice>{error}</Notice>}
        </fieldset>
        <div className="dialog-actions">
          <button className="button secondary" type="button" disabled={busy} onClick={onClose}>{t('取消')}</button>
          <button className={deleting ? 'button danger-button' : 'button primary'} type="submit" disabled={disabled}>
            {busy ? t('正在保存…') : deleting ? title : action.type === 'restore' ? t('确认恢复') : action.type === 'create' ? t('创建集合') : t('保存')}
          </button>
        </div>
      </form>
    </Dialog>
  )
}
