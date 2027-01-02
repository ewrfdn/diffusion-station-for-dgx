import { useEffect, useEffectEvent, useRef, useState, type SubmitEvent } from 'react'
import { CheckCircle2, FileArchive, LoaderCircle, Upload, X } from 'lucide-react'
import { ApiError, describeError, request, upload } from '../api'
import { Dialog, Notice, formatBytes, useConfirm } from '../components'
import { t } from '../i18n'
import { importRoot, missingParts, orderedParts, rememberDraft, savedDraft, sortZips, type RlDraft, type RlCollection } from './rlImports'
import './validation-inputs.css'

interface ImportProps {
  collection?: RlCollection
  onSaved: (result: RlCollection) => void
  onClose: () => void
}

export function RlImportDialog({ collection, onSaved, onClose }: ImportProps) {
  const { confirmAction, confirmDialog } = useConfirm()
  const key = 'rl-import:' + (collection?.id ?? 'new')
  const [restoreId, setRestoreId] = useState(() => savedDraft(key))
  const [draft, setDraft] = useState<RlDraft>()
  const [files, setFiles] = useState<File[]>([])
  const [name, setName] = useState(collection?.display_name ?? '')
  const [description, setDescription] = useState('')
  const [error, setError] = useState('')
  const [phase, setPhase] = useState('')
  const [progress, setProgress] = useState<number>()
  const [failed, setFailed] = useState(false)
  const [stale, setStale] = useState(false)
  const recoverResult = useEffectEvent(onSaved)
  const [attempt, setAttempt] = useState(0)
  const queue = useRef<AbortController | null>(null)
  useEffect(() => () => queue.current?.abort(), [])
  const busy = !!phase
  const parts = orderedParts(draft?.parts ?? [])
  const missing = missingParts(parts)
  const added = draft ? draft.pair_count - draft.base_count : 0
  const canMerge = draft && added > 0 && !stale
  const canUpload = files.length > 0 && !!name.trim()
  const clear = () => {
    rememberDraft(key)
    setDraft(undefined)
    setStale(false)
    setRestoreId('')
  }

  useEffect(() => {
    if (!restoreId) return
    const controller = new AbortController()
    const { signal } = controller
    request<RlDraft>(importRoot + '/' + restoreId, { signal }).then(saved => {
      if (signal.aborted) return
      if (saved.collection_id !== (collection?.id ?? null)) {
        rememberDraft(key)
        setError(t('暂存与当前集合不一致。'))
      } else if (saved.result) {
        rememberDraft(key)
        recoverResult(saved.result)
        return
      } else {
        setDraft(saved)
        setStale(!!collection && collection.revision > (saved.revision ?? 0))
        setName(saved.display_name)
        setDescription(saved.description)
      }
      setRestoreId('')
    }).catch(reason => {
      if (signal.aborted) return
      if (reason instanceof ApiError && reason.status === 404) {
        rememberDraft(key)
        setRestoreId('')
      }
      setError(describeError(reason, t('无法恢复暂存，请重试。')))
    })
    return () => controller.abort()
  }, [key, restoreId, collection, attempt])

  function addFiles(list: FileList | null) {
    if (!list?.length || busy || restoreId) return
    const incoming = sortZips(Array.from(list))
    if (incoming.some(f => !f.size || !f.name.toLowerCase().endsWith('.zip') || f.size > 8 * 1024 ** 3)) {
      setError(t('请选择非空的 ZIP 文件，单个文件不超过 8 GiB。'))
      return
    }
    setFiles(current => [...current, ...incoming])
    setName(current => current || incoming[0].name.replace(/(-part-\d+-of-\d+)?\.zip$/i, '').slice(0, 120))
    setError('')
  }

  async function remove(id?: string) {
    if (!draft || busy) return
    if (!id && !await confirmAction({
      title: t('放弃暂存'),
      subject: draft.display_name,
      message: t('放弃已暂存的 ZIP？已导入的集合不受影响。'),
      confirmLabel: t('确认放弃'),
      danger: true,
    })) return
    setPhase(t('正在移除…'))
    setError('')
    try {
      const next = await request<RlDraft>(importRoot + '/' + draft.id + (id ? '/parts/' + id : ''), { method: 'DELETE' })
      if (id) setDraft(next)
      else {
        clear()
        setFiles([])
        setFailed(false)
      }
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === 404) clear()
      setError(describeError(reason, t('移除暂存失败。')))
    } finally { setPhase('') }
  }

  async function recheck() {
    if (busy || !draft) return
    setError('')
    setPhase(t('正在校验…'))
    try {
      const next = await request<RlDraft>(importRoot + '/' + draft.id + '/recheck', { method: 'POST' })
      setDraft(next)
      setStale(false)
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === 404) clear()
      setError(describeError(reason, t('重新核对失败。')))
    } finally { setPhase('') }
  }

  async function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || restoreId) return
    setError('')
    setFailed(false)
    try {
      if (files.length) {
        if (!canUpload) return
        const controller = new AbortController()
        queue.current = controller
        setPhase(t('正在准备上传…'))
        const target = draft ?? await request<RlDraft>(importRoot, {
          method: 'POST', body: collection ? { collection_id: collection.id } : { display_name: name.trim(), description },
        })
        setDraft(target)
        rememberDraft(key, target.id)
        for (let i = 0; i < files.length; i++) {
          controller.signal.throwIfAborted()
          const file = files[i]
          const body = new FormData()
          body.set('file', file)
          setProgress(0)
          setPhase(t('第 {0}/{1} 包 · {2}', i + 1, files.length, file.name))
          const saved = await upload<RlDraft>(importRoot + '/' + target.id + '/parts', body,
            controller.signal, setProgress)
          setDraft(saved)
          setFiles(current => current.slice(1))
        }
      } else if (canMerge && draft) {
        if (missing.length && !await confirmAction({
          title: t('合并导入'),
          subject: draft.display_name,
          message: t('分包编号不连续，仍要合并已上传的部分吗？'),
          confirmLabel: t('继续合并'),
        })) return
        setPhase(t('正在合并，请稍候…'))
        const result = await request<RlCollection>(importRoot + '/' + draft.id + '/commit', {
          method: 'POST', body: { part_ids: parts.map(p => p.id) },
        })
        rememberDraft(key)
        onSaved(result)
      }
    } catch (reason) {
      if (queue.current?.signal.aborted) return
      if (reason instanceof ApiError && reason.status === 404) clear()
      if (reason instanceof ApiError && reason.status === 409 && !files.length && collection) setStale(true)
      setFailed(!!files.length)
      setError(describeError(reason, t('导入 RL 训练集失败。')))
    } finally {
      queue.current = null
      setPhase('')
      setProgress(undefined)
    }
  }

  const title = collection ? t('追加 ZIP · {0}', collection.display_name) : t('导入 RL 训练集')
  return <Dialog title={title} titleIcon={FileArchive} className="training-wide-dialog mask-import" onClose={onClose} busy={busy}>
    {confirmDialog}
    <form onSubmit={submit}>
      <fieldset disabled={busy || !!restoreId} className="dialog-body">
        {collection ? <div className="field">
          <strong>{t('当前 {0} 对', draft?.base_count ?? collection.pair_count)}</strong>
          <span className="field-help">{t('完全相同的配对自动跳过。追加只更新原始训练集，已导出的数据集和缓存不受影响。')}</span>
        </div> : <div className="training-two-col">
          <label className="field">{t('训练集名称')}
            <input required disabled={!!draft} value={name} maxLength={120} onChange={e => setName(e.target.value)} />
          </label>
          <label className="field">{t('描述')}
            <input disabled={!!draft} value={description} maxLength={2000} onChange={e => setDescription(e.target.value)} />
          </label>
        </div>}
        <label className="validation-picker validation-zip" onDragOver={e => e.preventDefault()}
          onDrop={e => { e.preventDefault(); addFiles(e.dataTransfer.files) }}>
          <Upload size={19} aria-hidden="true" />
          <strong>{t('选择或拖入多个 ZIP')}</strong>
          <span className="field-help">{t('可分批添加，最后合成一个集合')}</span>
          <input aria-label={t('选择或拖入多个 ZIP')} type="file" multiple accept=".zip,application/zip"
            onChange={e => { addFiles(e.target.files); e.target.value = '' }} />
        </label>
        {(draft || !!files.length) && <div className="mask-queue">
          <div className="mask-summary">
            <strong>{t('已暂存 {0} 包 · 待上传 {1} 包', parts.length, files.length)}</strong>
            {draft && <span>{t('新增 {0} 对 · 跳过 {1} 对 · 合并后 {2} 对', added, draft.skipped, draft.pair_count)}</span>}
          </div>
          {phase && <div role="status" className="mask-phase">
            <LoaderCircle size={15} aria-hidden="true" /><span>{phase}</span>
            {progress != null && <><strong>{progress === 100 ? t('正在校验…') : progress + '%'}</strong>
              <progress max={100} value={progress} /></>}
          </div>}
          <ul className="mask-files">
            {files.map((file, i) => <li key={'pending-' + i}>
              <span>{file.name}</span><small>{i === 0 && failed ? t('上传失败') : formatBytes(file.size)}</small>
              <button type="button" className="icon-button" aria-label={t('移除 {0}', file.name)}
                onClick={() => { setFiles(old => old.filter((_, n) => n !== i)); setFailed(false); setError('') }}><X size={15} /></button>
            </li>)}
            {parts.map(p => <li key={p.id}>
              <span><CheckCircle2 size={14} aria-hidden="true" /> {p.filename}</span>
              <small>{t('{0} 对 · {1} 张掩码', p.pair_count, p.mask_count)}{p.skipped ? t(' · 跳过 {0} 对', p.skipped) : ''}</small>
              <button type="button" className="icon-button" aria-label={t('移除 {0}', p.filename)} onClick={() => remove(p.id)}>
                <X size={15} /></button>
            </li>)}
          </ul>
          {!!missing.length && !files.length && <Notice>{t('缺少分包 {0}，请核对后再合并。', missing.join('、'))}</Notice>}
          {stale && <Notice>{t('训练集可能已变化。保留已上传的文件，重新核对后再追加。')} <button
            type="button" className="button-reset text-link" onClick={recheck}>{t('重新核对')}</button></Notice>}
          {draft && !files.length && !canMerge && !stale && <Notice>{t('请添加包含新配对的 ZIP。')}</Notice>}
        </div>}
        <span className="field-help">{t('上传成功的分包暂存 24 小时。关闭后可在同一浏览器继续，未上传的文件需重新选择。')}</span>
        <details>
          <summary>{t('ZIP 格式和大小限制')}</summary>
          <div className="field">
            <span>{t('每个 ZIP 根目录放一份 pairs.jsonl，每行一对，路径相对本包。合计最多 4096 对、8 GiB，单图不超过 16 MiB。')}</span>
            <code>{JSON.stringify({ prompt: t('完整提示词'), chosen: 'chosen/001.png', rejected: 'rejected/001.png', mask: 'masks/001.png' })}</code>
            <span className="field-help">{t('chosen 为优选图，rejected 为劣选图。两图须同尺寸且不透明，支持 PNG、JPEG、WebP。')}</span>
            <span className="field-help">{t('mask 可省略。提供时须为同尺寸、非全黑的 8 位灰度 PNG。')}</span>
          </div>
        </details>
      </fieldset>
      <div className="dialog-actions">
        {error && <Notice>{error}</Notice>}
        {draft && <button type="button" className="button secondary mask-discard" disabled={busy}
          onClick={() => remove()}>{t('放弃暂存')}</button>}
        <button type="button" className="button secondary" disabled={busy} onClick={onClose}>
          {draft ? t('稍后继续') : t('取消')}</button>
        {progress != null ? <button type="button" className="button primary"
          onClick={() => queue.current?.abort()}>{t('暂停上传')}</button> :
          restoreId ? <button type="button" className="button primary" disabled={!error}
          onClick={() => { setError(''); setAttempt(n => n + 1) }}>{error ? t('重试') : t('正在恢复…')}</button> :
          <button className="button primary" type="submit" disabled={busy || (files.length ? !canUpload : !canMerge)}>
            {files.length ? failed ? t('重试未完成的上传') : t('上传并校验 {0} 包', files.length)
              : collection ? t('确认追加') : t('合并导入')}
          </button>}
      </div>
    </form>
  </Dialog>
}
