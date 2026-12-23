import { useEffect, useState, type SubmitEvent } from 'react'
import { HardDrive, ListChecks, LoaderCircle } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice, formatBytes, formatDate } from '../components'
import { t } from '../i18n'

export interface Verification {
  items: {
    id: string
    image_ref: string
    expected_digest: string
    registry_digest: string | null
    nodes: Record<string, string | null>
  }[]
  unregistered: string[]
}

function DigestCheck({ actual, expected }: { actual?: string | null; expected: string }) {
  if (!actual) return <span className="status status-paused">{t('缺失或不可用')}</span>
  if (actual === expected) return <span className="status status-succeeded" title={actual}>{t('摘要一致')}</span>
  return (
    <div title={actual}>
      <span className="status status-failed">{t('摘要不同')}</span>
      <div><code>{actual.slice(0, 19)}…</code></div>
    </div>
  )
}

export function ImageVerificationDialog({ result, onClose }: { result: Verification; onClose: () => void }) {
  const nodes = [...new Set(result.items.flatMap(item => Object.keys(item.nodes)))].sort()
  return (
    <Dialog title={t('核对版本')} titleIcon={ListChecks} onClose={onClose} className="registry-verify-dialog">
      <div className="dialog-body">
        <p className="field-help">{t('本次核对仅比较当前仓库、各节点与平台登记的摘要，不会拉取镜像或更改登记。')}</p>
        {!!result.items.length && (
          <div className="table-scroll">
            <table className="task-table">
              <thead>
                <tr>
                  <th>{t('镜像地址与登记摘要')}</th>
                  <th>{t('仓库实测')}</th>
                  {nodes.map(node => <th key={node}>{node}</th>)}
                </tr>
              </thead>
              <tbody>
                {result.items.map(item => (
                  <tr key={item.id}>
                    <td>
                      <strong className="training-ink">{item.image_ref}</strong>
                      <div><code title={item.expected_digest}>{item.expected_digest.slice(0, 19)}…</code></div>
                    </td>
                    <td><DigestCheck actual={item.registry_digest} expected={item.expected_digest} /></td>
                    {nodes.map(node => <td key={node}><DigestCheck actual={item.nodes[node]} expected={item.expected_digest} /></td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {!result.items.length && <p>{t('当前仓库没有已登记的版本。')}</p>}
        <div>
          <strong>{t('仓库中未登记的版本（{0}）', result.unregistered.length)}</strong>
          {result.unregistered.map(ref => <div key={ref}><code>{ref}</code></div>)}
        </div>
      </div>
      <div className="dialog-actions">
        <button type="button" className="button secondary" onClick={onClose}>{t('关闭')}</button>
      </div>
    </Dialog>
  )
}

interface Collection { count: number; bytes: number }
interface Preview extends Collection { preview: string; expires: number }

export function previewCollection(field: HTMLInputElement) {
  // Do not keep panel credentials in React state while waiting for the NUC.
  const password = field.value
  field.value = ''
  return request<Preview>('/training/images/gc/preview', {
    method: 'POST', body: { password },
  })
}

export function confirmCollection(preview: Preview, confirm: string) {
  if (confirm !== 'GC' || !(preview.count > 0) || !(Date.now() < preview.expires * 1000)) return null
  return request<Collection>('/training/images/gc/collect', {
    method: 'POST', body: { preview: preview.preview, confirm },
  })
}

export function GarbageCollectionDialog({ onClose, onCollected }: {
  onClose: () => void
  onCollected: (message: string) => void
}) {
  const [preview, setPreview] = useState<Preview | null>(null)
  const [confirmation, setConfirmation] = useState('')
  const [expired, setExpired] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!preview) return
    const timer = window.setTimeout(() => setExpired(true), Math.max(0, preview.expires * 1000 - Date.now()))
    return () => window.clearTimeout(timer)
  }, [preview])

  function restart() {
    setPreview(null)
    setConfirmation('')
    setExpired(false)
  }

  async function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    setError('')
    setBusy(true)
    try {
      if (preview) {
        const result = await confirmCollection(preview, confirmation)
        if (!result) return
        onCollected(t('已回收 {0} 个对象，释放 {1}。', result.count, formatBytes(result.bytes)))
      } else {
        const field = event.currentTarget.elements.namedItem('password')
        if (field instanceof HTMLInputElement) setPreview(await previewCollection(field))
      }
    } catch (failure) {
      setError(describeError(failure, preview
        ? t('未能确认回收结果，请在 NUC 面板查看维护记录。')
        : t('预演失败，请检查 NUC 面板连接和权限。')))
      restart()
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('空间回收')} titleIcon={HardDrive} onClose={onClose} busy={busy}>
      <form onSubmit={submit} method="post" autoComplete="off">
        <fieldset className="dialog-body" disabled={busy}>
          <p>{t('普通回收覆盖整个 NUC 仓库，保留无标签清单。预演和正式回收都会短暂停止镜像推拉。')}</p>
          {error && <Notice>{error}</Notice>}
          {preview ? (
            <>
              <strong role="status">{preview.count
                ? t('可回收 {0} 个对象，预计释放 {1}。', preview.count, formatBytes(preview.bytes))
                : t('没有可回收的对象。')}</strong>
              {expired && !busy && <Notice>{t('预演已过期，请重新预演。')}</Notice>}
              {preview.count > 0 && !expired && (
                <label className="field">
                  {t('输入 GC 确认回收')}
                  <input required autoComplete="off" spellCheck={false} value={confirmation} onChange={e => setConfirmation(e.target.value)} />
                  <small className="field-help">{t('请在 {0} 前确认，过期后需要重新预演。', formatDate(new Date(preview.expires * 1000).toISOString()))}</small>
                </label>
              )}
            </>
          ) : (
            <label className="field">
              {t('NUC 面板管理员密码')}
              <input required type="password" name="password" maxLength={128} autoComplete="off" />
              <small className="field-help">{t('请使用面板密码，Docker 登录凭据无法授权回收。密码仅用于本次预演登录，会通过内网 HTTP 明文传输。')}</small>
            </label>
          )}
        </fieldset>
        <div className="dialog-actions">
          <button type="button" className="button secondary" disabled={busy} onClick={onClose}>{t('取消')}</button>
          {preview && !busy && <button type="button" className="button secondary" onClick={restart}>{t('重新预演')}</button>}
          <button className={preview ? 'button danger-button' : 'button primary'} type="submit"
            disabled={busy || !!preview && (!preview.count || expired || confirmation !== 'GC')}>
            {busy && <LoaderCircle className="spin" size={16} aria-hidden="true" />}
            {preview ? busy ? t('回收中…') : t('确认回收') : busy ? t('预演中…') : t('开始预演')}
          </button>
        </div>
      </form>
    </Dialog>
  )
}
