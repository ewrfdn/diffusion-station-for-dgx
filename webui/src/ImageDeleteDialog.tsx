import { useEffect, useRef, useState } from 'react'
import { LoaderCircle, Trash2 } from 'lucide-react'
import { describeError, request, taskPath } from './api'
import { Dialog, digits, Notice } from './components'
import './image-delete-dialog.css'

export interface ImageDeletion {
  images: number
  captions: number
  calls: number
  remaining: number
  token: string
}

export interface ImageDeletionTarget {
  paths: string[]
  duplicates?: { threshold: number; report_token: string }
}

interface ImageDeleteProps {
  id: string
  target: ImageDeletionTarget
  onClose: () => void
  onDeleted: (result: ImageDeletion) => void
  onReanalyze?: () => void
}

type ResponseState = { id: string; target: ImageDeletionTarget } & (
  | { plan: ImageDeletion }
  | { error: string }
)

export default function ImageDeleteDialog({ id, target, onClose, onDeleted, onReanalyze }: ImageDeleteProps) {
  const { paths, duplicates } = target
  const [showFiles, setShowFiles] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const [response, setResponse] = useState<ResponseState | null>(null)
  const [busy, setBusy] = useState(false)
  const submitting = useRef(false)
  const current = response?.id === id && response.target === target ? response : null
  const plan = current && 'plan' in current ? current.plan : null

  useEffect(() => {
    const controller = new AbortController()
    const action = duplicates ? 'duplicates' : 'images'
    request<ImageDeletion>(`${taskPath(id)}/${action}/delete-preview`, {
      method: 'POST', body: duplicates ?? { paths }, signal: controller.signal,
    }).then((plan) => {
      if (controller.signal.aborted) return
      if (plan.images !== paths.length) {
        setResponse({ id, target, error: '删除范围已变化，请刷新后重试。' })
      } else {
        setResponse({ id, target, plan })
      }
    }).catch((error) => {
      if (!controller.signal.aborted) setResponse({ id, target, error: describeError(error, '无法获取删除范围，请重试。') })
    })
    return () => controller.abort()
  }, [id, target, paths, duplicates, attempt])

  async function confirm() {
    if (!plan?.token || submitting.current) return
    submitting.current = true
    setBusy(true)
    let result: ImageDeletion
    try {
      const action = duplicates ? 'duplicates/delete' : 'images/batch-delete'
      result = await request<ImageDeletion>(`${taskPath(id)}/${action}`, {
        method: 'POST', body: { ...(duplicates ?? { paths }), token: plan.token },
      })
    } catch (error) {
      // A conflict or interrupted response can invalidate the preview.
      setResponse({ id, target, error: describeError(error, '未能确认删除结果，请重新预览。') })
      submitting.current = false
      setBusy(false)
      return
    }
    onDeleted(result)
  }

  return (
    <Dialog title={duplicates ? '删除全部重复图' : '删除图片'} titleIcon={Trash2} className="image-delete-dialog" onClose={onClose} busy={busy}>
      <div className="dialog-body">
        {duplicates && (
          <p>pHash 阈值 <strong>{duplicates.threshold}</strong> · 每组保留代表图{plan && `，共保留 ${digits.format(plan.remaining)} 张图片`}</p>
        )}
        {paths.length === 1 ? <code>{paths[0]}</code> : (
          <details onToggle={event => setShowFiles(event.currentTarget.open)}>
            <summary>查看{duplicates ? '全部' : '选中的'} {digits.format(paths.length)} 张{duplicates ? '重复图' : '图片'}</summary>
            {showFiles && <ul>{paths.map(path => <li key={path}><code>{path}</code></li>)}</ul>}
          </details>
        )}
        {!current && <p className="inline-loading compact" role="status"><LoaderCircle size={17} className="spin" aria-hidden="true" />正在核对关联记录…</p>}
        {current && 'error' in current && <Notice>{current.error}</Notice>}
        {plan && (
          <>
            <dl aria-label="删除范围">
              <div><dt>图片</dt><dd>{digits.format(plan.images)} 张</dd></div>
              <div><dt>标注</dt><dd>{digits.format(plan.captions)} 条</dd></div>
              <div><dt>请求记录</dt><dd>{digits.format(plan.calls)} 条</dd></div>
            </dl>
            <p>{duplicates ? '所有分页中的重复图' : '所选图片'}、同名 JSON 文件及关联记录将被永久删除。原始视频保留。</p>
          </>
        )}
      </div>
      <div className="dialog-actions">
        <button className="button secondary" type="button" disabled={busy} onClick={onClose}>取消</button>
        {current && 'error' in current ? (
          <button className="button secondary" type="button" onClick={onReanalyze ?? (() => setAttempt(value => value + 1))}>
            {onReanalyze ? '重新分析' : '重新预览'}
          </button>
        ) : (
          <button className="button danger-button" type="button" disabled={busy || !plan?.token || !plan.images} onClick={confirm}>
            {busy ? '正在删除…' : '永久删除'}
          </button>
        )}
      </div>
    </Dialog>
  )
}
