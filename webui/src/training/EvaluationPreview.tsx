import { useEffect, useState } from 'react'
import { Images, LoaderCircle } from 'lucide-react'
import { ApiError, describeError, request } from '../api'
import { Dialog, Notice } from '../components'
import { serviceError, t } from '../i18n'
import EvaluationMatrix from './EvaluationMatrix'
import { PreviewStats } from './EvaluationRunTable'
import GroupResults from './GroupResults'
import { isActiveRun, runPath, type EvaluationDetail } from './evaluations'
import { activeGenerationRefreshMs, trainingRefreshMs } from './polling'

interface Props {
  ids: string[]
  onClose: () => void
  onRemove: (ids: string[], missing?: boolean) => void
}

export default function EvaluationPreview({ ids, onClose, onRemove }: Props) {
  const [details, setDetails] = useState<EvaluationDetail[]>([])
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  const [savingPrompts, setSavingPrompts] = useState<string[]>([])
  const refresh = () => setRevision((n) => n + 1)
  const selected = details.filter(({ run }) => ids.includes(run.id))
  const single = selected.length === 1 ? selected[0] : null

  // Keep the preview attached to the requested runs even if newer jobs arrive.
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    let timer: number
    async function update() {
      let delay = trainingRefreshMs
      try {
        const results = await Promise.all(ids.map(async (id) => {
          try {
            return await request<EvaluationDetail>(runPath(id), { signal })
          } catch (failure) {
            if (failure instanceof ApiError && failure.status === 404) return null
            throw failure
          }
        }))
        if (signal.aborted) return
        const available = results.filter((item) => item !== null)
        setDetails(available)
        setError('')
        if (available.length !== ids.length) {
          onRemove(ids.filter((_, i) => !results[i]), true)
          return
        }
        if (available.some(({ run }) => isActiveRun(run))) delay = activeGenerationRefreshMs
      } catch (failure) {
        if (!signal.aborted) setError(describeError(failure, t('加载评测结果失败')))
      }
      if (!signal.aborted) timer = window.setTimeout(update, delay)
    }
    update()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [ids, revision, onRemove])

  return (
    <Dialog className="eval-viewer" titleIcon={Images} onClose={onClose} busy={savingPrompts.length > 0}
      title={<>{t('图片预览')}{single && <PreviewStats run={single.run} />}</>}>
      <div className="eval-viewer-body">
        {error && <Notice>{error} <button className="button-reset text-link" type="button" onClick={refresh}>{t('重试')}</button></Notice>}
        {single?.run.error_detail && <Notice>{serviceError(single.run.error_detail)}</Notice>}
        {selected.length !== ids.length ? (
          !error && <div className="inline-loading"><LoaderCircle className="spin" size={16} />{t('加载评测结果…')}</div>
        ) : single?.run.type === 'batch' ? (
          single.group
            ? <GroupResults key={single.group.id} run={single.run} group={single.group}
              savingPrompts={savingPrompts} onSavingChange={(id, saving) => {
                setSavingPrompts((ids) => saving ? [...ids, id] : ids.filter((item) => item !== id))
              }} onSaved={refresh} onDeleted={() => onRemove([single.run.id])} />
            : <Notice>{t('未收到素材组详情，请刷新后重试。')}</Notice>
        ) : <EvaluationMatrix details={selected} onRemove={(id) => onRemove([id])} onSaved={refresh} />}
      </div>
    </Dialog>
  )
}
