import { t } from './i18n'
import { useEffect, useEffectEvent, useRef, useState } from 'react'
import { describeError, request } from './api'
import { captionFilters, emptyCaptionRanges } from './CaptionFilters'
import type { CaptionItem, CaptionItemList } from './tasks.types'

interface CaptionQuery {
  itemsPath: string
  pageSize: number
  processingStatus: CaptionItem['processing_status'] | 'all'
  deleted?: 'active' | 'deleted' | 'all'
  search?: string
  refreshId?: number | string
  onLoaded?: (items: CaptionItem[]) => void
  onSaved?: () => void
}

export function useCaptionItems({
  itemsPath, pageSize, processingStatus, deleted = 'active', search = '', refreshId = 0, onLoaded, onSaved,
}: CaptionQuery) {
  const [page, setPage] = useState(0)
  const [reload, setReload] = useState(0)
  const [result, setResult] = useState<{ source: string; page: number; data?: CaptionItemList; error?: string }>()
  const [previewItemId, setPreviewItemId] = useState<number | null>(null)
  const [ranges, setRanges] = useState(emptyCaptionRanges)
  const [appliedQuery, setAppliedQuery] = useState('')
  const { query, errors } = captionFilters(search, ranges)
  const rangeError = errors.length || errors.score
  const [listRefreshId, setListRefreshId] = useState(refreshId)
  const nextPreview = useRef<0 | -1 | null>(null)
  const edited = useRef(false)
  const notifyLoaded = useEffectEvent((items: CaptionItem[]) => onLoaded?.(items))

  // A task transition can remove a filtered item. Keep an open editor and its draft until close.
  if (previewItemId === null && listRefreshId !== refreshId) setListRefreshId(refreshId)

  // Pause pending filters while a viewer could have an unsaved draft.
  useEffect(() => {
    if (previewItemId !== null || rangeError || query === appliedQuery) return
    const timer = window.setTimeout(() => {
      setPage(0)
      setAppliedQuery(query)
    }, 300)
    return () => window.clearTimeout(timer)
  }, [previewItemId, rangeError, query, appliedQuery])

  const filters = new URLSearchParams(appliedQuery)
  filters.set('deleted', deleted)
  filters.set('limit', String(pageSize))
  if (processingStatus !== 'all') filters.set('processing_status', processingStatus)
  const source = `${itemsPath}?${filters}`

  useEffect(() => {
    const controller = new AbortController()
    request<CaptionItemList>(`${source}&offset=${page * pageSize}`, { signal: controller.signal })
      .then((data) => {
        if (controller.signal.aborted) return
        const lastPage = Math.max(0, Math.ceil(data.total / pageSize) - 1)
        if (page > lastPage) {
          setPage(lastPage)
          return
        }
        if (nextPreview.current !== null) {
          setPreviewItemId(data.items.at(nextPreview.current)?.id ?? null)
          nextPreview.current = null
        } else {
          setPreviewItemId((id) => id !== null && data.items.some((item) => item.id === id) ? id : null)
        }
        setResult({ source, page, data })
        notifyLoaded(data.items)
      })
      .catch((failure) => {
        if (controller.signal.aborted) return
        nextPreview.current = null
        setPreviewItemId(null)
        setResult({ source, page, error: describeError(failure, t('无法读取标注列表，请重试。')) })
      })
    return () => controller.abort()
  }, [source, page, pageSize, reload, listRefreshId])

  // Only the full-screen viewer keeps the preceding page visible during a page turn.
  const current = !rangeError && result?.source === source && (result.page === page || previewItemId !== null) ? result : null
  const items = current?.data?.items ?? []
  const index = previewItemId === null ? -1 : items.findIndex((item) => item.id === previewItemId)

  function move(direction: -1 | 1) {
    if (!current || current.page !== page) return
    const next = items[index + direction]
    if (next) {
      setPreviewItemId(next.id)
    } else {
      nextPreview.current = direction === 1 ? 0 : -1
      setPage(page + direction)
    }
  }

  const viewer = current?.data && index >= 0 ? {
    itemsPath,
    item: items[index],
    index: current.page * pageSize + index,
    total: current.data.total,
    loadingPage: current.page !== page,
    onPrev: () => move(-1),
    onNext: () => move(1),
    onSaved: (updated: CaptionItem) => {
      // Defer reapplying filters so a save cannot dismiss the open viewer.
      edited.current = true
      setResult((prev) => {
        if (!prev?.data || prev.source !== source) return prev
        const items = prev.data.items.map(item => item.id === updated.id ? updated : item)
        return { ...prev, data: { ...prev.data, items } }
      })
      onSaved?.()
    },
    onClose: () => {
      nextPreview.current = null
      setPreviewItemId(null)
      if (edited.current) {
        edited.current = false
        setReload((n) => n + 1)
      }
    },
  } : null

  return {
    page, setPage, data: current?.data, error: current?.error,
    rangeFilters: { value: ranges, errors, onChange: setRanges },
    loading: !current && !rangeError,
    hasQuery: Boolean(appliedQuery),
    refresh: () => setReload((n) => n + 1),
    viewer, setPreviewItemId,
  }
}
