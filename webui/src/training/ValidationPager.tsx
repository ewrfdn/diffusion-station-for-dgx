import { useRef, useState, type ReactNode } from 'react'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import { t } from '../i18n'

// Keep the whole draft for saves and bulk edits, but mount only one page of controls.
export function useValidationPage<T>(rows: T[], busy: boolean, size = 50) {
  const [requested, setPage] = useState(0)
  const form = useRef<HTMLFormElement>(null)
  const pages = Math.ceil(rows.length / size)
  const page = Math.min(requested, Math.max(0, pages - 1))
  const start = page * size

  function showRow(index: number) {
    setPage(Math.floor(index / size))
    requestAnimationFrame(() => {
      form.current?.querySelector(`[data-case="${index}"]`)?.scrollIntoView({ block: 'nearest' })
    })
  }

  function changePage(next: number) {
    setPage(next)
    form.current?.closest('dialog')?.scrollTo({ top: 0 })
  }

  const controls = <ValidationPager total={rows.length} size={size} busy={busy} page={page} changePage={changePage} />

  function mapRows(render: (row: T, index: number) => ReactNode) {
    return rows.slice(start, start + size).map((row, i) => render(row, start + i))
  }
  return { form, controls, showRow, mapRows }
}

export function ValidationPager({ total, size, busy, page, changePage }: {
  total: number; size: number; busy: boolean; page: number; changePage: (page: number) => void
}) {
  const pages = Math.ceil(total / size)
  if (pages < 2) return null
  return <nav className="validation-pager" aria-label={t('提示词分页')}>
    <button type="button" className="icon-button" aria-label={t('上一页')} disabled={busy || !page}
      onClick={() => changePage(page - 1)}><ChevronLeft size={16} /></button>
    <select aria-label={t('选择页码')} disabled={busy} value={page} onChange={e => changePage(Number(e.target.value))}>
      {Array.from({ length: pages }, (_, i) => <option key={i} value={i}>
        {t('第 {0} / {1} 页', i + 1, pages)} · #{i * size + 1}–#{Math.min((i + 1) * size, total)}
      </option>)}
    </select>
    <button type="button" className="icon-button" aria-label={t('下一页')} disabled={busy || page === pages - 1}
      onClick={() => changePage(page + 1)}><ChevronRight size={16} /></button>
  </nav>
}
