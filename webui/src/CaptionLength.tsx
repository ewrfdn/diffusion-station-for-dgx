import { serviceError, t } from './i18n'
import { useId } from 'react'
import { X } from 'lucide-react'
import { digits } from './components'
import type { CaptionItem } from './tasks.types'

interface CaptionRange {
  min: string
  max: string
}

export function captionTextFilters(search: string, { min, max }: CaptionRange) {
  const filters = new URLSearchParams()
  if (search.trim()) filters.set('q', search.trim())
  if ([min, max].some(value => !/^\d*$/.test(value))) {
    return { error: t('字符数须为非负整数'), query: '' }
  }
  if ([min, max].some(value => !Number.isSafeInteger(Number(value)))) {
    return { error: t('字符数过大，请缩小范围'), query: '' }
  }
  if (min && max && Number(min) > Number(max)) {
    return { error: t('最少字符数不能大于最多字符数'), query: '' }
  }
  if (min) filters.set('min_caption_chars', String(Number(min)))
  if (max) filters.set('max_caption_chars', String(Number(max)))
  return { error: '', query: filters.toString() }
}

interface FilterProps {
  value: CaptionRange
  error: string
  onChange: (range: CaptionRange) => void
}

export function CaptionLengthFilter({ value, error, onChange }: FilterProps) {
  const errorId = useId()
  const inputProps = {
    type: 'text', inputMode: 'numeric', autoComplete: 'off',
    'aria-invalid': !!error, 'aria-describedby': error ? errorId : undefined,
  } as const
  return (
    <div className="caption-length-filter" role="group" aria-label={t('标注字符数筛选')}>
      <span title={t('去掉首尾空白后计数，包含上下限')}>{t('字符数')}</span>
      <input {...inputProps} aria-label={t('最少字符数')} placeholder={t('最少')} value={value.min}
        onChange={event => onChange({ ...value, min: event.target.value.trim() })} />
      <span aria-hidden="true">–</span>
      <input {...inputProps} aria-label={t('最多字符数')} placeholder={t('最多')} value={value.max}
        onChange={event => onChange({ ...value, max: event.target.value.trim() })} />
      <button className="icon-button" type="button" aria-label={t('清空字符数筛选')} title={t('清空字符数筛选')}
        disabled={!value.min && !value.max} onClick={() => onChange({ min: '', max: '' })}>
        <X size={15} aria-hidden="true" />
      </button>
      {error && <span className="caption-error-text" role="alert" id={errorId}>{error}</span>}
    </div>
  )
}

// Match Python str.strip() in caption_chars. JS trim() drops BOM and misses
// NEXT LINE and the four ASCII separators. All these spaces are in the BMP.
function isCaptionSpace(char: string) {
  return /\p{White_Space}/u.test(char) || (char >= '\u001c' && char <= '\u001f')
}

function captionCharCount(text: string) {
  let start = 0
  let end = text.length
  while (start < end && isCaptionSpace(text[start])) start++
  while (end > start && isCaptionSpace(text[end - 1])) end--
  return Array.from(text.slice(start, end)).length
}

export function CaptionLength({ text }: { text: string | null }) {
  const count = captionCharCount(text ?? '')
  return <span className="caption-length" title={t('不计首尾空白')}>{t('{0} 字符', digits.format(count))}</span>
}

export function CaptionTextCell({ item }: { item: CaptionItem }) {
  return (
    <td className="caption-text-cell">
      {item.last_error && <span className="caption-error-text">{serviceError(item.last_error)}</span>}
      {item.caption && <div className="caption-excerpt" title={item.caption}>{item.caption}</div>}
      <CaptionLength text={item.caption} />
    </td>
  )
}
