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
    return { error: '字符数须为非负整数', query: '' }
  }
  if ([min, max].some(value => !Number.isSafeInteger(Number(value)))) {
    return { error: '字符数过大，请缩小范围', query: '' }
  }
  if (min && max && Number(min) > Number(max)) {
    return { error: '最少字符数不能大于最多字符数', query: '' }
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
    <div className="caption-length-filter" role="group" aria-label="标注字符数筛选">
      <span title="去掉首尾空白后计数，包含上下限">字符数</span>
      <input {...inputProps} aria-label="最少字符数" placeholder="最少" value={value.min}
        onChange={event => onChange({ ...value, min: event.target.value.trim() })} />
      <span aria-hidden="true">–</span>
      <input {...inputProps} aria-label="最多字符数" placeholder="最多" value={value.max}
        onChange={event => onChange({ ...value, max: event.target.value.trim() })} />
      <button className="icon-button" type="button" aria-label="清空字符数筛选" title="清空字符数筛选"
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
  return <span className="caption-length" title="不计首尾空白">{digits.format(count)} 字符</span>
}

export function CaptionTextCell({ item }: { item: CaptionItem }) {
  return (
    <td className="caption-text-cell">
      {item.last_error && <span className="caption-error-text">{item.last_error}</span>}
      {item.caption && <div className="caption-excerpt" title={item.caption}>{item.caption}</div>}
      <CaptionLength text={item.caption} />
    </td>
  )
}
