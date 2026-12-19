import { t } from './i18n'
import { useId } from 'react'
import { X } from 'lucide-react'

interface Range {
  min: string
  max: string
}

export const emptyCaptionRanges = { length: { min: '', max: '' }, score: { min: '', max: '' } }
type CaptionRanges = typeof emptyCaptionRanges

function lengthError({ min, max }: Range) {
  if ([min, max].some(value => !/^\d*$/.test(value))) {
    return t('字符数须为非负整数')
  }
  if ([min, max].some(value => !Number.isSafeInteger(Number(value)))) {
    return t('字符数过大，请缩小范围')
  }
  return min && max && Number(min) > Number(max) ? t('最少字符数不能大于最多字符数') : ''
}

function scoreError({ min, max }: Range) {
  if ([min, max].some(value => !/^\d*$/.test(value) || Number(value) > 100)) {
    return t('评分须为 0 到 100 的整数')
  }
  return min && max && Number(min) > Number(max) ? t('最低分不能高于最高分') : ''
}

export function captionFilters(search: string, { length, score }: CaptionRanges) {
  const errors = { length: lengthError(length), score: scoreError(score) }
  if (errors.length || errors.score) return { errors, query: '' }

  const filters = new URLSearchParams()
  if (search.trim()) filters.set('q', search.trim())
  if (length.min) filters.set('min_caption_chars', String(Number(length.min)))
  if (length.max) filters.set('max_caption_chars', String(Number(length.max)))
  if (score.min) filters.set('min_total_score', String(Number(score.min)))
  if (score.max) filters.set('max_total_score', String(Number(score.max)))
  return { errors, query: filters.toString() }
}

interface FilterProps {
  kind: keyof CaptionRanges
  value: Range
  error: string
  onChange: (range: Range) => void
}

function RangeFilter({ kind, value, error, onChange }: FilterProps) {
  const errorId = useId()
  const score = kind === 'score'
  const clear = score ? t('清空评分筛选') : t('清空字符数筛选')
  const inputProps = {
    type: 'text', inputMode: 'numeric', autoComplete: 'off',
    'aria-invalid': !!error, 'aria-describedby': error ? errorId : undefined,
  } as const
  return (
    <div className="caption-range-filter" role="group" aria-label={score ? t('按标注评分筛选') : t('标注字符数筛选')}>
      <span title={score ? t('评分范围包含上下限，筛选时排除未评分项') : t('去掉首尾空白后计数，包含上下限')}>
        {score ? t('评分') : t('字符数')}
      </span>
      <input {...inputProps} aria-label={score ? t('最低分') : t('最少字符数')} placeholder={score ? '0' : t('最少')} value={value.min}
        onChange={event => onChange({ ...value, min: event.target.value.trim() })} />
      <span aria-hidden="true">–</span>
      <input {...inputProps} aria-label={score ? t('最高分') : t('最多字符数')} placeholder={score ? '100' : t('最多')} value={value.max}
        onChange={event => onChange({ ...value, max: event.target.value.trim() })} />
      <button className="icon-button" type="button" aria-label={clear} title={clear}
        disabled={!value.min && !value.max} onClick={() => onChange({ min: '', max: '' })}>
        <X size={15} aria-hidden="true" />
      </button>
      {error && <span className="caption-error-text" role="alert" id={errorId}>{error}</span>}
    </div>
  )
}

interface CaptionFiltersProps {
  value: CaptionRanges
  errors: { length: string; score: string }
  onChange: (ranges: CaptionRanges) => void
}

export function CaptionFilters({ value, errors, onChange }: CaptionFiltersProps) {
  return (
    <div className="caption-ranges">
      <RangeFilter kind="length" value={value.length} error={errors.length} onChange={length => onChange({ ...value, length })} />
      <RangeFilter kind="score" value={value.score} error={errors.score} onChange={score => onChange({ ...value, score })} />
    </div>
  )
}
