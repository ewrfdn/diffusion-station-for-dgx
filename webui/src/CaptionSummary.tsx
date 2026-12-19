import { serviceError, t } from './i18n'
import { digits } from './components'
import type { CaptionItem } from './tasks.types'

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

export function CaptionScore({ item, detailed = false }: { item: CaptionItem; detailed?: boolean }) {
  // Attributes can also be entered as free-form JSON. Show only saved, valid fields.
  const { total_score: score, grade, reason } = item.attribute ?? {}
  const hasScore = typeof score === 'number' && Number.isInteger(score) && score >= 0 && score <= 100
  const hasGrade = typeof grade === 'string' && /^[SABCD]$/.test(grade)
  const note = typeof reason === 'string' ? reason.trim() : ''
  const label = [
    hasScore ? t('{0} 分', score) : '',
    hasGrade ? t('{0} 级', grade) : '',
  ].filter(Boolean).join(' · ')
  const badge = (
    <span className={label ? 'caption-score' : 'caption-unscored'} title={detailed ? undefined : note || undefined}>
      {label || (note ? t('暂无总分') : t('未评分'))}
    </span>
  )
  if (!detailed) return badge
  return (
    <div className="viewer-caption-score">
      <span>{t('标注评分')}</span>{badge}
      {note && <p>{note}</p>}
    </div>
  )
}

export function CaptionSummary({ item }: { item: CaptionItem }) {
  return (
    <span className="caption-summary">
      <CaptionScore item={item} />
      <CaptionLength text={item.caption} />
    </span>
  )
}

export function CaptionTextCell({ item }: { item: CaptionItem }) {
  return (
    <td className="caption-text-cell">
      {item.last_error && <span className="caption-error-text">{serviceError(item.last_error)}</span>}
      {item.caption && <div className="caption-excerpt" title={item.caption}>{item.caption}</div>}
      <CaptionSummary item={item} />
    </td>
  )
}
