import { TriangleAlert } from 'lucide-react'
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

const dimensions = [
  ['clarity', '清晰度'], ['cleanliness', '纯净度'], ['style', '画风信息'],
  ['structure', '主体结构'], ['composition', '构图空间'], ['information', '有效信息'],
] as const

function CaptionDimensions({ scores }: { scores: unknown }) {
  if (!scores || typeof scores !== 'object' || Array.isArray(scores)) return null
  const values = dimensions.map(([key, label]) => {
    const value = (scores as Record<string, unknown>)[key]
    const score = typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= 4 ? value : null
    return { key, label, score }
  })
  if (values.every(({ score }) => score === null)) return null
  return (
    <dl className="caption-dimensions" aria-label={t('六维评分')}>
      {values.map(({ key, label, score }) => (
        <div key={key}>
          <dt>{t(label)}</dt>
          <dd>
            {score === null ? '—' : <><strong>{score}</strong> / 4</>}
            <span className="caption-scale" aria-hidden="true">
              {[1, 2, 3, 4].map(step => (
                <span key={step} className={score !== null && score >= step ? 'filled' : undefined} />
              ))}
            </span>
          </dd>
        </div>
      ))}
    </dl>
  )
}

export function CaptionScore({ item, detailed = false }: { item: CaptionItem; detailed?: boolean }) {
  // Attributes can also be entered as free-form JSON. Show only saved, valid fields.
  const { total_score: score, grade, reason, decision, fatal_defect: fatal, scores } = item.attribute ?? {}
  const hasScore = typeof score === 'number' && Number.isInteger(score) && score >= 0 && score <= 100
  const hasGrade = typeof grade === 'string' && /^[SABCD]$/.test(grade)
  const note = typeof reason === 'string' ? reason.trim() : ''
  const label = [
    hasScore ? t('{0} 分', score) : '',
    hasGrade ? t('{0} 级', grade) : '',
  ].filter(Boolean).join(' · ')
  const badges = (
    <span className="caption-score-group">
      <span className={label ? 'caption-score' : 'caption-unscored'} title={detailed ? undefined : note || undefined}>
        {label || (fatal === null ? t('无法判读') : note ? t('暂无总分') : t('未评分'))}
      </span>
      {(decision === '保留' || decision === '复核' || decision === '排除') && (
        <span className="caption-decision" data-decision={decision}>{t(decision)}</span>
      )}
      {fatal === true && (
        <span className="caption-defect fatal"><TriangleAlert size={13} aria-hidden="true" />{t('硬伤')}</span>
      )}
      {detailed && fatal === false && <span className="caption-defect">{t('无硬伤')}</span>}
    </span>
  )
  if (!detailed) return badges
  return (
    <div className="viewer-caption-score">
      <span>{t('标注评分')}</span>{badges}
      <CaptionDimensions scores={scores} />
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
