import { t } from './i18n'

export const detailFirst = 'detail-first-v1'

export default function DpoScoringHint({ content }: { content: string }) {
  if (!content.split(/\r\n?|\n/).some(line => line.trim() === '评分协议 ' + detailFirst)) return null
  return (
    <p className="field-help">
      <strong>{t('已启用细节优先 60/40')}</strong>
      {' '}{t('细节满分 60 分，有硬伤直接记 0 分。细节达到 30 分后，再评原提示词遵循度（40 分）。')}
    </p>
  )
}
