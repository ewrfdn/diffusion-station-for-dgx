import { t } from '../i18n'

export function TriggerCheckbox({ index, checked, onChange }: {
  index: number; checked: boolean; onChange: (enabled: boolean) => void
}) {
  return <label className="checkbox-label validation-trigger">
    <input type="checkbox" aria-label={t('第 {0} 条使用触发词', index + 1)} checked={checked}
      onChange={event => onChange(event.target.checked)} />
    {t('使用触发词')}
  </label>
}

export function TriggerActions({ items, onChange }: {
  items: { use_trigger?: boolean }[]; onChange: (enabled: boolean) => void
}) {
  const count = items.filter(row => row.use_trigger).length
  return <div className="validation-trigger-actions">
    <p className="field-help">{t('生成缓存时，勾选的提示词会加上所选触发词。无触发词对照请取消勾选。')}</p>
    <button type="button" className="button subtle" disabled={count === items.length}
      onClick={() => onChange(true)}>{t('全部启用')}</button>
    <button type="button" className="button subtle" disabled={!count}
      onClick={() => onChange(false)}>{t('全部关闭')}</button>
  </div>
}
