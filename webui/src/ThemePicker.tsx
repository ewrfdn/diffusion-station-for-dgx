import { t } from './i18n'
import { useId, useState } from 'react'
import { Check, Palette, RotateCcw, X } from 'lucide-react'
import { DEFAULT_COLOR, savedColor, saveColor } from './theme'
import './theme-picker.css'

const swatches = () => [
  [t('蓝色'), DEFAULT_COLOR], [t('青色'), '#12B5CA'], [t('薄荷绿'), '#2DC997'],
  [t('紫色'), '#8762EE'], [t('玫红'), '#EA609C'], [t('橙色'), '#FF843D'],
]

export default function ThemePicker() {
  const id = useId()
  const [color, setColor] = useState(savedColor)
  const [input, setInput] = useState(color)
  function choose(next: string) {
    saveColor(next)
    setColor(next)
    setInput(next)
  }
  return (
    <>
      <button className="theme-trigger" type="button" aria-label={t('主题色')} title={t('主题色')} popoverTarget={id}>
        <Palette size={18} aria-hidden="true" /><span>{t('主题色')}</span><i />
      </button>
      <div id={id} popover="auto" className="theme-picker" role="dialog" aria-label={t('主题色')}>
        <header>
          <strong>{t('主题色')}</strong>
          <button type="button" aria-label={t('关闭')} className="icon-button" popoverTarget={id} popoverTargetAction="hide"><X size={17} /></button>
        </header>
        <div className="theme-swatches">
          {swatches().map(([name, hex]) => (
            <button key={hex} type="button" aria-label={name} title={name} aria-pressed={color === hex}
              style={{ backgroundColor: hex }} onClick={() => choose(hex)}>
              {color === hex && <Check size={16} strokeWidth={2.6} aria-hidden="true" />}
            </button>
          ))}
        </div>
        <div className="theme-fields">
          <input type="color" aria-label={t('自定义颜色')} value={color} onChange={(event) => choose(event.target.value.toUpperCase())} />
          <input type="text" aria-label={t('颜色代码')} value={input} spellCheck={false} maxLength={7}
            onFocus={(event) => event.target.select()}
            onChange={(event) => {
              const value = event.target.value.toUpperCase()
              setInput(value)
              if (/^#?[\dA-F]{6}$/.test(value)) choose(value.startsWith('#') ? value : '#' + value)
            }}
            onBlur={() => setInput(color)}
            onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur() }}
          />
          <button className="icon-button" type="button" title={t('恢复默认蓝色')} aria-label={t('恢复默认蓝色')} onClick={() => choose(DEFAULT_COLOR)}>
            <RotateCcw size={16} />
          </button>
        </div>
      </div>
    </>
  )
}
