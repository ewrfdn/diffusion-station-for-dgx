import { useState } from 'react'
import { Dialog } from '../components'
import { t } from '../i18n'
import { imageSource, modeLabel } from './validationImages'
import type { ImageMode } from './types'
import './validation-inputs.css'

export function InputThumbnail({ src, thumbnail, label, number }: {
  src: string; thumbnail: string; label: string; number?: number
}) {
  const [open, setOpen] = useState(false)
  return <>
    <button type="button" className="validation-thumbnail" title={label} aria-label={label} onClick={() => setOpen(true)}>
      <img loading="lazy" src={thumbnail} alt="" />
      {number !== undefined && <span>{number}</span>}
    </button>
    {open && <Dialog title={label} className="training-wide-dialog validation-full" onClose={() => setOpen(false)}>
      <img src={src} alt={label} />
    </Dialog>}
  </>
}

export function ValidationInputs({ id, mode, digests, type = 'generated', index }: {
  id: string; mode?: ImageMode; digests?: string[]; type?: 'generated' | 'val_cache'; index?: number
}) {
  if (!mode || !digests?.length) return null
  return <div className="validation-history">
    <span>{modeLabel(mode, digests.length)}</span>
    <div>
      {digests.map((digest, i) => <InputThumbnail key={`${digest}-${i}`} {...imageSource(type, id, i, index)}
        number={i + 1} label={t('输入图 {0}', i + 1)} />)}
    </div>
  </div>
}
