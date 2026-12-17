import { t } from './i18n'
import { useState } from 'react'
import { ImageOff, LoaderCircle, Scan } from 'lucide-react'
import './caption-viewer.css'

export default function ViewerImage({ src, alt }: { src: string; alt: string }) {
  const [dimensions, setDimensions] = useState('')
  const [failed, setFailed] = useState(false)
  const [actualSize, setActualSize] = useState(false)

  return (
    <div className="viewer-stage">
      {failed ? (
        <div className="viewer-image-error">
          <ImageOff size={28} aria-hidden="true" />
          <p>{t('无法读取原图')}</p>
          <button type="button" className="button secondary" onClick={() => setFailed(false)}>{t('重试')}</button>
        </div>
      ) : (
        <div className={`viewer-image${actualSize ? ' actual-size' : ''}`}>
          <img src={src} alt={alt} onError={() => setFailed(true)}
            onLoad={({ currentTarget: image }) => setDimensions(`${image.naturalWidth} × ${image.naturalHeight}`)} />
          {!dimensions && <LoaderCircle className="spin" aria-label={t('正在加载原图')} size={24} />}
        </div>
      )}
      {dimensions && !failed && (
        <button type="button" className="button viewer-scale" title={actualSize ? t('适应窗口') : t('原始尺寸')}
          aria-label={t('原始尺寸')} aria-pressed={actualSize} onClick={() => setActualSize(!actualSize)}>
          <Scan size={16} aria-hidden="true" />{dimensions}
        </button>
      )}
    </div>
  )
}
