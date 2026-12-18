import { t } from './i18n'
import { useState } from 'react'
import { ImageOff } from 'lucide-react'
import { imageUrl, type ImageType } from './api'

const unavailable = () => <ImageOff size={22} aria-label={t('暂无缩略图')} />

function ThumbnailImage({ src, alt }: { src: string; alt: string }) {
  const [failed, setFailed] = useState(false)
  return failed
    ? unavailable()
    : <img src={src} alt={alt} loading="lazy" decoding="async" onError={() => setFailed(true)} />
}

interface ThumbnailProps {
  id: string | number | null | undefined
  type: ImageType
  generationId?: string
  alt?: string
}

export default function Thumbnail({ id, type, generationId, alt = '' }: ThumbnailProps) {
  if (id == null || id === '') return unavailable()
  const src = imageUrl(id, type, 'thumbnail', generationId)
  return <ThumbnailImage key={src} src={src} alt={alt} />
}
