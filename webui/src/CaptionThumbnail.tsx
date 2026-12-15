import { useState } from 'react'
import { ImageOff } from 'lucide-react'

const unavailable = <ImageOff size={22} aria-label="暂无缩略图" />

function ThumbnailImage({ src, alt }: { src: string; alt: string }) {
  const [failed, setFailed] = useState(false)
  return failed
    ? unavailable
    : <img src={src} alt={alt} loading="lazy" decoding="async" onError={() => setFailed(true)} />
}

export default function CaptionThumbnail({ sha256, alt = '' }: { sha256?: string | null; alt?: string }) {
  if (typeof sha256 !== 'string' || !/^[0-9a-f]{64}$/i.test(sha256)) return unavailable
  const src = `/api/thumbnails/${sha256.toLowerCase()}.webp`
  return <ThumbnailImage key={src} src={src} alt={alt} />
}
