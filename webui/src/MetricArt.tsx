import { useId, type ReactNode } from 'react'
import type { LucideIcon } from 'lucide-react'
import './metrics.css'

export function Block({ x, y, size, depth, face, rack = false }: {
  x: number; y: number; size: number; depth: number; face: string; rack?: boolean
}) {
  const half = size / 2
  return (
    <g transform={`translate(${x} ${y})`} stroke="currentColor" strokeWidth=".85" strokeLinejoin="round">
      <path fill="#0c1425" d={`M${-size} 0H${size}v${depth}L0 ${half + depth}l${-size} ${-half}Z`} />
      <path fill="currentColor" fillOpacity=".28" d={`M${-size} 0L0 ${half}v${depth}l${-size} ${-half}Z`} />
      <path fill="currentColor" fillOpacity=".09" d={`M${size} 0L0 ${half}v${depth}l${size} ${-half}Z`} />
      <path fill={face} d={`M${-size} 0L0 ${-half}L${size} 0L0 ${half}Z`} />
      {rack && (
        <g strokeWidth="1.7" strokeLinecap="round">
          <path d="M-16 7l8 4M-5 12.5l.3.15" stroke="#cdeaff" />
          <path d="M5 12l10-5" opacity=".7" />
        </g>
      )}
    </g>
  )
}

export function MetricArt({ children }: { children: (face: string) => ReactNode }) {
  const id = useId()
  const face = `url(#${id}-face)`
  return (
    <svg viewBox="0 0 160 108" className="metric-art" aria-hidden="true">
      <defs>
        <pattern id={`${id}-grid`} width="32" height="16" patternUnits="userSpaceOnUse">
          <path d="M0 0L32 16M0 16L32 0" stroke="currentColor" opacity=".28" strokeWidth=".65" />
        </pattern>
        <linearGradient id={`${id}-face`} x2=".9" y2=".65">
          <stop stopColor="currentColor" stopOpacity=".91" />
          <stop offset="1" stopColor="currentColor" stopOpacity=".32" />
        </linearGradient>
      </defs>
      <path fill={`url(#${id}-grid)`} d="M0 0H160V108H0Z" />
      <g stroke="currentColor" fill="none" strokeWidth=".9">
        <path d="M20 102l38-19 12 6 24-12m18-8 27 13 20-10M106 49l37-19M34 53l34 17" opacity=".53" />
        <path d="M40 92l18-9M119 42.5l22-11" />
        <circle cx="40" cy="92" r="1.7" fill="currentColor" />
        <circle cx="139" cy="82" r="1.8" fill="currentColor" />
        <circle cx="143" cy="30" r="1.5" fill="currentColor" />
      </g>
      {children(face)}
    </svg>
  )
}

export function TaskArt({ icon: Icon }: { icon: LucideIcon }) {
  return (
    <MetricArt>
      {(face) => (
        <>
          <Block x={95} y={72} size={34} depth={4} face={face} />
          <Block x={95} y={65} size={29} depth={3} face={face} />
          <g transform="translate(95 43) skewY(-10)">
            <rect x="-25" y="-24" width="46" height="46" rx="10" fill="var(--surface)" stroke="currentColor" />
            <rect x="-21" y="-22" width="46" height="46" rx="10" fill="#111e32" stroke="currentColor" />
            <rect x="-21" y="-22" width="46" height="46" rx="10" fill={face} opacity=".42" />
            <Icon x="-12" y="-13" size={28} strokeWidth={1.6} />
          </g>
        </>
      )}
    </MetricArt>
  )
}
