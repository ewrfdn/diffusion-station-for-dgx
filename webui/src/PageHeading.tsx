import { createContext, useContext, useSyncExternalStore, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

export const HeadingTarget = createContext<HTMLDivElement | null>(null)

const wideLayout = '(min-width: 981px)'
function subscribe(notify: () => void) {
  const media = window.matchMedia(wideLayout)
  media.addEventListener('change', notify)
  return () => media.removeEventListener('change', notify)
}

// Keep each page in charge of its own title, back links and actions. On smaller
// screens the workspace toolbar shares the navigation row, so leave them inline.
export default function PageHeading({ children, className }: { children: ReactNode; className?: string }) {
  const target = useContext(HeadingTarget)
  const wide = useSyncExternalStore(subscribe, () => window.matchMedia(wideLayout).matches, () => false)
  const classes = className ? `page-heading ${className}` : 'page-heading'
  return target && wide
    ? createPortal(<div className={classes}>{children}</div>, target)
    : <header className={classes}>{children}</header>
}
