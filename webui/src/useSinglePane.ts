import { useSyncExternalStore } from 'react'

const compact = window.matchMedia('(max-width: 1080px)')

function subscribe(onChange: () => void) {
  compact.addEventListener('change', onChange)
  return () => compact.removeEventListener('change', onChange)
}

export function useSinglePane() {
  return useSyncExternalStore(subscribe, () => compact.matches)
}
