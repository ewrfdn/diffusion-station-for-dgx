export const DEFAULT_COLOR = '#356BE2'
const STORAGE_KEY = 'diffusion-station.theme'
const valid = /^#[a-f\d]{6}$/i

export function savedColor() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY)
    if (saved && valid.test(saved)) return saved.toUpperCase()
  } catch { /* Storage can be unavailable in privacy mode. */ }
  return DEFAULT_COLOR
}

// Pick the higher-contrast label and lighten dark accents for text on navy surfaces.
export function applyColor(hex: string) {
  if (!valid.test(hex)) return
  const [r, g, b] = [1, 3, 5].map((start) => {
    const v = parseInt(hex.slice(start, start + 2), 16) / 255
    return v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4
  })
  const luminance = .2126 * r + .7152 * g + .0722 * b
  const style = document.documentElement.style
  style.setProperty('--theme', hex)
  style.setProperty('--accent-ink', luminance > .179 ? '#000' : '#fff')
  style.setProperty('--accent-mix', luminance < .075 ? '50%' : luminance < .32 ? '33%' : '6%')
}

export function saveColor(hex: string) {
  if (!valid.test(hex)) return
  applyColor(hex)
  try {
    localStorage.setItem(STORAGE_KEY, hex)
  } catch { /* Apply the chosen color even when it cannot be persisted. */ }
}
