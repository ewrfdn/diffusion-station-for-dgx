import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import { applyColor, savedColor } from './theme'
import './styles.css'
import './workspace.css'
import './directory-picker.css'

applyColor(savedColor())

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
