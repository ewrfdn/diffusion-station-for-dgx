import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  const { API_PROXY_TARGET } = loadEnv(mode, process.cwd(), 'API_')
  const httpOptions = {
    host: '127.0.0.1',
    port: 8200,
    strictPort: true,
    proxy: {
      '/api': { target: API_PROXY_TARGET || 'http://127.0.0.1:8000' },
    },
  }

  return {
    plugins: [react()],
    server: httpOptions,
    preview: httpOptions,
  }
})
