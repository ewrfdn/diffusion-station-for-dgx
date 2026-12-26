import { serviceError, t } from './i18n'

export class ApiError extends Error {
  readonly status: number
  readonly retryAfterSeconds: number

  constructor(status: number, message: string, retryAfterSeconds = 0) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.retryAfterSeconds = retryAfterSeconds
  }
}

type RequestOptions = Omit<RequestInit, 'body'> & { body?: unknown }

export async function request<T = unknown>(path: string, { body, ...options }: RequestOptions = {}): Promise<T> {
  const response = await fetch(`/api${path}`, {
    credentials: 'same-origin',
    cache: 'no-store',
    ...options,
    ...(body === undefined ? {} : body instanceof FormData ? { body } : {
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  })
  const payload = await response.json().catch(() => null)
  const retryAfter = response.status === 429 ? response.headers.get('Retry-After') : null
  return readPayload<T>(path, response.status, payload, retryAfter)
}

export async function downloadZip(path: string, filename: string) {
  const response = await fetch(`/api${path}`, { credentials: 'same-origin', cache: 'no-store' })
  if (!response.ok) return readPayload<void>(path, response.status, await response.json().catch(() => null))
  const link = document.createElement('a')
  link.href = URL.createObjectURL(await response.blob())
  link.download = filename
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(link.href), 30_000)
}

function readPayload<T>(path: string, status: number, payload: unknown, retryAfter?: string | null): T {
  if (status < 200 || status >= 300) {
    if (status === 401 && !path.startsWith('/auth/')) {
      window.dispatchEvent(new Event('session-expired'))
    }
    const detail = (payload as { detail?: unknown } | null)?.detail
    const message = typeof detail === 'string'
      ? serviceError(detail)
      : Array.isArray(detail)
        ? detail.map((issue: { msg: string }) => serviceError(issue.msg)).join(' / ')
        : t('请求失败（{0}）', status)
    const seconds = retryAfter && /^\d+$/.test(retryAfter) ? Number(retryAfter) : 0
    throw new ApiError(status, message, Number.isSafeInteger(seconds) ? seconds : 0)
  }

  if (payload === null) {
    throw new ApiError(status, t('服务器返回了无法读取的数据。'))
  }
  return payload as T
}

// XHR exposes upload progress separately from the time spent processing the archive.
export function upload<T>(path: string, body: FormData, signal: AbortSignal, onProgress: (percent: number) => void) {
  return new Promise<T>((resolve, reject) => {
    signal.throwIfAborted()
    const xhr = new XMLHttpRequest()
    const abort = () => xhr.abort()
    xhr.open('POST', `/api${path}`)
    xhr.responseType = 'json'
    xhr.upload.onprogress = event => {
      if (event.lengthComputable && event.total) onProgress(Math.floor(100 * event.loaded / event.total))
    }
    xhr.upload.onload = () => onProgress(100)
    xhr.onload = () => {
      try {
        if (xhr.status === 413 && !xhr.response?.detail) {
          throw new ApiError(413, t('文件超过服务器或代理的上传限制，请拆分压缩包后重试。'))
        }
        resolve(readPayload<T>(path, xhr.status, xhr.response))
      } catch (error) {
        reject(error)
      }
    }
    xhr.onerror = () => reject(new ApiError(0, t('上传失败，请检查网络连接后重试。')))
    xhr.onabort = () => reject(signal.reason)
    xhr.onloadend = () => signal.removeEventListener('abort', abort)
    signal.addEventListener('abort', abort)
    xhr.send(body)
  })
}

export function describeError(error: unknown, fallback: string) {
  return error instanceof ApiError ? error.message : fallback
}

export const taskPath = (id: string) => `/tasks/${encodeURIComponent(id)}`
export const collectionPath = (id: string) => `/caption-collections/${encodeURIComponent(id)}`

export type ImageType = 'frame' | 'caption' | 'train_sample' | 'eval_sample' | 'preference_candidate'

export function imageUrl(id: string | number, type: ImageType, variant: 'thumbnail' | 'original', generationId?: string) {
  const generation = generationId ? `&generation_id=${encodeURIComponent(generationId)}` : ''
  return `/api/images/${encodeURIComponent(id)}?type=${type}&variant=${variant}${generation}`
}
