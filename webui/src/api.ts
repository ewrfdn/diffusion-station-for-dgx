import { serviceError, t } from './i18n'

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

type RequestOptions = Omit<RequestInit, 'body'> & { body?: unknown }

export async function request<T = unknown>(path: string, { body, ...options }: RequestOptions = {}): Promise<T> {
  const response = await fetch(`/api${path}`, {
    credentials: 'same-origin',
    cache: 'no-store',
    ...options,
    ...(body === undefined ? {} : {
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  })
  const payload = await response.json().catch(() => null)
  return readPayload<T>(path, response.status, payload)
}

function readPayload<T>(path: string, status: number, payload: unknown): T {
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
    throw new ApiError(status, message)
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
