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

  if (!response.ok) {
    if (response.status === 401 && !path.startsWith('/auth/')) {
      window.dispatchEvent(new Event('session-expired'))
    }
    const detail = payload?.detail
    const message = typeof detail === 'string'
      ? serviceError(detail)
      : Array.isArray(detail)
        ? detail.map((issue: { msg: string }) => serviceError(issue.msg)).join(' / ')
        : t('请求失败（{0}）', response.status)
    throw new ApiError(response.status, message)
  }

  if (payload === null) {
    throw new ApiError(response.status, t('服务器返回了无法读取的数据。'))
  }
  return payload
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
