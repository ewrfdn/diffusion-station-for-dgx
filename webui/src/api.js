export class ApiError extends Error {
  constructor(status, message) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

export async function request(path, { body, ...options } = {}) {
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
      ? detail
      : Array.isArray(detail)
        ? detail.map((issue) => issue.msg).join(' / ')
        : `请求失败（${response.status}）`
    throw new ApiError(response.status, message)
  }

  if (payload === null) {
    throw new ApiError(response.status, '服务器返回了无法读取的数据。')
  }
  return payload
}

export function describeError(error, fallback) {
  return error instanceof ApiError ? error.message : fallback
}

export const taskPath = (id) => `/tasks/${encodeURIComponent(id)}`
