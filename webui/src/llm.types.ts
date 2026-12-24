export type Protocol = 'openai' | 'anthropic' | 'gemini'
export type AuthType = 'default' | 'bearer' | 'x-api-key' | 'x-goog-api-key' | 'both'

export interface Model {
  id: number
  name: string
  model_key: string
  status: 'enabled' | 'disabled' | 'default'
}

export interface Provider {
  id: number
  name: string
  protocol: Protocol
  base_url: string
  endpoint: string
  auth_type: AuthType
  stream: boolean
  status: 'enabled' | 'disabled'
  has_api_key: boolean
  models: Model[]
}

export type ProtocolDefaults = Record<Protocol, Pick<Provider, 'base_url' | 'endpoint'>>

export type TemplateType = 'caption' | 'dpo'

export interface PromptTemplate {
  id: number
  template_type: TemplateType
  name: string
  description: string
  role: 'system' | 'user'
  content: string
  task_count: number
  created_at: string
  updated_at: string
}
