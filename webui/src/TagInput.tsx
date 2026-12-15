export function parseTags(input: string) {
  const tags = Array.from(new Set(input.split(/[,，、\n]/u).map(value => value.trim()).filter(Boolean)))
  const error = tags.length > 100 ? '最多填写 100 个标签。'
    : tags.some(tag => Array.from(tag).length > 80) ? '单个标签最多 80 字。' : ''
  return { tags, error }
}

interface TagInputProps {
  value: string
  onChange: (value: string) => void
  disabled?: boolean
}

export default function TagInput({ value, onChange, disabled }: TagInputProps) {
  const { error } = parseTags(value)
  return (
    <label className="field">
      <span>标签 <span className="field-help">可选，用逗号分隔</span></span>
      <input type="text" value={value} disabled={disabled} aria-invalid={!!error}
        placeholder="例如：城市，夜景，街道" onChange={event => onChange(event.target.value)} />
      {error && <span className="caption-error-text" role="alert">{error}</span>}
    </label>
  )
}
