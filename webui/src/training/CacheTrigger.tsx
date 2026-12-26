import { useEffect, useState } from 'react'
import { request } from '../api'
import { t } from '../i18n'
import { evaluationPath, type EvaluationCheckpoint } from './evaluations'
import type { ExportedDataset, LoraAsset, TrainingCache, ValPromptSet } from './types'

interface TriggerOption { id: string; label: string; word: string }
interface TriggerGroup { label: string; items: TriggerOption[] }

// Auto evaluation resolves the word on the server from the selected weights.
// A blank string explicitly opts out. An existing cache keeps its snapshot.
export function triggerRequest(data: FormData) {
  const word = data.get('trigger_word')
  return typeof word === 'string' ? { trigger_word: word.trim() } : {}
}

export function triggerLabel(word?: string | null) {
  if (word == null) return t('旧缓存 · 按原文')
  return word ? t('触发词「{0}」', word) : t('不添加触发词')
}

export function FrozenTrigger({ cache, expected }: { cache: TrainingCache; expected?: string }) {
  const different = cache.trigger_word != null && expected != null && cache.trigger_word !== expected.trim()
  return <span className={different ? 'field-help scan-warning' : 'field-help'}>
    {triggerLabel(cache.trigger_word)}
    {different && <> · {t('与当前权重或数据集的触发词不同，将沿用缓存原文。')}</>}
  </span>
}

export function ValidationTrigger({ set, automatic, groups = [] }: {
  set: ValPromptSet; automatic?: string; groups?: TriggerGroup[]
}) {
  const [choice, setChoice] = useState(automatic == null ? 'none' : 'auto')
  const enabled = set.items.filter(item => item.use_trigger).length
  if (!enabled) return <span className="field-help">
    {t('此集合全部使用原文。可在集合中启用触发词，或移除旧触发词并另存。')}
  </span>
  const selected = groups.flatMap(g => g.items).find(item => item.id === choice)
  const stale = !selected && !['auto', 'none', 'custom'].includes(choice)
  return <div className="field">
    <label htmlFor="validation-trigger">{t('句首触发词（可选）')}</label>
    <select id="validation-trigger" value={stale ? '' : choice} required onChange={e => setChoice(e.target.value)}>
      {stale && <option value="" disabled>{t('触发词来源已失效，请重新选择。')}</option>}
      {automatic != null && <option value="auto">{t('自动获取')} · {triggerLabel(automatic)}</option>}
      <option value="none">{t('不添加触发词')}</option>
      <option value="custom">{t('自定义触发词')}</option>
      {groups.filter(g => g.items.length).map(g => <optgroup key={g.label} label={g.label}>
        {g.items.map(item => <option value={item.id} key={item.id}>{item.word} · {item.label}</option>)}
      </optgroup>)}
    </select>
    {choice === 'custom'
      ? <input key="custom" name="trigger_word" aria-label={t('自定义触发词')} required pattern=".*\S.*" maxLength={4000} />
      : choice !== 'auto' && <input type="hidden" name="trigger_word" value={selected?.word ?? ''} />}
    <span className="field-help">{t('允许添加触发词的样本有 {0} / {1} 条。集合正文保持不变。', enabled, set.items.length)}</span>
  </div>
}

// Standalone precaching has no weight to inherit from. Offer known words
// without requiring an available agent or a published LoRA to use the form.
export function CacheTrigger({ set, datasets, modelId }: {
  set: ValPromptSet; datasets: ExportedDataset[]; modelId?: string
}) {
  const [assets, setAssets] = useState<LoraAsset[]>([])
  const [checkpoints, setCheckpoints] = useState<EvaluationCheckpoint[]>([])
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    function load<T>(url: string, update: (items: T[]) => void) {
      request<{ items: T[] }>(url, { signal }).then(({ items }) => {
        if (!signal.aborted) update(items)
      }).catch(() => { if (!signal.aborted) setFailed(true) })
    }
    load<LoraAsset>('/loras/assets', setAssets)
    load<EvaluationCheckpoint>(`${evaluationPath}/checkpoints`, setCheckpoints)
    return () => controller.abort()
  }, [])
  const groups = [
    { label: t('训练数据集'), items: datasets.filter(ds => ds.trigger_word?.trim()).map(ds => ({
      id: 'dataset:' + ds.id, label: ds.display_name, word: ds.trigger_word,
    })) },
    { label: t('已发布的 LoRA'), items: assets.filter(a =>
      a.base_model_id === modelId && a.status === 'active' && a.trigger_word?.trim()).map(a => ({
      id: 'asset:' + a.id, label: a.name + ' · ' + a.version, word: a.trigger_word,
    })) },
    { label: t('训练 Checkpoint'), items: checkpoints.filter(c =>
      c.base_model_id === modelId && c.trigger_word?.trim()).map(c => ({
      id: 'checkpoint:' + c.id, label: c.job_name + ' · Step ' + c.step, word: c.trigger_word,
    })) },
  ]
  return <>
    <ValidationTrigger set={set} groups={groups} />
    {failed && <span className="field-help scan-warning">{t('部分触发词来源加载失败，仍可手动填写。')}</span>}
  </>
}
