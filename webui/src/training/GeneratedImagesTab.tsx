import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, ExternalLink, ImageOff, Images, LoaderCircle, Search } from 'lucide-react'
import { describeError, imageUrl, request } from '../api'
import { Dialog, Notice, StatePanel, Status, digits, formatBytes, formatDate, statusLabels } from '../components'
import { serviceError, t } from '../i18n'
import Thumbnail from '../Thumbnail'
import { ValidationInputs } from './ValidationInputs'
import { requiresImageProbe } from './modelProfiles'
import type { ImageMode } from './types'
import { activeGenerationRefreshMs, trainingRefreshMs } from './polling'
import './generated-images.css'

const pageSize = 24
const statuses = ['pending', 'running', 'succeeded', 'failed', 'cancelled'] as const
const origins = {
  get train_sample() { return t('验证采样') },
  get eval_sample() { return t('独立评测') },
  get preference_candidate() { return t('DPO 候选图') },
}
const fileStates = {
  get none() { return t('尚未出图') },
  get unverified() { return t('待核验') },
  get available() { return t('可用') },
  get missing() { return t('原图缺失') },
  get invalid() { return t('原图校验异常') },
  get purged() { return t('原图已清理') },
}

interface Generation {
  id: string
  origin: keyof typeof origins
  status: typeof statuses[number]
  retry_count: number
  error_detail: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  elapsed_ms: number | null
  model_id: string
  checkpoint_id: string | null
  prompt_cache_id: string | null
  encoding_key: string | null
  sample_id: string | null
  file_state: keyof typeof fileStates
  file_width: number | null
  file_height: number | null
  file_size_bytes: number | null
  file_relpath: string | null
  file_sha256: string | null
  params: {
    positive_prompt: string
    mode?: ImageMode
    image_sha256s?: string[]
    negative_prompt: string | null
    seed: string
    width: number | null
    height: number | null
    steps: number
    cfg_scale: number
    lora_weight: number | null
    runtime: { checkpoint_id?: string | null; model_profile_id?: string; image_digest?: string }
    source: {
      step?: number; job_id?: string; run_id?: string; lora_name?: string; lora_version?: string
      source_type?: string; base_model_name?: string
    }
  }
}

function previewId(item: Generation) {
  // A retained record can outlive its sample. Never fall back to the old sample ID in params.
  return item.status === 'succeeded' && (item.file_state === 'available' || item.file_state === 'unverified')
    ? item.sample_id : null
}

function unavailable(item: Generation) {
  if (item.status !== 'succeeded') return statusLabels[item.status]
  return item.file_state === 'available' || item.file_state === 'unverified'
    ? t('原图不可用') : fileStates[item.file_state]
}

function sourceName({ origin, params }: Generation) {
  if (params.source.source_type === 'base') return `${origins[origin]} · ${t('仅基模')}`
  return params.source.step != null ? `${origins[origin]} · Step ${params.source.step}` : origins[origin]
}

function dimensions(width: number | null, height: number | null) {
  return width && height ? `${width} × ${height}` : '—'
}

export function GenerationCard({ item, onOpen }: { item: Generation; onOpen: () => void }) {
  const sampleId = previewId(item)
  return (
    <button className="generation-card" type="button" onClick={onOpen}>
      <span className="generation-thumb">
        {sampleId ? <Thumbnail id={sampleId} type={item.origin} generationId={item.id} /> : (
          <><ImageOff size={22} aria-hidden="true" />{unavailable(item)}</>
        )}
      </span>
      <span className="generation-info">
        <span className="generation-line"><strong>{sourceName(item)}</strong><Status status={item.status} /></span>
        <span className="generation-prompt">{item.params.positive_prompt || '—'}</span>
        <span className="generation-line">
          <time dateTime={item.created_at}>{formatDate(item.created_at)}</time>
          <span>{dimensions(item.file_width, item.file_height)}</span>
        </span>
      </span>
    </button>
  )
}

export function GenerationDialog({ item, onClose }: { item: Generation; onClose: () => void }) {
  const [failed, setFailed] = useState(false)
  const sampleId = previewId(item)
  const src = sampleId && imageUrl(sampleId, item.origin, 'original', item.id)
  const p = item.params
  const qwen = p.runtime.model_profile_id === 'qwen_image_21'
  const fields = [
    ['Seed', p.seed],
    [t('模型 ID'), item.model_id],
    ...(requiresImageProbe(p.runtime.model_profile_id)
      ? [[t('模型插件'), p.runtime.model_profile_id], [t('镜像摘要'), p.runtime.image_digest]] as const : []),
    ...(p.source.source_type === 'base'
      ? [[t('基座模型'), p.source.base_model_name]] as const
      : [['Checkpoint', item.checkpoint_id ?? p.runtime.checkpoint_id]] as const),
    [t('重试次数'), item.retry_count],
    [t('请求尺寸'), dimensions(p.width, p.height)],
    [t('原图尺寸'), dimensions(item.file_width, item.file_height)],
    [t('推理步数'), p.steps],
    ['CFG', p.cfg_scale],
    ...(p.source.source_type === 'base' ? [] : [[t('LoRA 权重'), p.lora_weight]] as const),
    [t('验证词缓存'), item.prompt_cache_id],
    [t('编码键'), item.encoding_key],
    [t('来源任务或批次'), p.source.job_id ?? p.source.run_id],
    [t('生成记录 ID'), item.id],
    [t('创建时间'), formatDate(item.created_at)],
    [t('开始时间'), formatDate(item.started_at)],
    [t('结束时间'), formatDate(item.finished_at)],
    [t('耗时'), item.elapsed_ms == null ? null : `${digits.format(item.elapsed_ms)} ms`],
    [t('文件状态'), item.status === 'succeeded' && (!sampleId || failed) ? unavailable(item) : fileStates[item.file_state]],
    [t('体积'), formatBytes(item.file_size_bytes)],
    [t('文件路径'), item.file_relpath],
    [t('原图 SHA-256'), item.file_sha256],
  ] as const
  return (
    <Dialog title={sourceName(item)} className="eval-review" onClose={onClose}>
      <div className="generation-preview">
        {src && !failed ? (
          <a className="eval-original" href={src} target="_blank" rel="noreferrer">
            <img src={src} className={qwen ? 'rgba-preview' : undefined} alt={sourceName(item)} onError={() => setFailed(true)} />
            <span><ExternalLink size={14} />{t('查看原图')}</span>
          </a>
        ) : (
          <div className="generation-thumb"><ImageOff aria-hidden="true" />{unavailable(item)}</div>
        )}
        <div className="dialog-body">
          <div className="generation-line"><Status status={item.status} /><span>{formatDate(item.created_at)}</span></div>
          {qwen && src && !failed && <a className="text-link" href={src} download>{t('下载 PNG 原图')}</a>}
          {item.error_detail && <Notice>{serviceError(item.error_detail)}</Notice>}
          <p className="eval-text">{p.positive_prompt || '—'}</p>
          <ValidationInputs id={item.id} mode={p.mode} digests={p.image_sha256s} />
          {p.negative_prompt && <p className="eval-text"><strong>{t('负向提示词')}</strong>{'\n'}{p.negative_prompt}</p>}
          <dl>{fields.map(([label, value]) => (
            <div key={label}><dt>{label}</dt><dd>{value ?? '—'}</dd></div>
          ))}</dl>
          <details>
            <summary>{t('完整生成参数')}</summary>
            <pre>{JSON.stringify(p, null, 2)}</pre>
          </details>
        </div>
      </div>
    </Dialog>
  )
}

const defaults = { origin: '', status: '', field: 'model_id', value: '', page: 0 }
interface HistoryPage { items: Generation[]; total: number }

export default function GeneratedImagesTab({ refreshKey }: { refreshKey: number }) {
  const [filters, setFilters] = useState(defaults)
  const [search, setSearch] = useState('')
  const [history, setHistory] = useState<HistoryPage | null>(null)
  const [error, setError] = useState('')
  const [preview, setPreview] = useState<Generation | null>(null)
  const pages = Math.ceil((history?.total ?? 0) / pageSize)

  function change(next: Partial<typeof defaults>) {
    setFilters({ ...filters, page: 0, ...next })
    setHistory(null)
    setError('')
  }

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    let timer: number
    const { page, status, origin, field, value } = filters
    const params = new URLSearchParams({ limit: String(pageSize), offset: String(page * pageSize) })
    if (origin) params.set('origin', origin)
    if (status) params.set('status', status)
    if (value) params.set(field, field === 'file_sha256' ? value.toLowerCase() : value)
    async function load() {
      let delay = trainingRefreshMs
      try {
        const result = await request<HistoryPage>(`/generated-images?${params}`, { signal })
        if (signal.aborted) return
        if (page && page * pageSize >= result.total) {
          setFilters({ ...filters, page: Math.max(0, Math.ceil(result.total / pageSize) - 1) })
          return
        }
        setHistory(result)
        setPreview((old) => old && (result.items.find((item) => item.id === old.id) ?? old))
        setError('')
        if (result.items.some((item) => item.status === 'running' || item.status === 'pending')) {
          delay = activeGenerationRefreshMs
        }
      } catch (failure) {
        if (!signal.aborted) setError(describeError(failure, t('加载生成记录失败')))
      }
      if (!signal.aborted) timer = window.setTimeout(load, delay)
    }
    load()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [filters, refreshKey])

  return (
    <section className="panel generation-history">
      <header className="panel-heading">
        <h2>{t('生成记录')} {history && <span className="training-pill">{digits.format(history.total)}</span>}</h2>
        {pages > 1 && (
          <nav className="sample-pager" aria-label={t('生成记录分页')}>
            <button type="button" className="icon-button" disabled={!filters.page}
              aria-label={t('上一页')} onClick={() => change({ page: filters.page - 1 })}><ChevronLeft size={18} /></button>
            <span>{filters.page + 1} / {pages}</span>
            <button type="button" className="icon-button" disabled={filters.page + 1 >= pages}
              aria-label={t('下一页')} onClick={() => change({ page: filters.page + 1 })}><ChevronRight size={18} /></button>
          </nav>
        )}
      </header>
      <form className="generation-filters" onSubmit={(e) => { e.preventDefault(); change({ value: search.trim() }) }}>
        <select aria-label={t('生成来源')} value={filters.origin} onChange={(e) => change({ origin: e.target.value })}>
          <option value="">{t('全部来源')}</option>
          {Object.entries(origins).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>
        <select aria-label={t('生成状态')} value={filters.status} onChange={(e) => change({ status: e.target.value })}>
          <option value="">{t('全部状态')}</option>
          {statuses.map((key) => <option key={key} value={key}>{statusLabels[key]}</option>)}
        </select>
        <select aria-label={t('精确匹配字段')} value={filters.field} onChange={(e) => {
          setSearch('')
          change({ field: e.target.value, value: '' })
        }}>
          <option value="model_id">{t('模型 ID')}</option>
          <option value="checkpoint_id">Checkpoint ID</option>
          <option value="file_sha256">{t('原图 SHA-256')}</option>
        </select>
        <input type="search" value={search} placeholder={t('输入完整值')} aria-label={t('输入完整值')}
          pattern={filters.field === 'file_sha256' ? '[0-9a-fA-F]{64}' : undefined}
          onChange={(e) => { setSearch(e.target.value); if (!e.target.value && filters.value) change({ value: '' }) }} />
        <button className="button secondary" type="submit"><Search size={15} />{t('筛选')}</button>
      </form>
      {error && <Notice>{error}</Notice>}
      {!history && !error && <div className="inline-loading"><LoaderCircle size={18} className="spin" />{t('加载中…')}</div>}
      {history?.total === 0 && <StatePanel icon={Images} title={t('没有匹配的生成记录')} />}
      {!!history?.items.length && (
        <div className="generation-grid">
          {history.items.map((item) => <GenerationCard key={item.id} item={item} onOpen={() => setPreview(item)} />)}
        </div>
      )}
      {preview && <GenerationDialog item={preview} onClose={() => setPreview(null)} />}
    </section>
  )
}
