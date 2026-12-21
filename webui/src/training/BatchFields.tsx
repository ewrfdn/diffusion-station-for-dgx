import { useEffect, useState } from 'react'
import { request } from '../api'
import { digits, serviceError, t } from '../i18n'
import { batchParams, epochPlan, type JobForm } from './jobs'
import type { ClusterStatus, TrainingCache } from './types'

interface BatchSizes {
  micro_batch_sizes: number[]
  image_digest: string
  reason?: string | null
}

export function batchSizesPath(cacheId: string, backendId: string, nodes: string[]) {
  const query = new URLSearchParams({ train_cache_id: cacheId, backend_id: backendId })
  for (const node of nodes) query.append('target_nodes', node)
  return `/training/batch-sizes?${query}`
}

export function useTrainingBatch(form: JobForm, cache: TrainingCache | undefined, cluster: ClusterStatus | null, multiNode: boolean) {
  const nodes = form.dual_node ? ['spark-0', 'spark-1'] : ['spark-0']
  const path = cache ? batchSizesPath(cache.id, form.backend_id, nodes) : ''
  const [result, setResult] = useState<{ path: string; sizes: BatchSizes }>()
  // Recheck the resolved image on each parent refresh, even when the cache ID stays the same.
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    const { signal } = controller
    request<BatchSizes>(path, { signal })
      .then((sizes) => {
        if (!signal.aborted) setResult({ path, sizes })
      })
      .catch(() => {
        if (!signal.aborted) setResult({ path, sizes: { micro_batch_sizes: [1], image_digest: '' } })
      })
    return () => controller.abort()
  }, [path, cache])

  const sizes = result?.path === path ? result.sizes : undefined
  const batch = batchParams(Number(form.micro_batch_size), Number(form.gradient_accumulation_steps), nodes)
  const workerOffline = cluster?.agent_online && !cluster.nodes.some((n) => n.node_id === 'spark-1' && n.online)
  const nodeError = !multiNode ? t('当前后端仅支持单机，请切换训练节点。')
    : workerOffline ? t('Spark-1 未在线，请切换为单机或等待节点恢复。') : ''
  return trainingBatch(batch, cache?.item_count, sizes, nodeError)
}

export function trainingBatch(batch: ReturnType<typeof batchParams>, count?: number, sizes?: BatchSizes, nodeError = '') {
  const tooSmall = count !== undefined && count > 0 && count < 2 * batch.nodes.length
  const options = !tooSmall && sizes?.image_digest && Array.isArray(sizes.micro_batch_sizes) &&
    sizes.micro_batch_sizes.includes(2) ? [1, 2] : [1]
  const checking = count !== undefined && !sizes
  let message = ''
  if (tooSmall) message = t('每机 2 张至少需要 {0} 张训练图。', 2 * batch.nodes.length)
  else if (checking) message = t('正在检查训练镜像支持的批量…')
  else if (sizes && options.length === 1) message = sizes.reason
    ? serviceError(sizes.reason) : t('未确认训练镜像支持多图，仅可选择每机 1 张。')

  let error = ''
  if (batch.nodes.length > 1 && nodeError) {
    error = nodeError
  } else if (!Number.isInteger(batch.gradAccum) || batch.gradAccum < 1 || batch.gradAccum > 256) {
    error = t('梯度累积步数必须为 1 到 256 的整数。')
  } else if (!options.includes(batch.microBatch) && (!checking || tooSmall || batch.microBatch !== 2)) {
    error = t('请选择支持的每机 Batch Size（{0}）。', options.join(' / '))
  }
  const blocked = !!error || !options.includes(batch.microBatch)
  return { ...batch, options, singleOnly: !!nodeError, message, error, blocked, plan: epochPlan(batch, count) }
}

interface BatchFieldsProps {
  form: JobForm
  batch: ReturnType<typeof useTrainingBatch>
  onChange: (form: JobForm) => void
}

export default function BatchFields({ form, batch, onChange }: BatchFieldsProps) {
  const { microBatch, gradAccum, nodes, globalBatch, perForward, options, singleOnly, message, error, plan } = batch
  const [previousBatch, setPreviousBatch] = useState(0)
  const effective = plan?.effective ?? globalBatch
  const suggested = previousBatch / perForward
  const canPreserve = previousBatch !== effective && Number.isInteger(suggested) && suggested > 0 && suggested <= 256 &&
    (!plan || previousBatch <= plan.used + plan.dropped)
  const epochs = Number(form.epochs)
  function updateSize(change: Partial<JobForm>) {
    setPreviousBatch(effective)
    onChange({ ...form, ...change })
  }
  function updateAccumulation(value: string | number) {
    setPreviousBatch(0)
    onChange({ ...form, gradient_accumulation_steps: value })
  }
  return (
    <div className="training-batch">
      <div className="training-three-col">
        <label className="field">
          {t('训练节点')}
          <select value={form.dual_node ? 'dual' : 'single'} onChange={(e) => updateSize({ dual_node: e.target.value === 'dual' })}>
            <option value="single">{t('单机（Spark-0）')}</option>
            <option value="dual" disabled={singleOnly}>{t('双机 DDP（Spark-0 + Spark-1）')}</option>
          </select>
        </label>
        <label className="field">
          {t('每机 Batch Size')}
          <select required value={form.micro_batch_size} onChange={(e) => updateSize({ micro_batch_size: Number(e.target.value) })}>
            {!options.includes(microBatch) && <option disabled value={form.micro_batch_size}>{form.micro_batch_size}</option>}
            {options.map((size) => <option key={size} value={size}>{size}</option>)}
          </select>
        </label>
        <label className="field">
          {t('梯度累积步数')}
          <input type="number" required min={1} max={256} step={1} value={form.gradient_accumulation_steps}
            onChange={(e) => updateAccumulation(e.target.value)} />
        </label>
      </div>
      <div className="training-batch-summary field-help" aria-live="polite">
        {message && <span>{message}</span>}
        {error && <span role="alert">{error}</span>}
        {!batch.blocked && (
          <>
            <div>
              <strong>
                {t('每机 {0} 张 × {1} 台 × 累积 {2} 次', microBatch, nodes.length, plan?.accumulation ?? gradAccum)}
                {' = '}{t('每次更新 {0} 张', effective)}
              </strong>
              {canPreserve && <button type="button" className="text-link button-reset" onClick={() => updateAccumulation(suggested)}>
                {t('改为累积 {0} 次，保持每次更新 {1} 张', suggested, previousBatch)}
              </button>}
            </div>
            {plan && Number.isInteger(epochs) && epochs > 0 ? (
              <>
                {(plan.accumulation < gradAccum || plan.repeated > 0) && (
                  <span className="training-batch-warning">
                    {t('样本不足一次完整更新，预计实际累积 {0} 次，每次更新 {1} 张。', plan.accumulation, plan.effective)}
                    {plan.repeated > 0 && t('其中重复 {0} 张。', plan.repeated)}
                  </span>
                )}
                <span>{t('按缓存估算，每轮使用 {0} 张，舍弃 {1} 张，更新 {2} 步。{3} 轮共 {4} 步。',
                  digits.format(plan.used), digits.format(plan.dropped), digits.format(plan.steps), epochs, digits.format(plan.steps * epochs))}</span>
              </>
            ) : <span>{t('更新步数以开训后的实际计划为准。')}</span>}
          </>
        )}
      </div>
      <span className="field-help">{t('增大每机批量会增加显存占用。增加累积步数会延长每次更新的计算时间。保存与验证间隔按更新步数计算。')}</span>
    </div>
  )
}
