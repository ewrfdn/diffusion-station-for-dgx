import { t } from '../i18n'
import { formatSizes } from './generationSizes'
import { useState } from 'react'
import { Copy, CopyPlus } from 'lucide-react'
import { basename, Dialog, digits, formatDate, Notice } from '../components'
import { defaultMaskRatio, extractJobParams, formatLearningRate, isActive, jobObjective, objectiveLabels, reportedBatch, sanitizeSpecForDisplay, type JobDetail, type TrainJob } from './jobs'
import type { LoraAsset } from './types'

interface ParamsProps {
  job: TrainJob
  batchPlan?: JobDetail['batch_plan']
  loraAssets: LoraAsset[]
  canClone: boolean
  onClose: () => void
  onClone: () => void
}

export default function JobParamsDialog({ job: paramsJob, batchPlan, loraAssets, canClone, onClose, onClone }: ParamsProps) {
  const modalParams = extractJobParams(paramsJob)
  const { spec } = modalParams
  const plan = modalParams.isDpo ? null : reportedBatch(batchPlan)
  const modalLinkedLoras = loraAssets.filter((a) => a.source_job_id === paramsJob.id)
  const [copiedSpec, setCopiedSpec] = useState(false)
  const [error, setError] = useState('')

  async function copySpecJson(job: TrainJob) {
    const text = JSON.stringify(sanitizeSpecForDisplay(job?.spec), null, 2)
    setError('')
    try {
      await navigator.clipboard.writeText(text)
      setCopiedSpec(true)
      window.setTimeout(() => setCopiedSpec(false), 1800)
    } catch {
      setError(t('复制到剪贴板失败，请手动展开原始 JSON 选中复制'))
    }
  }

  return (
    <Dialog
      title={t('训练参数 · {0}', paramsJob.display_name)}
      className="training-wide-dialog"
      onClose={onClose}
    >
      <div className="dialog-body training-params-body">
        <div className="training-param-section">
          <h3>{t('基础信息与资产绑定')}</h3>
          <div className="training-kv-grid">
            <div><span>{t('任务 ID')}</span><code>{paramsJob.id}</code></div>
            <div><span>{t('训练目标')}</span><strong>{objectiveLabels[jobObjective(spec)]}</strong></div>
            {modalParams.isDpo && (
              <>
                <div><span>{t('配对版本')}</span><code>{modalParams.spec.preference?.version_id ?? '—'}</code></div>
                <div><span>{t('偏好对数')}</span><strong>{modalParams.spec.preference?.pair_count ?? '—'}</strong></div>
                {jobObjective(spec) === 'mask_dpo' && <>
                  <div><span>{t('有掩码的配对')}</span><strong>{spec.preference?.mask_count ?? '—'}</strong></div>
                  <div><span>{t('局部损失比例')}</span><strong>{modalParams.training.dpo_mask_ratio ?? defaultMaskRatio}</strong></div>
                </>}
                <div><span>{t('冻结参考权重')}</span><code>{modalParams.spec.preference?.reference_checkpoint_id ?? '—'}</code></div>
                <div><span>{t('DPO 模式')}</span><strong>{modalParams.training.dpo_mode === 'standard'
                  ? t('标准（双图反传）') : t('低显存（逐图重算）')}</strong></div>
                <div><span>{t('时间步采样')}</span><strong>{modalParams.training.dpo_timestep_sampling === 'stratified'
                  ? t('六档分层轮换') : t('均匀随机')}</strong></div>
                <div><span>{t('正例锚定比例')}</span><strong>{modalParams.training.dpo_anchor_ratio ?? 0}</strong></div>
                <div><span>DPO β</span><strong>{modalParams.training.dpo_beta ?? '—'}</strong></div>
              </>
            )}
            <div><span>{t('状态 / 阶段')}</span><strong>{paramsJob.status} · {paramsJob.current_stage}</strong></div>
            <div><span>{t('训练节点')}</span><strong>{modalParams.nodes.join(', ')}</strong></div>
            <div><span>{t('基座模型')}</span><code>{paramsJob.model_id}</code></div>
            <div><span>{t('模型档位 / 后端')}</span><strong>{paramsJob.model_profile_id} · {paramsJob.backend_id}</strong></div>
            <div>
              <span>{t('权重 / 编码器精度')}</span>
              <strong>{modalParams.modelWeights.precision || '—'} / {modalParams.modelWeights.text_encoder_precision || '—'}</strong>
            </div>
            <div>
              <span>Training Adapter</span>
              <code>
                {modalParams.modelWeights.training_adapter
                  ? `${basename(modalParams.modelWeights.training_adapter)} (×${modalParams.training.training_adapter_strength ?? 1.0})`
                  : t('未启用')}
              </code>
            </div>
            <div><span>{t('训练特征缓存')}</span><code>{paramsJob.train_cache_id}</code></div>
            <div><span>{t('验证词缓存')}</span><code>{paramsJob.val_cache_id || t('未启用')}</code></div>
            <div><span>{t('导出数据集')}</span><code>{paramsJob.dataset_id}</code></div>
            <div><span>{t('训练镜像')}</span><code>{modalParams.trainerImage.image_ref || paramsJob.trainer_image_id}</code></div>
            <div><span>{t('镜像 Digest')}</span><code>{paramsJob.image_digest || '—'}</code></div>
            {spec.upstream_commit && <div><span>{t('上游提交')}</span><code>{spec.upstream_commit}</code></div>}
            {spec.model_revision_sha256 && <div><span>{t('基座版本')}</span><code>{spec.model_revision_sha256}</code></div>}
            {spec.dataset_manifest_sha256 && <div><span>{t('数据集清单摘要')}</span><code>{spec.dataset_manifest_sha256}</code></div>}
            {spec.train_cache_key && <div><span>{t('训练缓存键')}</span><code>{spec.train_cache_key}</code></div>}
            {spec.cache_schema_version && <div><span>{t('缓存格式版本')}</span><code>{spec.cache_schema_version}</code></div>}
            {spec.feature_version && <div><span>{t('特征版本')}</span><code>{spec.feature_version}</code></div>}
            {spec.resolution_profile && <div><span>{t('分辨率')}</span><code>{typeof spec.resolution_profile === 'string'
              ? spec.resolution_profile : JSON.stringify(spec.resolution_profile)}</code></div>}
            {spec.checkpoint_format && <div><span>{t('权重格式')}</span><code>{spec.checkpoint_format}</code></div>}
            <div><span>{t('重试次数')}</span><strong>{paramsJob.retry_count ?? 0}</strong></div>
            <div><span>{t('父任务 / 起步权重')}</span><code>{paramsJob.parent_job_id || paramsJob.init_checkpoint_id ? `${paramsJob.parent_job_id || '—'} / ${paramsJob.init_checkpoint_id || '—'}` : t('从零开训')}</code></div>
            <div><span>{t('创建时间')}</span><strong>{formatDate(paramsJob.created_at)}</strong></div>
            <div><span>{t('起止时间')}</span><strong>{formatDate(paramsJob.started_at)} → {isActive(paramsJob) ? '—' : formatDate(paramsJob.finished_at)}</strong></div>
          </div>
        </div>

        <div className="training-param-section">
          <h3>{t('LoRA 结构参数')}</h3>
          <div className="training-kv-grid">
            <div><span>LoRA Rank</span><strong>{modalParams.rank ?? '—'}</strong></div>
            <div><span>LoRA Alpha</span><strong>{modalParams.alpha ?? '—'}</strong></div>
            <div><span>{t('缩放系数 (α / r)')}</span><strong>{modalParams.scale != null ? modalParams.scale.toFixed(3) : '—'}</strong></div>
            <div style={{ gridColumn: '1 / -1' }}>
              <span>{t('目标模块 (target_modules)')}</span>
              <code>{(modalParams.lora.target_modules || []).join(', ') || '—'}</code>
            </div>
            <div style={{ gridColumn: '1 / -1' }}>
              <span>{t('排除模块 (extra_exclude)')}</span>
              <code>{(modalParams.lora.extra_exclude || []).join(', ') || t('无')}</code>
            </div>
          </div>
        </div>

        <div className="training-param-section">
          <h3>{t('优化器与训练超参')}</h3>
          <div className="training-kv-grid">
            <div><span>Epochs</span><strong>{modalParams.training.epochs ?? '—'}</strong></div>
            <div><span>{t('Micro BS × 梯度累积')}</span><strong>{modalParams.microBatch} × {modalParams.gradAccum}</strong></div>
            <div><span>{modalParams.isDpo ? t('每步偏好对数') : t('设定批量')}</span><strong>{modalParams.globalBatch}</strong></div>
            {plan && (
              <>
                <div><span>{t('有效批量')}</span><strong>
                  {modalParams.microBatch} × {modalParams.nodes.length} × {plan.accumulation} = {plan.effective}
                </strong></div>
                <div><span>{t('每轮使用 / 舍弃')}</span><strong>{digits.format(plan.used)} / {digits.format(plan.dropped)}</strong></div>
                <div><span>{t('每轮更新步数')}</span><strong>{digits.format(plan.steps)}</strong></div>
                {plan.repeated > 0 && <div><span>{t('每轮重复样本数')}</span><strong>{plan.repeated}</strong></div>}
              </>
            )}
            <div><span>{t('学习率 (LR)')}</span><strong>{formatLearningRate(modalParams.training.learning_rate)}</strong></div>
            <div><span>{t('LR 调度器')}</span><strong>{modalParams.training.lr_scheduler || '—'}</strong></div>
            <div>
              <span>{t('时间步权重曲线')}</span>
              <strong>{modalParams.training.timestep_weighting || t('uniform (旧默认)')}</strong>
            </div>
            <div><span>{t('Warmup 比例')}</span><strong>{modalParams.training.warmup_ratio ?? '—'}</strong></div>
            <div><span>{t('优化器')}</span><strong>{modalParams.training.optimizer || '—'}</strong></div>
            <div><span>Weight Decay</span><strong>{modalParams.training.weight_decay ?? '—'}</strong></div>
            <div><span>Caption Dropout</span><strong>{modalParams.training.caption_dropout ?? '—'}</strong></div>
            <div><span>{t('保存间隔 (save_every_steps)')}</span><strong>{modalParams.training.save_every_steps ?? '—'}</strong></div>
            <div><span>{t('验证间隔 (eval_every_steps)')}</span><strong>{modalParams.training.eval_every_steps ?? '—'}</strong></div>
            <div><span>{t('快照保留数')}</span><strong>{modalParams.training.keep_last_snapshots ?? '—'}</strong></div>
            <div><span>{t('梯度裁剪 (max_grad_norm)')}</span><strong>{modalParams.training.max_grad_norm ?? t('1.0 (默认)')}</strong></div>
            <div><span>{t('随机种子 (seed)')}</span><strong>{modalParams.training.seed ?? t('42 (默认)')}</strong></div>
            <div><span>{t('优化总步数')}</span><strong>{digits.format(paramsJob.current_step)} / {digits.format(paramsJob.total_steps || 0)}</strong></div>
          </div>
        </div>

        <div className="training-param-section">
          <h3>{t('中途验证出图与分布式容错')}</h3>
          <div className="training-kv-grid">
            <div><span>{t('中途验证出图')}</span><strong>{modalParams.validation.enabled
              ? modalParams.validation.image_conditioning ? t('图像验证') : 'T2I'
              : t('已关闭')}</strong></div>
            {modalParams.validation.enabled && (
              <div><span>{t('生成节点')}</span><strong>{modalParams.validation.parallel_generation
                ? modalParams.nodes.join(' + ') : t('单机（仅 Master）')}</strong></div>
            )}
            <div><span>{t('采样步数 / CFG')}</span><strong>{modalParams.validation.steps ?? '—'} steps / CFG {modalParams.validation.cfg_scale ?? '—'}</strong></div>
            {modalParams.validation.negative_prompt && <div style={{ gridColumn: '1 / -1' }}>
              <span>{t('负向提示词')}</span><code>{modalParams.validation.negative_prompt}</code>
            </div>}
            <div>
              <span>{t('出图分辨率')}</span>
              <strong>
                {modalParams.validation.width && modalParams.validation.height
                  ? formatSizes([[modalParams.validation.width, modalParams.validation.height],
                    ...Object.values(modalParams.validation.prompt_sizes ?? {})])
                  : '—'}
              </strong>
            </div>
            <div><span>{t('ProcessGroup 超时')}</span><strong>{modalParams.runtime.pg_timeout_seconds ? `${modalParams.runtime.pg_timeout_seconds} s` : '—'}</strong></div>
            <div><span>{t('停滞看门狗超时')}</span><strong>{modalParams.runtime.progress_stall_timeout_seconds ? `${modalParams.runtime.progress_stall_timeout_seconds} s` : '—'}</strong></div>
            <div><span>{t('续训模式')}</span><strong>{modalParams.spec.resume_mode || 'none'}</strong></div>
            {paramsJob.latest_resume_step != null && <div><span>{t('最新快照')}</span><strong>Step {paramsJob.latest_resume_step}</strong></div>}
            {spec.expected_resume_step != null && <div><span>{t('恢复来源')}</span><strong>Step {spec.expected_resume_step}</strong></div>}
            {spec.init_checkpoint_sha256 && <div><span>{t('起步权重摘要')}</span><code>{spec.init_checkpoint_sha256}</code></div>}
          </div>
          {spec.resume_mode === 'weights_only' && <p className="field-help">{t('仅权重热启动会从选中的 Checkpoint 重新训练，重置步数、优化器和学习率调度器。')}</p>}
          {spec.resume_mode === 'exact_state' && <p className="field-help">{t('精确续训从原快照恢复权重、优化器、调度器、步数和随机状态。')}</p>}
        </div>

        {modalLinkedLoras.length > 0 && (
          <div className="training-param-section">
            <h3>{t('已发布的关联正式 LoRA（{0}）', modalLinkedLoras.length)}</h3>
            <div className="field-help">
              {modalLinkedLoras.map((a) => `${a.name} (${a.version}) [${a.id}]`).join(' · ')}
            </div>
          </div>
        )}

        <details className="training-json-details">
          <summary>{t('完整配置 JSON')}</summary>
          <div style={{ marginTop: 8, display: 'flex', justifyContent: 'flex-end' }}>
            <button className="button secondary" type="button" onClick={() => copySpecJson(paramsJob)}>
              <Copy size={14} aria-hidden="true" />{copiedSpec ? t('已复制') : t('复制 JSON')}
            </button>
          </div>
          {error && <Notice>{error}</Notice>}
          <pre className="training-json-pre">{JSON.stringify(sanitizeSpecForDisplay(paramsJob.spec), null, 2)}</pre>
        </details>
      </div>
      <div className="dialog-actions">
        <button
          className="button secondary"
          type="button"
          disabled={!canClone}
          title={canClone ? t('用此参数新建训练') : t('当前无就绪训练缓存')}
          onClick={onClone}
        >
          <CopyPlus size={15} aria-hidden="true" />{t('复用参数')}
        </button>
        <button className="button primary" type="button" onClick={onClose}>{t('关闭')}</button>
      </div>
    </Dialog>
  )
}
