import { serviceError, t } from '../i18n'
import { triggerLabel } from './CacheTrigger'
import { useId, useState, type ReactNode, type SubmitEvent } from 'react'
import { ChevronDown, ExternalLink, GalleryHorizontalEnd, X } from 'lucide-react'
import { ApiError, describeError, imageUrl, request } from '../api'
import { Dialog, Notice, Status, formatDate } from '../components'
import Thumbnail from '../Thumbnail'
import { GenerationHistory } from './GenerationFields'
import { ValidationInputs } from './ValidationInputs'
import {
  alignSamples, evaluationPath, evaluationSizes, isDeletedAsset, reviewPatch, runTitle, scoreSelection, validScoreInput, verdictNames,
  type EvaluationDetail, type EvaluationRun, type EvaluationSample, type ScoreRange, type Verdict,
} from './evaluations'
import './sample-matrix.css'

interface Review {
  run: EvaluationRun
  sample: EvaluationSample
}

function SampleInputs({ sample }: { sample: EvaluationSample }) {
  if (!sample.generated_image_id) return null
  return <ValidationInputs id={sample.generated_image_id} mode={sample.mode} digests={sample.image_sha256s} />
}

function ReviewDialog({ run, sample, onClose, onSaved }: Review & { onClose: () => void; onSaved: () => void }) {
  const [verdict, setVerdict] = useState<Verdict | null>(sample.verdict)
  const [score, setScore] = useState(String(sample.quality_score ?? ''))
  const [note, setNote] = useState(sample.review_note)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const src = imageUrl(sample.id, 'eval_sample', 'original')
  const patch = reviewPatch(sample, verdict, note, score)

  async function save(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!patch || busy) return
    setBusy(true)
    setError('')
    try {
      await request(`${evaluationPath}/samples/${encodeURIComponent(sample.id)}`, {
        method: 'PATCH', body: patch,
      })
      onSaved()
      onClose()
    } catch (failure) {
      if (failure instanceof ApiError && failure.status === 409) onSaved()
      setError(describeError(failure, t('保存评价失败')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog title={runTitle(run)} className="eval-review" busy={busy} onClose={onClose}>
      <form onSubmit={save}>
        <a href={src} target="_blank" rel="noreferrer" className="eval-original">
          <img src={src} className={run.runtime.model_profile_id === 'qwen_image_21' ? 'rgba-preview' : undefined}
            alt={t('评测图 #{0}', sample.prompt_index)} />
          <span><ExternalLink size={14} />{t('查看原图')}</span>
        </a>
        <fieldset className="dialog-body" disabled={busy}>
          <div>
            <strong>#{sample.prompt_index} {sample.label}</strong>
            <p className="field-help">{run.set_name} · Seed {sample.seed_text}</p>
          </div>
          <p className="eval-text">{sample.prompt_text}</p>
          <SampleInputs sample={sample} />
          {run.runtime.model_profile_id === 'qwen_image_21' && <a className="text-link" href={src} download>{t('下载 PNG 原图')}</a>}
          <details className="field-help">
            <summary>{t('生成参数 · {0} × {1} · {2} 步 · CFG {3}', sample.width ?? run.width, sample.height ?? run.height, run.inference_steps, run.cfg_scale)}</summary>
            <p>{t('基模 {0}', run.asset_snapshot.base_model_id)}</p>
            {run.runtime.negative_prompt && <p className="eval-text">{t('负向提示词')} · {run.runtime.negative_prompt}</p>}
            <p>{t('镜像 {0}', run.runtime.trainer_image.image_ref)}</p>
            <p>{t('验证词缓存 {0}', run.runtime.val_cache_id)}</p>
            <p>{triggerLabel(run.runtime.trigger_word)}</p>
            {run.asset_snapshot.source_type === 'base' ? <p>{t('仅基模')}</p> : (
              <>
                {run.asset_snapshot.source_type === 'checkpoint'
                  ? <p>Checkpoint {run.asset_snapshot.source_checkpoint_id ?? run.asset_snapshot.id}</p>
                  : <p>LoRA {run.asset_snapshot.id} {isDeletedAsset(run) && t('（已删除）')}</p>}
                <p>SHA-256 <code>{run.lora_sha256}</code></p>
              </>
            )}
            <p>{t('编码 ')}<code>{sample.encoding_key}</code></p>
            <p>{t('批次 {0} · {1}', run.id, formatDate(run.created_at))}</p>
          </details>
          <div className="eval-ratings">
            <label className="field">
              {t('评价')}
              <select value={verdict ?? ''} onChange={(e) => setVerdict((e.target.value || null) as Verdict | null)}>
                <option value="">{t('未评价')}</option>
                {Object.entries(verdictNames).map(([key, text]) => <option value={key} key={key}>{text}</option>)}
              </select>
            </label>
            <label className="field">
              {t('质量评分（0–100）')}
              <input type="text" name="quality_score" inputMode="numeric" autoComplete="off" value={score}
                placeholder={t('未评分')} aria-invalid={!validScoreInput(score)}
                onChange={(e) => setScore(e.target.value.trim())} />
            </label>
          </div>
          {validScoreInput(score)
            ? <p className="field-help">{t('评分和评价可分别保存，清空分数即可撤销评分。')}</p>
            : <Notice>{t('评分须为 0 到 100 的整数')}</Notice>}
          <label className="field">
            {t('备注')}
            <textarea value={note} rows={3} maxLength={2000} onChange={(e) => setNote(e.target.value)} />
          </label>
          {error && <Notice>{error}</Notice>}
        </fieldset>
        <footer className="dialog-actions">
          <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
          <button className="button primary" type="submit" disabled={busy || !patch}>{busy ? t('保存中…') : t('保存评价')}</button>
        </footer>
      </form>
    </Dialog>
  )
}

interface Props {
  details: EvaluationDetail[]
  onRemove: (id: string) => void
  onSaved: () => void
}

const emptyRange = { min: '', max: '' }

interface FilterProps {
  range: ScoreRange
  onChange: (next: ScoreRange) => void
  error: string
  count: number
  total: number
}

function ScoreFilter({ range, onChange, error, count, total }: FilterProps) {
  const errorId = useId()
  const inputProps = {
    type: 'text', inputMode: 'numeric', autoComplete: 'off',
    'aria-invalid': !!error, 'aria-describedby': error ? errorId : undefined,
  } as const
  const active = !!(range.min || range.max)
  return (
    <div className="eval-score-filter" role="group" aria-label={t('按质量评分筛选')}>
      <span>{t('质量评分（0–100）')}</span>
      <div className="eval-range">
        <input {...inputProps} aria-label={t('最低分')} placeholder={t('最低分')} value={range.min}
          onChange={e => onChange({ ...range, min: e.target.value.trim() })} />
        <span aria-hidden="true">–</span>
        <input {...inputProps} aria-label={t('最高分')} placeholder={t('最高分')} value={range.max}
          onChange={e => onChange({ ...range, max: e.target.value.trim() })} />
        <button className="icon-button" type="button" aria-label={t('清空评分筛选')} title={t('清空评分筛选')}
          disabled={!active} onClick={() => onChange(emptyRange)}><X size={15} aria-hidden="true" /></button>
      </div>
      {error ? <span className="eval-fail" role="alert" id={errorId}>{error}</span> : (
        <span className="field-help" role="status">
          {!active ? t('最低分和最高分均包含在内，可只填一项。')
            : count ? t('显示 {0} / {1} 张，已排除未评分图片。', count, total) : t('没有符合评分范围的图片')}
        </span>
      )}
    </div>
  )
}

function SampleLabel({ sample }: { sample: EvaluationSample }) {
  return (
    <div className="eval-image-label">
      <span>#{sample.prompt_index} {sample.label}</span>
      {sample.status === 'succeeded' && (
        <span className="eval-marks">
          {sample.verdict && <b className={'eval-' + sample.verdict}>{verdictNames[sample.verdict]}</b>}
          {sample.quality_score == null ? <span className="field-help">{t('未评分')}</span>
            : <b className="eval-score">{t('{0} 分', sample.quality_score)}</b>}
        </span>
      )}
    </div>
  )
}

function ResultGallery({ run, samples, filter, onReview }: EvaluationDetail & {
  filter: ReactNode
  onReview: (review: Review) => void
}) {
  const mode = run.runtime.seed_mode
  const seeds = mode === 'fixed' ? t('固定种子') : mode === 'random' ? t('随机种子') : t('沿用缓存种子')
  return (
    <section className="panel eval-results" aria-label={t('验证结果')}>
      <header className="panel-heading">
        <div>
          <h2><GalleryHorizontalEnd size={17} aria-hidden="true" />{runTitle(run)}</h2>
          <p>{run.set_name} · {triggerLabel(run.runtime.trigger_word)} · {evaluationSizes(run)} · {t('{0} 步', run.inference_steps)} · CFG {run.cfg_scale} · {seeds}</p>
          <GenerationHistory run={run} />
        </div>
        <div className="eval-verdict-summary" title={t('只统计已判定通过或不通过的图片')}>
          <span>{t('已判定 {0} / {1}', run.decided, run.total)}</span>
          <strong>{t('通过')} {run.passed}</strong>
        </div>
      </header>
      {filter}
      <div className="eval-grid">
        {samples.map((sample) => (
          <article className="eval-tile" key={sample.id}>
            {sample.status === 'succeeded' ? (
              <button type="button" className="eval-preview" onClick={() => onReview({ run, sample })} title={t('点击图片可查看原图和评价')}>
                <Thumbnail id={sample.id} type="eval_sample" alt={t('提示词 #{0} · {1}', sample.prompt_index, runTitle(run))} />
              </button>
            ) : (
              <div className="eval-placeholder">
                <Status status={sample.status} />
                {sample.error_detail && <p className="precache-error">{serviceError(sample.error_detail)}</p>}
              </div>
            )}
            <div className="eval-caption">
              <SampleLabel sample={sample} />
              <SampleInputs sample={sample} />
              <p title={sample.prompt_text}>{sample.prompt_text}</p>
              <code>Seed {sample.seed_text}</code>
            </div>
          </article>
        ))}
      </div>
    </section>
  )
}

export default function EvaluationMatrix({ details, onRemove, onSaved }: Props) {
  const [review, setReview] = useState<Review | null>(null)
  const [range, setRange] = useState<ScoreRange>(emptyRange)
  const { error, visible, total } = scoreSelection(details, range)
  const filter = <ScoreFilter range={range} onChange={setRange} error={error} count={visible.size} total={total} />
  const dialog = review && <ReviewDialog {...review} onClose={() => setReview(null)} onSaved={onSaved} />
  if (details.length === 1) return (
    <>
      <ResultGallery run={details[0].run} samples={details[0].samples.filter(sample => visible.has(sample.id))}
        filter={filter} onReview={setReview} />
      {dialog}
    </>
  )
  const rows = alignSamples(details, visible)
  const configs = new Set(details.map(({ run }) => [
    run.asset_snapshot.base_model_id, evaluationSizes(run), run.inference_steps, run.cfg_scale, run.runtime?.negative_prompt,
  ].join('/')))
  const unmatched = Array.from(rows.values()).some((row) => row.cells.size < details.length)

  return (
    <section className="panel sample-panel eval-comparison">
      <header className="panel-heading">
        <h2>{t('批次对比')}</h2>
        <span className="field-help">{t('点击图片可查看原图和评价')}</span>
      </header>
      {filter}
      {configs.size > 1 && <p className="eval-warning">{t('部分批次的基模或推理参数不同，请结合生成参数判断结果。')}</p>}
      {unmatched && <p className="eval-warning">{t('按原始样本和 Seed 对齐，旧缓存按编码和 Seed 对齐。未匹配的输入单独列出。')}</p>}
      <div className="table-scroll">
        <table className="training-matrix shared-steps" style={{ minWidth: 240 + 240 * details.length }} aria-label={t('独立评测对比')}>
          <thead>
            <tr>
              <th scope="col">{t('验证提示词')}</th>
              {details.map(({ run }) => (
                <th key={run.id} scope="col">
                  <div className="eval-col-title">
                    <strong>{runTitle(run)}</strong>
                    <button type="button" className="icon-button" onClick={() => onRemove(run.id)} aria-label={t('从对比中移除 {0}', run.id)}><X size={15} /></button>
                  </div>
                  <span className="field-help">{run.set_name} · {evaluationSizes(run)} · {formatDate(run.created_at)}</span>
                  <span className="field-help">{triggerLabel(run.runtime?.trigger_word)}</span>
                  <GenerationHistory run={run} />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Array.from(rows, ([key, { prompt, cells }]) => (
              <tr key={key}>
                <th className="sample-prompt" scope="row">
                  <SampleInputs sample={prompt} />
                  <details>
                    <summary>
                      <strong>Seed {prompt.seed_text}<ChevronDown size={14} /></strong>
                      <span>{prompt.source_text ?? prompt.prompt_text}</span>
                      {prompt.use_trigger === false && <span className="field-help">{t('仅用原文')}</span>}
                    </summary>
                  </details>
                </th>
                {details.map(({ run }) => {
                  const sample = cells.get(run.id)
                  return (
                    <td key={run.id}>
                      <span className="sample-step">{runTitle(run)}</span>
                      {!sample || !visible.has(sample.id) ? <span className="muted">{sample ? t('已筛除') : t('无此输入')}</span> : (
                        <>
                          <SampleLabel sample={sample} />
                          {sample.status === 'succeeded' ? (
                            <button type="button" className="training-sample-thumb" onClick={() => setReview({ run, sample })}>
                              <Thumbnail id={sample.id} type="eval_sample" alt={t('提示词 #{0} · {1}', sample.prompt_index, runTitle(run))} />
                            </button>
                          ) : (
                            <div className="eval-placeholder">
                              <Status status={sample.status} />
                              {sample.error_detail && <p className="precache-error">{serviceError(sample.error_detail)}</p>}
                            </div>
                          )}
                        </>
                      )}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {dialog}
    </section>
  )
}
