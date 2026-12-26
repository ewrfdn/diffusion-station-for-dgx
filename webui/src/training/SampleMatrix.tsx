import { t } from '../i18n'
import { useMemo, useState } from 'react'
import { ChevronDown, ChevronLeft, ChevronRight } from 'lucide-react'
import { imageUrl } from '../api'
import { Dialog } from '../components'
import Thumbnail from '../Thumbnail'
import type { JobDetail } from './jobs'
import { ValidationInputs } from './ValidationInputs'
import './sample-matrix.css'

type Sample = JobDetail['samples'][number]
const PAGE_SIZE = 5

function promptNumber(sample: Sample) {
  // The image editor and input preview number cases from one. Keep legacy T2I labels.
  return sample.prompt_index + (sample.mode ? 1 : 0)
}

function SampleInputs({ sample }: { sample: Sample }) {
  if (!sample.generated_image_id || !sample.mode) return null
  return <>
    <ValidationInputs id={sample.generated_image_id} mode={sample.mode} digests={sample.image_sha256s} />
    {sample.seed_text && <small className="sample-seed">Seed {sample.seed_text}</small>}
  </>
}

function Prompt({ index, text }: { index: number; text: string }) {
  if (text.length <= 30 && !text.includes('\n')) {
    return <div className="sample-summary"><strong>#{index}</strong><span>{text}</span></div>
  }
  return (
    <details>
      <summary className="sample-summary">
        <strong>#{index}<ChevronDown size={14} aria-hidden="true" /></strong>
        <span>{text}</span>
      </summary>
    </details>
  )
}

function groupSamples(samples: Sample[], through?: Map<number, number>) {
  const groups = new Map<number, Map<number, Sample>>()
  for (const sample of samples) {
    if (through && sample.step > (through.get(sample.prompt_index) ?? -1)) continue
    let steps = groups.get(sample.prompt_index)
    if (!steps) {
      steps = new Map()
      groups.set(sample.prompt_index, steps)
    }
    steps.set(sample.step, sample)
  }
  return Array.from(groups, ([index, steps]) => ({
    index,
    images: [...steps.values()].sort((a, b) => b.step - a.step),
  })).sort((a, b) => a.index - b.index)
}

export default function SampleMatrix({ samples, fromCheckpoint, rgba = false }: {
  rgba?: boolean
  samples: Sample[]
  fromCheckpoint: boolean
}) {
  const [preview, setPreview] = useState<Sample | null>(null)
  // Prompts may finish the same step at different times. Anchor each row while browsing history.
  const [history, setHistory] = useState<{ page: number; through: Map<number, number> } | null>(null)
  const through = history?.through
  const groups = useMemo(() => groupSamples(samples, through), [samples, through])
  const pageCount = Math.ceil(Math.max(1, ...groups.map(group => group.images.length)) / PAGE_SIZE)
  const page = Math.min(history?.page ?? 1, pageCount)
  const rows = groups.map(({ index, images }) => ({
    index,
    sample: images[0],
    images: images.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE).reverse(),
  }))
  const columns = Math.max(0, ...rows.map(row => row.images.length))
  const first = rows[0]?.images ?? []
  const sharedSteps = rows.every(row => row.images.length === first.length &&
    row.images.every((image, i) => image.step === first[i].step))

  function goTo(next: number) {
    setHistory(next === 1 ? null : {
      page: next,
      through: through ?? new Map(groups.map(group => [group.index, group.images[0].step])),
    })
  }

  function stepLabel(step: number) {
    if (step !== 0) return `Step ${step}`
    return fromCheckpoint ? t('Step 0 (起步对照)') : t('Step 0 (基座对照)')
  }

  return (
    <section className="panel job-output sample-panel">
      <header className="panel-heading">
        <h3>{t('验证采样')}</h3>
        {pageCount > 1 && (
          <nav className="sample-pager" aria-label={t('验证采样分页')}>
            <button type="button" className="sample-latest" disabled={page === 1} onClick={() => goTo(1)}>{t('最新')}</button>
            <button type="button" className="icon-button" aria-label={t('上一页')} disabled={page === 1} onClick={() => goTo(page - 1)}>
              <ChevronLeft size={18} />
            </button>
            <span aria-live="polite">{page} / {pageCount}</span>
            <button type="button" className="icon-button" aria-label={t('下一页')} disabled={page === pageCount} onClick={() => goTo(page + 1)}>
              <ChevronRight size={18} />
            </button>
          </nav>
        )}
      </header>
      {rows.length ? (
        <table aria-label={t('验证采样对比')} className={sharedSteps ? 'training-matrix shared-steps' : 'training-matrix'}>
          {sharedSteps && (
            <thead>
              <tr>
                <th scope="col">{t('验证提示词')}</th>
                {first.map(image => <th key={image.step} scope="col">{stepLabel(image.step)}</th>)}
              </tr>
            </thead>
          )}
          <tbody>
            {rows.map(({ index, sample, images }) => (
              <tr key={index}>
                <th className="sample-prompt" scope="row">
                  <Prompt index={promptNumber(sample)} text={sample.prompt_text} />
                  <SampleInputs sample={sample} />
                </th>
                {images.map(image => (
                  <td key={image.id}>
                    <span className="sample-step">{stepLabel(image.step)}</span>
                    <button type="button" className="training-sample-thumb" onClick={() => setPreview(image)}>
                      <Thumbnail id={image.id} type="train_sample" alt={t('提示词 #{0} · {1}', promptNumber(image), stepLabel(image.step))} />
                    </button>
                  </td>
                ))}
                {images.length < columns && (
                  <td className="sample-gap" colSpan={columns - images.length} aria-label={t('暂无验证图')}>—</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="field-help">{t('暂无验证图')}</p>
      )}
      {preview && (
        <Dialog
          title={t('验证采样 #{0} · {1}', promptNumber(preview), stepLabel(preview.step))}
          className="sample-dialog"
          onClose={() => setPreview(null)}
        >
          <img src={imageUrl(preview.id, 'train_sample', 'original')} className={rgba ? 'rgba-preview' : undefined} alt={t('验证图预览')} />
          {preview.mode && <div className="sample-input-preview">
            <SampleInputs sample={preview} />
            <p>{preview.prompt_text}</p>
          </div>}
          {rgba && <a className="text-link" href={imageUrl(preview.id, 'train_sample', 'original')} download>{t('下载 PNG 原图')}</a>}
        </Dialog>
      )}
    </section>
  )
}
