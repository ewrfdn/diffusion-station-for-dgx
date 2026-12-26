import { useEffect, useRef, useState, type SubmitEvent } from 'react'
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Copy, Images, ImagePlus, Plus, RefreshCw, Trash2, X } from 'lucide-react'
import { describeError, request } from '../api'
import { Dialog, Notice } from '../components'
import { t } from '../i18n'
import type { ImageMode, ValPromptSet } from './types'
import { maxValidationPrompts, PromptRowError } from './validationManifests'
import { useValidationPage } from './ValidationPager'
import {
  collectionPath, draftRows, imageForm, moved, newRow, type DraftImage, type ImageRow,
} from './validationImages'
import { InputThumbnail } from './ValidationInputs'
import { TriggerActions, TriggerCheckbox } from './ValidationTriggers'

type Props = { set?: ValPromptSet; onSaved: (group: ValPromptSet) => void; onClose: () => void }

function FilePicker({ multiple, onSelect, replace = false }: {
  multiple?: boolean; onSelect: (files: File[]) => void; replace?: boolean
}) {
  const label = replace ? t('替换图片') : t('添加图片')
  return <label className={replace ? 'validation-picker icon-button' : 'validation-picker button subtle'} title={label}>
    {replace ? <RefreshCw size={14} /> : <><ImagePlus size={16} />{label}</>}
    <input type="file" aria-label={label} accept="image/png,image/jpeg,image/webp" multiple={multiple}
      onChange={e => {
        const files = Array.from(e.target.files ?? [])
        e.target.value = ''
        if (files.length) onSelect(files)
      }} />
  </label>
}

export default function ImageValidationDialog({ set, onSaved, onClose }: Props) {
  const [name, setName] = useState(set?.name ?? '')
  const [description, setDescription] = useState(set?.description ?? '')
  const [rows, setRows] = useState(() => draftRows(set))
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const page = useValidationPage(rows, busy, 10)
  const [activeLibrary, setActiveLibrary] = useState<number>()
  const urls = useRef(new Set<string>())
  const library = [...new Map(rows.flatMap(row => row.inputs).map(ref => [ref.imageId ?? ref.src, ref])).values()]

  useEffect(() => {
    const existing = urls.current
    return () => existing.forEach(url => URL.revokeObjectURL(url))
  }, [])

  function update(i: number, change: Partial<ImageRow>) {
    setError('')
    setRows(current => current.map((row, idx) => i === idx ? { ...row, ...change } : row))
  }

  function addFiles(i: number, files: File[], replace?: number) {
    const inputs = [...rows[i].inputs]
    if (replace === undefined && inputs.length + files.length > 256) {
      setError(t('每条用例最多 256 张输入图。'))
      return
    }
    if (files.some(file => file.size > 64 * 1024 * 1024)) {
      setError(t('单张图片不能超过 64 MiB。'))
      return
    }
    const added = files.map(file => {
      const src = URL.createObjectURL(file)
      urls.current.add(src)
      return { file, src, thumbnail: src, name: file.name }
    })
    if (replace !== undefined) inputs.splice(replace, 1, ...added)
    else inputs.push(...added)
    update(i, { inputs })
  }

  function save(e: SubmitEvent<HTMLFormElement>) {
    e.preventDefault()
    let body: FormData
    try {
      body = imageForm(name.trim(), description, rows, set?.revision)
    } catch (failure) {
      if (failure instanceof PromptRowError) page.showRow(failure.index)
      setError((failure as Error).message)
      return
    }
    setBusy(true)
    setError('')
    const path = set ? `${collectionPath}/${encodeURIComponent(set.id)}/image` : `${collectionPath}/image`
    request<ValPromptSet>(path, { method: set ? 'PUT' : 'POST', body })
      .then(onSaved)
      .catch(failure => setError(describeError(failure, t('保存集合失败，请重试。'))))
      .finally(() => setBusy(false))
  }

  return <Dialog title={set ? t('编辑图像验证集合') : t('新建图像验证集合')} titleIcon={Images}
    className="training-wide-dialog validation-editor" onClose={onClose} busy={busy}>
    <form ref={page.form} onSubmit={save}>
      <fieldset className="dialog-body" disabled={busy}>
        <div className="training-two-col">
          <label className="field">{t('集合名称')}
            <input required maxLength={120} value={name} onChange={e => setName(e.target.value)} />
          </label>
          <label className="field">{t('说明')}
            <input maxLength={500} value={description} onChange={e => setDescription(e.target.value)} />
          </label>
        </div>
        <p className="field-help">{t('编辑使用一张源图，参考生成可使用一张或多张图。调序后请核对提示词里的图号。')}</p>
        <TriggerActions items={rows} onChange={use_trigger => setRows(rows.map(row => ({ ...row, use_trigger })))} />
        {page.mapRows((row, i) => {
          const refs = row.inputs
          const change = (inputs: DraftImage[]) => update(i, { inputs })
          const limit = row.mode === 'edit' ? 1 : 256
          return <section key={row.id ?? i} data-case={i} className="validation-case" aria-label={t('用例 {0}', i + 1)}>
            <div className="validation-case-heading">
              <strong>#{String(i + 1).padStart(2, '0')}</strong>
              <select aria-label={t('用例模式 {0}', i + 1)} value={row.mode}
                onChange={e => update(i, { mode: e.target.value as ImageMode })}>
                <option value="edit" disabled={refs.length > 1}>{t('图片编辑')}</option>
                <option value="reference">{t('参考生成')}</option>
              </select>
              <input aria-label={t('标签 {0}', i + 1)} maxLength={120} placeholder={t('标签（可选）')}
                value={row.label} onChange={e => update(i, { label: e.target.value })} />
              <label className="validation-seed">{t('种子')}
                <input inputMode="numeric" maxLength={19} pattern="[0-9]*" placeholder="42" value={row.seed}
                  aria-label={t('随机种子 {0}', i + 1)} onChange={e => update(i, { seed: e.target.value })} />
              </label>
              <TriggerCheckbox index={i} checked={row.use_trigger} onChange={use_trigger => update(i, { use_trigger })} />
              <div className="row-actions">
                <button type="button" className="icon-button" aria-label={t('上移验证词 {0}', i + 1)}
                  disabled={!i} onClick={() => {
                    page.showRow(i - 1)
                    setRows(moved(rows, i, i - 1))
                  }}><ArrowUp size={15} /></button>
                <button type="button" className="icon-button" aria-label={t('下移验证词 {0}', i + 1)}
                  disabled={i === rows.length - 1} onClick={() => {
                    page.showRow(i + 1)
                    setRows(moved(rows, i, i + 1))
                  }}><ArrowDown size={15} /></button>
                <button type="button" className="icon-button" title={t('复制用例')} disabled={rows.length >= maxValidationPrompts}
                  onClick={() => {
                    page.showRow(i + 1)
                    setRows([...rows.slice(0, i + 1), { ...row, id: undefined }, ...rows.slice(i + 1)])
                  }}>
                  <Copy size={15} />
                </button>
                <button type="button" className="icon-button" title={t('移除用例')} disabled={rows.length === 1}
                  onClick={() => setRows(rows.filter((_, j) => i !== j))}><Trash2 size={15} /></button>
              </div>
            </div>
            <textarea required rows={2} aria-label={t('验证词 {0}', i + 1)} value={row.prompt_text} maxLength={4000}
              placeholder={row.mode === 'edit' ? t('描述要修改和保留的内容') : t('按图号说明每张参考图的用途')}
              onChange={e => update(i, { prompt_text: e.target.value })} />
            <div className="validation-images">
              {refs.map((ref, pos) => <div className="validation-tile" key={`${ref.src}-${pos}`}>
                <InputThumbnail {...ref} label={t('图 {0} · {1}', pos + 1, ref.name)} number={pos + 1} />
                <span title={ref.name}>{ref.name}</span>
                <div className="row-actions">
                  {refs.length > 1 && <>
                    <button type="button" className="icon-button" title={t('向前移动图片')} disabled={!pos}
                      onClick={() => change(moved(refs, pos, pos - 1))}><ArrowLeft size={14} /></button>
                    <button type="button" className="icon-button" title={t('向后移动图片')} disabled={pos === refs.length - 1}
                      onClick={() => change(moved(refs, pos, pos + 1))}><ArrowRight size={14} /></button>
                  </>}
                  <FilePicker replace onSelect={files => addFiles(i, files, pos)} />
                  <button type="button" className="icon-button" title={t('移除图片')}
                    onClick={() => change(refs.filter((_, j) => j !== pos))}><X size={14} /></button>
                </div>
              </div>)}
              {refs.length < limit && <div className="validation-add">
                <FilePicker multiple={row.mode === 'reference'} onSelect={files => addFiles(i, files)} />
                {library.length > 0 && <select aria-label={t('复用集合图片')} value=""
                  onPointerDown={() => setActiveLibrary(i)} onFocus={() => setActiveLibrary(i)} onBlur={() => setActiveLibrary(undefined)}
                  onChange={e => { if (e.target.value) change([...refs, library[Number(e.target.value)]]) }}>
                  <option value="">{t('复用集合图片')}</option>
                  {(library.length <= 100 || activeLibrary === i) && library.map((image, k) =>
                    <option key={k} value={k}>{k + 1} · {image.name}</option>)}
                </select>}
                <span>PNG · JPEG · WebP</span>
              </div>}
            </div>
          </section>
        })}
        <button type="button" className="button subtle" disabled={rows.length >= maxValidationPrompts}
          onClick={() => {
            page.showRow(rows.length)
            setRows([...rows, newRow()])
          }}><Plus size={15} />{t('添加用例')}</button>
      </fieldset>
      <div className="dialog-actions">
        {error && <Notice>{error}</Notice>}
        {page.controls}
        <span className="field-help">{t('{0} 条用例', rows.length)}</span>
        <button className="button secondary" type="button" onClick={onClose} disabled={busy}>{t('取消')}</button>
        <button className="button primary" disabled={busy || !name.trim()}>{busy ? t('提交中…') : t('保存集合')}</button>
      </div>
    </form>
  </Dialog>
}
