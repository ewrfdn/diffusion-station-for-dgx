import { t } from './i18n'
import { useCallback, useEffect, useRef, useState } from 'react'
import { LoaderCircle, Plus, RefreshCw } from 'lucide-react'
import PageHeading from './PageHeading'
import { describeError, request } from './api'
import { Notice } from './components'
import { listCollections } from './datasetSources'
import ClusterImagesTab from './training/ClusterImagesTab'
import LocalModelsTab from './training/ModelsDatasetsTab'
import { activeTrainingTab, type TrainingPage } from './training/navigation'
import { activeGenerationRefreshMs, trainingRefreshMs } from './training/polling'
import CachesPromptsTab from './training/CachesPromptsTab'
import { isActivePrecache } from './training/PrecacheJobs'
import { datasetsForTab } from './training/preferenceDatasets'
import TrainJobsTab from './training/TrainJobsTab'
import LoraAssetsTab from './training/LoraAssetsTab'
import EvaluationsTab from './training/EvaluationsTab'
import RlCollectionsTab from './training/RlCollectionsTab'
import GeneratedImagesTab from './training/GeneratedImagesTab'
import TrainingOverview from './training/TrainingOverview'
import type { PrecacheJob, TrainingData } from './training/types'
import { availableTrainCaches, type JobForm } from './training/jobs'
import { appendJobs, emptyJobs, refreshJobs, type JobPage } from './training/jobPages'
import './training/training.css'

type Overview = TrainingData & { trainJobs: JobPage }

async function loadPrecacheJobs(signal: AbortSignal) {
  return (await request<{ items: PrecacheJob[] }>('/training/precache-jobs', { signal })).items
}

async function loadTraining(page: TrainingPage['id'], signal: AbortSignal, previous: JobPage, polling: boolean): Promise<Overview> {
  const needsData = page === 'training-data'
  const needsJobs = page === 'training'
  const needsCluster = page === 'training-cluster'
  const list = async <T,>(path: string) => (await request<{ items: T }>(path, { signal })).items
  const [cluster, plugins, localModels, images, datasets, collections, valPromptSets, caches, precacheJobs, trainJobs, loraAssets] =
    await Promise.all([
      needsCluster || needsJobs ? request<Overview['cluster']>('/training/cluster/status', { signal }) : null,
      request<Overview['plugins']>('/training/plugins', { signal }),
      needsData || page === 'training-models' ? list<Overview['localModels']>('/training/models') : [],
      needsCluster || needsData || needsJobs ? list<Overview['images']>('/training/images') : [],
      needsData || needsJobs ? list<Overview['datasets']>('/training/datasets') : [],
      needsData ? listCollections(signal) : [],
      needsData ? list<Overview['valPromptSets']>('/training/val-prompt-sets')
        : needsJobs ? list<Overview['valPromptSets']>('/training/val-prompt-sets').catch(() => []) : [],
      needsData || needsJobs ? list<Overview['caches']>('/training/caches') : [],
      needsData ? loadPrecacheJobs(signal) : [],
      needsJobs ? refreshJobs(previous, signal, polling) : emptyJobs,
      needsJobs ? list<Overview['loraAssets']>('/loras/assets') : [],
    ])
  return { cluster, plugins, localModels, images, datasets, collections, valPromptSets, caches, precacheJobs, trainJobs, loraAssets }
}

interface TrainingProps {
  page: TrainingPage
  routeId: string | null
}

export default function Training({ page, routeId }: TrainingProps) {
  const tab = activeTrainingTab(page, routeId)
  const evaluating = tab === 'evaluations'
  const historyTab = evaluating || tab === 'generated-images' || tab === 'rl-collections'
  const [creating, setCreating] = useState(false)
  const [historyRefresh, setHistoryRefresh] = useState(0)
  const preference = tab === 'mask-dpo' ? 'mask' : tab === 'rl'
  const cacheType = tab === 'datasets' || preference ? 'train_feature' : tab === 'validation' ? 'val_prompt' : null
  const [data, setData] = useState<Overview | null>(null)
  const [error, setError] = useState('')
  const [refreshing, setRefreshing] = useState(false)
  const [moreError, setMoreError] = useState(false)
  const loadedJobs = useRef(emptyJobs)
  const [draft, setDraft] = useState<Partial<JobForm> | null>(null)
  const inFlight = useRef<AbortController | null>(null)

  const load = useCallback(async (mode: 'refresh' | 'poll' | 'append') => {
    if (mode !== 'refresh' && inFlight.current) return
    inFlight.current?.abort()
    const controller = new AbortController()
    inFlight.current = controller
    setRefreshing(true)
    try {
      if (mode === 'append') {
        const trainJobs = await appendJobs(loadedJobs.current, controller.signal)
        if (!controller.signal.aborted) {
          loadedJobs.current = trainJobs
          setData(prev => prev && { ...prev, trainJobs })
          setMoreError(false)
        }
        return
      }
      const next = await loadTraining(page.id, controller.signal, loadedJobs.current, mode === 'poll')
      if (!controller.signal.aborted) {
        loadedJobs.current = next.trainJobs
        if (mode === 'refresh') setMoreError(false)
        setData(next)
        setError('')
      }
    } catch (failure) {
      if (controller.signal.aborted) return
      if (mode === 'append') setMoreError(true)
      else setError(describeError(failure, t('加载{0}失败', page.label)))
    } finally {
      if (!controller.signal.aborted) {
        inFlight.current = null
        setRefreshing(false)
      }
    }
  }, [page])
  const refresh = useCallback(() => load('refresh'), [load])
  const loadMore = useCallback(() => load('append'), [load])

  useEffect(() => {
    // History must remain available without a live cluster or a published LoRA.
    if (historyTab) return
    refresh()
    const timer = window.setInterval(() => load('poll'), trainingRefreshMs)
    return () => {
      window.clearInterval(timer)
      inFlight.current?.abort()
    }
  }, [refresh, load, historyTab])

  // Poll only the active queue between full refreshes. A tab change or a manual
  // action must invalidate any slower response with the old progress.
  const precacheJobs = data?.precacheJobs
  const datasets = data?.datasets
  useEffect(() => {
    const datasetIds = new Set(datasetsForTab(datasets ?? [], preference).map((ds) => ds.id))
    const active = (job: PrecacheJob) => job.cache_type === cacheType && isActivePrecache(job) &&
      (job.cache_type === 'val_prompt' || datasetIds.has(job.dataset_id ?? ''))
    if (!cacheType || refreshing || !precacheJobs?.some(active)) return
    const controller = new AbortController()
    const timer = window.setTimeout(async () => {
      try {
        const jobs = await loadPrecacheJobs(controller.signal)
        if (controller.signal.aborted || inFlight.current) return
        setData((prev) => prev && { ...prev, precacheJobs: jobs })
        if (!jobs.some(active)) refresh()
      } catch {
        if (!controller.signal.aborted && !inFlight.current) refresh()
      }
    }, activeGenerationRefreshMs)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [cacheType, preference, datasets, refreshing, precacheJobs, refresh])

  const canCreate = data && availableTrainCaches(data.caches, data.plugins.models).length > 0
  const overview = data && page.id === 'training' && !historyTab

  const actions = (
    <div className="training-inline-actions">
      <button className="button secondary refresh-training" type="button" disabled={!historyTab && refreshing}
        onClick={historyTab ? () => setHistoryRefresh((n) => n + 1) : refresh} aria-label={t('刷新')} title={t('刷新')}>
        <RefreshCw size={16} className={!historyTab && refreshing ? 'spin' : ''} aria-hidden="true" /><span>{t('刷新')}</span>
      </button>
      {evaluating && (
        <button className="button primary" type="button" onClick={() => setCreating(true)}>
          <Plus size={17} aria-hidden="true" />{t('新建验证任务')}
        </button>
      )}
      {tab === 'jobs' && (
        <button className="button primary" type="button" disabled={!canCreate} onClick={() => setDraft({})}
          title={canCreate ? t('新建 DiT 训练') : t('请先准备训练缓存')}>
          <Plus size={17} aria-hidden="true" />{t('新建训练')}
        </button>
      )}
    </div>
  )
  return (
    <div className={overview ? 'training-page training-dashboard' : 'training-page'}>
      <PageHeading><h1>{page.label}</h1>{!overview && actions}</PageHeading>
      {overview && <header className="training-toolbar"><TrainingOverview data={data} />{actions}</header>}

      {page.tabs.length > 1 && (
        <nav className="training-tab-bar" aria-label={page.label}>
          {page.tabs.map(({ id, label, icon: Icon }, index) => (
            <a key={id} href={index === 0 ? `#/${page.id}` : `#/${page.id}/${id}`}
              aria-current={tab === id ? 'page' : undefined}>
              <Icon size={17} aria-hidden="true" />{label}
            </a>
          ))}
        </nav>
      )}
      {evaluating && (
        <EvaluationsTab
          draft={routeId ?? (creating ? '' : null)}
          onCloseDraft={() => {
            setCreating(false)
            if (routeId) window.location.replace('#/training-validation')
          }}
          onCreate={() => setCreating(true)}
          refreshKey={historyRefresh}
        />
      )}
      {tab === 'rl-collections' && <RlCollectionsTab refreshKey={historyRefresh} />}
      {tab === 'generated-images' && <GeneratedImagesTab refreshKey={historyRefresh} />}
      {!historyTab && error && <Notice>{error}</Notice>}
      {!historyTab && !data && !error && <div className="inline-loading"><LoaderCircle size={18} className="spin" />{t('加载中…')}</div>}
      {data && (
        <>
          {tab === 'jobs' && (
            <TrainJobsTab
              draft={draft}
              onDraftChange={setDraft}
              cluster={data.cluster}
              images={data.images}
              trainJobs={data.trainJobs.items}
              jobTotal={data.trainJobs.total}
              onLoadMore={loadMore}
              loading={refreshing}
              moreError={moreError}
              datasets={data.datasets}
              caches={data.caches}
              valPromptSets={data.valPromptSets}
              plugins={data.plugins}
              loraAssets={data.loraAssets}
              onRefresh={refresh}
            />
          )}
          {cacheType && (
            <CachesPromptsTab
              key={tab}
              cacheType={cacheType}
              preference={preference}
              collections={data.collections}
              valPromptSets={data.valPromptSets}
              caches={data.caches}
              precacheJobs={data.precacheJobs}
              images={data.images}
              datasets={data.datasets}
              localModels={data.localModels}
              plugins={data.plugins}
              onRefresh={refresh}
            />
          )}
          {tab === 'local-models' && (
            <LocalModelsTab localModels={data.localModels} plugins={data.plugins} onRefresh={refresh} />
          )}
          {tab === 'loras' && (
            <LoraAssetsTab loraAssets={data.loraAssets} onRefresh={refresh} onEvaluate={(id) => {
              window.location.hash = '#/training-validation/' + encodeURIComponent(id)
            }} />
          )}
          {tab === 'cluster' && (
            <ClusterImagesTab
              cluster={data.cluster}
              images={data.images}
              plugins={data.plugins}
              onRefresh={refresh}
            />
          )}
        </>
      )}
    </div>
  )
}
