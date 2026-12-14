import { useCallback, useEffect, useRef, useState } from 'react'
import { Box, Cpu, Database, Layers, LoaderCircle, Plus, RefreshCw, Workflow } from 'lucide-react'
import { describeError, request } from './api'
import { Notice } from './components'
import { canExportCollection } from './datasetSources'
import type { TasksState } from './tasks.types'
import ClusterImagesTab from './training/ClusterImagesTab'
import ModelsDatasetsTab from './training/ModelsDatasetsTab'
import CachesPromptsTab from './training/CachesPromptsTab'
import TrainJobsTab from './training/TrainJobsTab'
import LoraAssetsTab from './training/LoraAssetsTab'
import TrainingOverview from './training/TrainingOverview'
import type { TrainingData } from './training/types'
import type { JobForm, TrainJob } from './training/jobs'
import './training/training.css'

const tabs = [
  { id: 'jobs', label: '训练任务', compact: '任务', icon: Workflow },
  { id: 'caches', label: '缓存与验证词', compact: '缓存', icon: Layers },
  { id: 'assets', label: '模型与数据集', compact: '模型数据', icon: Database },
  { id: 'loras', label: 'LoRA 库', compact: 'LoRA', icon: Box },
  { id: 'cluster', label: '集群与镜像', compact: '集群', icon: Cpu },
] as const

type Overview = TrainingData & { trainJobs: TrainJob[] }

async function loadTraining(signal: AbortSignal): Promise<Overview> {
  const list = async <T,>(path: string) => (await request<{ items: T }>(path, { signal })).items
  const [cluster, plugins, localModels, images, datasets, valPromptSets, caches, precacheJobs, trainJobs, loraAssets] =
    await Promise.all([
      request<Overview['cluster']>('/training/cluster/status', { signal }),
      request<Overview['plugins']>('/training/plugins', { signal }),
      list<Overview['localModels']>('/training/models'),
      list<Overview['images']>('/training/images'),
      list<Overview['datasets']>('/training/datasets'),
      list<Overview['valPromptSets']>('/training/val-prompt-sets'),
      list<Overview['caches']>('/training/caches'),
      list<Overview['precacheJobs']>('/training/precache-jobs'),
      list<TrainJob[]>('/training/jobs'),
      list<Overview['loraAssets']>('/loras/assets'),
    ])
  return { cluster, plugins, localModels, images, datasets, valPromptSets, caches, precacheJobs, trainJobs, loraAssets }
}

export default function Training({ tasks }: { tasks: TasksState }) {
  const [tab, setTab] = useState<typeof tabs[number]['id']>('jobs')
  const [data, setData] = useState<Overview | null>(null)
  const [error, setError] = useState('')
  const [refreshing, setRefreshing] = useState(false)
  const [draft, setDraft] = useState<Partial<JobForm> | null>(null)
  const inFlight = useRef<AbortController | null>(null)

  const refresh = useCallback(async () => {
    inFlight.current?.abort()
    const controller = new AbortController()
    inFlight.current = controller
    setRefreshing(true)
    try {
      const next = await loadTraining(controller.signal)
      if (!controller.signal.aborted) {
        setData(next)
        setError('')
      }
    } catch (failure) {
      if (!controller.signal.aborted) setError(describeError(failure, '加载训练中心数据失败'))
    } finally {
      if (!controller.signal.aborted) {
        inFlight.current = null
        setRefreshing(false)
      }
    }
  }, [])

  useEffect(() => {
    refresh()
    const timer = window.setInterval(() => {
      if (!inFlight.current) refresh()
    }, 10000)
    return () => {
      window.clearInterval(timer)
      inFlight.current?.abort()
    }
  }, [refresh])

  const captionTasks = (tasks.items || []).filter(canExportCollection)
  const canCreate = data?.caches.some((c) => c.cache_type === 'train_feature' && c.status === 'ready')

  return (
    <div className="training-page">
      <header className="page-heading">
        <h1>分布式训练中心</h1>
        <div className="training-inline-actions">
          <button className="button secondary refresh-training" type="button" disabled={refreshing} onClick={refresh} aria-label="刷新">
            <RefreshCw size={16} className={refreshing ? 'spin' : ''} aria-hidden="true" /><span>刷新</span>
          </button>
          {tab === 'jobs' && (
            <button className="button primary" type="button" disabled={!canCreate} onClick={() => setDraft({})}
              title={canCreate ? '新建 DiT 训练' : '请先准备训练缓存'}>
              <Plus size={17} aria-hidden="true" />新建训练
            </button>
          )}
        </div>
      </header>

      {error && <Notice>{error}</Notice>}
      {!data && !error && <div className="inline-loading"><LoaderCircle size={18} className="spin" />加载中…</div>}
      {data && (
        <>
          <TrainingOverview data={data} />
          <nav className="training-tab-bar" aria-label="训练中心导航">
            {tabs.map(({ id, label, compact, icon: Icon }) => (
              <button key={id} type="button" aria-label={label} aria-pressed={tab === id} onClick={() => setTab(id)}>
                <Icon size={17} aria-hidden="true" />
                <span className="full-tab">{label}</span>
                <span className="compact-tab">{compact}</span>
              </button>
            ))}
          </nav>
          {tab === 'jobs' && (
            <TrainJobsTab
              draft={draft}
              onDraftChange={setDraft}
              trainJobs={data.trainJobs}
              caches={data.caches}
              plugins={data.plugins}
              loraAssets={data.loraAssets}
              onRefresh={refresh}
            />
          )}
          {tab === 'caches' && (
            <CachesPromptsTab
              valPromptSets={data.valPromptSets}
              caches={data.caches}
              precacheJobs={data.precacheJobs}
              datasets={data.datasets}
              localModels={data.localModels}
              plugins={data.plugins}
              onRefresh={refresh}
            />
          )}
          {tab === 'assets' && (
            <ModelsDatasetsTab
              localModels={data.localModels}
              datasets={data.datasets}
              plugins={data.plugins}
              captionTasks={captionTasks}
              onRefresh={refresh}
            />
          )}
          {tab === 'loras' && (
            <LoraAssetsTab loraAssets={data.loraAssets} onRefresh={refresh} />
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
