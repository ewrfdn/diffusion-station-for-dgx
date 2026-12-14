import { useCallback, useEffect, useState } from 'react'
import { Award, Cpu, Database, Flame, Layers, LoaderCircle, RefreshCw } from 'lucide-react'
import { describeError, request } from './api.js'
import { Notice } from './components.jsx'
import ClusterImagesTab from './training/ClusterImagesTab.jsx'
import ModelsDatasetsTab from './training/ModelsDatasetsTab.jsx'
import CachesPromptsTab from './training/CachesPromptsTab.jsx'
import TrainJobsTab from './training/TrainJobsTab.jsx'
import LoraAssetsTab from './training/LoraAssetsTab.jsx'

const TABS = [
  { id: 'jobs', label: '纯 DiT 训练与采图', icon: Flame },
  { id: 'caches', label: '缓存与验证词', icon: Layers },
  { id: 'assets', label: '模型与数据集', icon: Database },
  { id: 'loras', label: '正式 LoRA 库', icon: Award },
  { id: 'cluster', label: '集群与镜像', icon: Cpu },
]

export default function Training({ tasks }) {
  const [tab, setTab] = useState('jobs')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [data, setData] = useState({
    cluster: null,
    plugins: { models: [], backends: [] },
    localModels: [],
    images: [],
    datasets: [],
    valPromptSets: [],
    caches: [],
    precacheJobs: [],
    trainJobs: [],
    loraAssets: [],
  })

  const refresh = useCallback(async () => {
    try {
      const [
        cluster,
        plugins,
        localModels,
        images,
        datasets,
        valPromptSets,
        caches,
        precacheJobs,
        trainJobs,
        loraAssets,
      ] = await Promise.all([
        request('/training/cluster/status'),
        request('/training/plugins'),
        request('/training/models'),
        request('/training/images'),
        request('/training/datasets'),
        request('/training/val-prompt-sets'),
        request('/training/caches'),
        request('/training/precache-jobs'),
        request('/training/jobs'),
        request('/loras/assets'),
      ])
      setData({
        cluster,
        plugins,
        localModels: localModels.items || [],
        images: images.items || [],
        datasets: datasets.items || [],
        valPromptSets: valPromptSets.items || [],
        caches: caches.items || [],
        precacheJobs: precacheJobs.items || [],
        trainJobs: trainJobs.items || [],
        loraAssets: loraAssets.items || [],
      })
      setError('')
    } catch (failure) {
      setError(describeError(failure, '加载训练中心数据失败'))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refresh()
    const timer = window.setInterval(refresh, 10000)
    return () => window.clearInterval(timer)
  }, [refresh])

  const captionTasks = (tasks?.items || []).filter(
    (t) =>
      t.task_type === 'image_caption' &&
      !t.deletion_pending &&
      (t.status === 'succeeded' ||
        (t.status === 'failed' && ((t.summary?.succeeded ?? 0) + (t.summary?.skipped ?? 0) > 0))),
  )
  const readyTrainCaches = data.caches.filter((c) => c.cache_type === 'train_feature' && c.status === 'ready').length
  const runningJobs = data.trainJobs.filter((j) => j.status === 'running' || j.status === 'queued').length

  return (
    <div className="training-page">
      <header className="page-heading">
        <div>
          <h1>分布式训练中心</h1>
          <p>双机 DGX Spark (ConnectX-7 200GbE) · 独立特征缓存、纯 DiT DDP LoRA 训练与 ComfyUI 成品发布</p>
        </div>
        <button className="button secondary" type="button" onClick={refresh}>
          <RefreshCw size={16} aria-hidden="true" />刷新
        </button>
      </header>

      <div className="stats-grid">
        <div className="stat">
          <span className={`stat-icon ${data.cluster?.agent_online ? 'green' : 'amber'}`}><Cpu size={19} aria-hidden="true" /></span>
          <div>
            <span>集群节点</span>
            <strong>{data.cluster?.agent_online ? `${data.cluster.nodes?.length || 1} 节点在线` : 'Agent 离线'}</strong>
          </div>
        </div>
        <div className="stat">
          <span className="stat-icon fern"><Layers size={19} aria-hidden="true" /></span>
          <div>
            <span>就绪训练缓存</span>
            <strong>{readyTrainCaches}</strong>
          </div>
        </div>
        <div className="stat">
          <span className="stat-icon amber"><Flame size={19} aria-hidden="true" /></span>
          <div>
            <span>训练任务（进行中 / 总计）</span>
            <strong>{runningJobs} / {data.trainJobs.length}</strong>
          </div>
        </div>
        <div className="stat">
          <span className="stat-icon green"><Award size={19} aria-hidden="true" /></span>
          <div>
            <span>正式 LoRA 资产</span>
            <strong>{data.loraAssets.length}</strong>
          </div>
        </div>
      </div>

      <div className="training-tab-bar" role="tablist" aria-label="训练中心导航">
        {TABS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={tab === id}
            className={`filter ${tab === id ? 'training-tab-active' : ''}`}
            aria-pressed={tab === id}
            onClick={() => setTab(id)}
          >
            <Icon size={15} aria-hidden="true" />{label}
          </button>
        ))}
      </div>

      {error && <Notice>{error}</Notice>}

      {loading ? (
        <div className="inline-loading">
          <LoaderCircle size={18} className="spin" aria-hidden="true" />正在加载训练中心…
        </div>
      ) : (
        <>
          {tab === 'jobs' && (
            <TrainJobsTab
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
