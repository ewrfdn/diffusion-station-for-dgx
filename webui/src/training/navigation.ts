import { Box, Columns2, Cpu, Database, HardDrive, Server, Sparkles, Workflow } from 'lucide-react'

// The first tab is also the page's default URL, including the existing #/training link.
export const trainingPages = [
  {
    id: 'training', label: '训练任务与 LoRA', icon: Cpu,
    tabs: [
      { id: 'jobs', label: '训练任务', icon: Workflow },
      { id: 'loras', label: 'LoRA 管理', icon: Box },
      { id: 'evaluations', label: '独立评测', icon: Columns2 },
    ],
  },
  {
    id: 'training-data', label: '缓存与数据集', icon: Database,
    tabs: [
      { id: 'datasets', label: '训练数据集', icon: Database },
      { id: 'validation', label: '验证集合', icon: Sparkles },
    ],
  },
  {
    id: 'training-models', label: '本地模型管理', icon: HardDrive,
    tabs: [{ id: 'local-models', label: '本地模型', icon: HardDrive }],
  },
  {
    id: 'training-cluster', label: '集群镜像管理', icon: Server,
    tabs: [{ id: 'cluster', label: '集群镜像管理', icon: Server }],
  },
] as const

export type TrainingPage = typeof trainingPages[number]

export function activeTrainingTab(page: TrainingPage, routeId: string | null) {
  return page.tabs.find((tab) => tab.id === routeId)?.id ?? page.tabs[0].id
}
