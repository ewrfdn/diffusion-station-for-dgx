import { t } from '../i18n'
import { Box, Cpu, Database, Folders, GitCompareArrows, HardDrive, Images, ScanLine, ScanSearch, Server, Sparkles, Workflow } from 'lucide-react'

// The first tab is also the page's default URL, including the existing #/training link.
export const trainingPages = [
  {
    id: 'training', get label() { return t('训练任务与 LoRA') }, icon: Cpu,
    tabs: [
      { id: 'jobs', get label() { return t('训练任务') }, icon: Workflow },
      { id: 'loras', get label() { return t('LoRA 管理') }, icon: Box },
      { id: 'generated-images', get label() { return t('生成记录') }, icon: Images },
    ],
  },
  {
    id: 'training-validation', get label() { return t('生图验证') }, icon: ScanLine,
    tabs: [{ id: 'evaluations', get label() { return t('生图验证') }, icon: ScanLine }],
  },
  {
    id: 'training-rl', get label() { return t('RL 训练集') }, icon: Folders,
    tabs: [{ id: 'rl-collections', get label() { return t('RL 训练集') }, icon: Folders }],
  },
  {
    id: 'training-data', get label() { return t('缓存与数据集') }, icon: Database,
    tabs: [
      { id: 'datasets', get label() { return t('训练数据集') }, icon: Database },
      { id: 'validation', get label() { return t('验证集合') }, icon: Sparkles },
      { id: 'rl', get label() { return t('RL 数据集与缓存') }, icon: GitCompareArrows },
      { id: 'mask-dpo', get label() { return t('Mask DPO 数据集与缓存') }, icon: ScanSearch },
    ],
  },
  {
    id: 'training-models', get label() { return t('本地模型管理') }, icon: HardDrive,
    tabs: [{ id: 'local-models', get label() { return t('本地模型') }, icon: HardDrive }],
  },
  {
    id: 'training-cluster', get label() { return t('集群镜像管理') }, icon: Server,
    tabs: [{ id: 'cluster', get label() { return t('集群镜像管理') }, icon: Server }],
  },
] as const

export type TrainingPage = typeof trainingPages[number]

export function activeTrainingTab(page: TrainingPage, routeId: string | null) {
  return page.tabs.find((tab) => tab.id === routeId)?.id ?? page.tabs[0].id
}
