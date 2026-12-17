import { t } from '../i18n'
import { Block, MetricArt } from '../MetricArt'
import { isActive, type TrainJob } from './jobs'
import type { TrainingData } from './types'

type Graphic = 'nodes' | 'layers' | 'chip' | 'blocks'

function Diagram({ kind }: { kind: Graphic }) {
  return (
    <MetricArt>
      {(face) => (
        <>
          {kind === 'nodes' && [0, 1].map((i) => (
            <g key={i} transform={`translate(${i ? 78 : 110} ${i ? 48 : 30})`}>
              {[24, 12, 0].map((y) => <Block key={y} x={0} y={y} size={21} depth={9} face={face} rack />)}
              <path d="M-11 0L0-5.5 11 0 0 5.5Z" stroke="currentColor" fill="none" />
            </g>
          ))}
          {kind === 'layers' && [70, 53, 36].map((y) => (
            <g key={y}>
              <Block x={95} y={y} size={35} depth={4} face={face} />
              <path d={`M69 ${y}l26-13 26 13-26 13Z`} stroke="currentColor" fill="none" />
            </g>
          ))}
          {kind === 'chip' && (
            <g transform="translate(95 52)">
              {[1,-1].map((dir) => (
                <g key={dir} transform={`scale(${dir} 1)`} stroke="currentColor" strokeWidth="1.5">
                  {Array.from({ length: 7 }, (_, i) => (
                    <path key={i} d={`M${5 + i*4.5} ${-9 - i*2.25}l8-4M${5 + i*4.5} ${23 - i*2.25}l8 4`} />
                  ))}
                </g>
              ))}
              <Block x={0} y={0} size={34} depth={9} face={face} />
              <Block x={0} y={-5} size={23} depth={5} face={face} />
              <path d="M-15-5L0-12.5 15-5 0 2.5Z" stroke="var(--accent-highlight)" fill="currentColor" />
            </g>
          )}
          {kind === 'blocks' && [0, 1].map((z) => (
            <g key={z} transform={`translate(95 ${49 - z*20})`}>
              {[[0, 0], [-18, 9], [18, 9], [0, 18]].map(([x, y], i) =>
                <Block key={i} x={x} y={y} size={16} depth={17} face={face} />
              )}
            </g>
          ))}
        </>
      )}
    </MetricArt>
  )
}

type OverviewData = Pick<TrainingData, 'cluster' | 'caches' | 'loraAssets'> & { trainJobs: TrainJob[] }

export default function TrainingOverview({ data }: { data: OverviewData }) {
  const { cluster, caches, trainJobs, loraAssets } = data
  const online = cluster?.agent_online
    ? cluster.nodes?.filter((node) => node.online).length ?? 0
    : 0
  const stats = [
    { kind: 'nodes', label: t('在线节点'), value: online },
    { kind: 'layers', label: t('就绪训练缓存'), value: caches.filter((c) => c.cache_type === 'train_feature' && c.status === 'ready').length },
    { kind: 'chip', label: t('进行中 / 总计'), value: trainJobs.filter(isActive).length, total: trainJobs.length },
    { kind: 'blocks', label: t('LoRA 资产'), value: loraAssets.length },
  ] as const

  return (
    <div className="metrics-grid">
      {stats.map((stat) => (
        <div key={stat.kind} className={`metric metric-${stat.kind}`}>
          <Diagram kind={stat.kind} />
          <span>{stat.label}</span>
          <strong>
            {stat.value}
            {'total' in stat && <small> / {stat.total}</small>}
            {stat.kind === 'nodes' && <i className={online ? 'online' : 'offline'} />}
          </strong>
        </div>
      ))}
    </div>
  )
}
