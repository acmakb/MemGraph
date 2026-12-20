import { useMemo, useState } from 'react'
import { Search, ZoomIn, ZoomOut, RotateCcw } from 'lucide-react'
import { api } from '../../services/api'
import type { GraphNode, KnowledgeGraphData } from '../../types'

interface Props {
  userId: string
  graph: KnowledgeGraphData | null
  onRefresh: () => void
}

const TYPE_COLORS: Record<string, string> = {
  user: '#4F46E5',
  person: '#0EA5E9',
  organization: '#8B5CF6',
  location: '#10B981',
  project: '#F59E0B',
  preference: '#EC4899',
  skill: '#06B6D4',
  event: '#F97316',
  concept: '#64748B',
}

export default function KnowledgeGraphView({ userId, graph, onRefresh }: Props) {
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [zoom, setZoom] = useState(1)
  const [query, setQuery] = useState('')
  const [queryHits, setQueryHits] = useState<Array<{
    source: string
    relation: string
    target: string
    hop: number
  }> | null>(null)
  const [searching, setSearching] = useState(false)

  const layout = useMemo(() => {
    const nodes = graph?.nodes || []
    const edges = graph?.edges || []
    const cx = 330
    const cy = 200
    const pos: Record<string, { x: number; y: number }> = {}

    const userNode = nodes.find((n) => n.name === '用户' || n.type === 'user')
    const others = nodes.filter((n) => n !== userNode)

    if (userNode) {
      pos[userNode.id] = { x: cx, y: cy }
    }

    const innerCap = Math.min(others.length, 12)
    others.forEach((n, idx) => {
      const isOuter = idx >= innerCap
      const ringCount = isOuter ? Math.max(1, others.length - innerCap) : Math.max(1, innerCap)
      const ringIdx = isOuter ? idx - innerCap : idx
      const radius = isOuter ? 165 : 108
      const angle = (2 * Math.PI * ringIdx) / ringCount - Math.PI / 2 + (isOuter ? 0.25 : 0)
      pos[n.id] = {
        x: cx + Math.cos(angle) * radius * 1.35,
        y: cy + Math.sin(angle) * radius * 0.92,
      }
    })

    return { nodes, edges, pos }
  }, [graph])

  const selectedNode: GraphNode | undefined = layout.nodes.find((n) => n.id === selectedId)
  const relatedEdges = useMemo(() => {
    if (!selectedId) return []
    return layout.edges.filter((e) => e.source === selectedId || e.target === selectedId)
  }, [layout.edges, selectedId])

  const nodeMap = useMemo(() => {
    const m: Record<string, GraphNode> = {}
    for (const n of layout.nodes) m[n.id] = n
    return m
  }, [layout.nodes])

  const handleGraphSearch = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!query.trim()) {
      setQueryHits(null)
      return
    }
    setSearching(true)
    try {
      const res = await api.queryUserGraph(userId, query.trim(), 2)
      setQueryHits(res.triples || [])
    } finally {
      setSearching(false)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <form onSubmit={handleGraphSearch} style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
        <div style={{ position: 'relative', flex: 1 }}>
          <Search
            size={14}
            style={{
              position: 'absolute',
              left: 10,
              top: '50%',
              transform: 'translateY(-50%)',
              color: 'var(--color-text-muted)',
            }}
          />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="2-Hop GraphRAG 关系检索：例如「我认识谁在大厂」「我在哪读研」..."
            style={{
              width: '100%',
              padding: '8px 12px 8px 30px',
              borderRadius: 8,
              border: '1px solid var(--color-border)',
              background: 'var(--color-bg)',
              fontSize: 13,
            }}
          />
        </div>
        <button
          type="submit"
          disabled={searching}
          style={{
            padding: '8px 14px',
            borderRadius: 8,
            background: 'var(--color-accent)',
            color: '#fff',
            fontSize: 12.5,
            fontWeight: 600,
          }}
        >
          {searching ? '遍历中...' : '2-Hop 检索'}
        </button>
        <button
          type="button"
          onClick={onRefresh}
          title="刷新图谱"
          style={{
            padding: '8px 10px',
            borderRadius: 8,
            border: '1px solid var(--color-border)',
            display: 'flex',
            alignItems: 'center',
          }}
        >
          <RotateCcw size={14} />
        </button>
      </form>

      {queryHits !== null && (
        <div
          style={{
            padding: '10px 12px',
            borderRadius: 10,
            background: 'var(--color-accent-subtle)',
            border: '1px solid var(--color-border)',
            fontSize: 12.5,
          }}
        >
          <div style={{ fontWeight: 700, marginBottom: 6 }}>
            2-Hop 命中路径（{queryHits.length} 条）
          </div>
          {queryHits.length === 0 ? (
            <div style={{ color: 'var(--color-text-dim)' }}>未命中匹配的关系路径</div>
          ) : (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {queryHits.map((t, idx) => (
                <span key={idx} className="mem-tag">
                  [{t.hop}-hop] {t.source} —<b>{t.relation}</b>→ {t.target}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {layout.nodes.length === 0 ? (
        <div className="mem-empty">
          暂无知识图谱实体。在对话中介绍你的学校、城市、朋友、项目或偏好后将自动构建实体关系图。
        </div>
      ) : (
        <div
          style={{
            position: 'relative',
            border: '1px solid var(--color-border)',
            borderRadius: 12,
            background: 'var(--color-bg)',
            overflow: 'hidden',
          }}
        >
          <div
            style={{
              position: 'absolute',
              top: 10,
              right: 10,
              display: 'flex',
              gap: 6,
              zIndex: 2,
            }}
          >
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(1.8, z + 0.2))}
              style={{
                padding: 6,
                borderRadius: 6,
                background: 'var(--color-surface)',
                border: '1px solid var(--color-border)',
              }}
              title="放大"
            >
              <ZoomIn size={14} />
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.6, z - 0.2))}
              style={{
                padding: 6,
                borderRadius: 6,
                background: 'var(--color-surface)',
                border: '1px solid var(--color-border)',
              }}
              title="缩小"
            >
              <ZoomOut size={14} />
            </button>
          </div>

          <svg
            viewBox="0 0 660 400"
            style={{ width: '100%', height: 360, display: 'block' }}
          >
            <g transform={`translate(${330 * (1 - zoom)}, ${200 * (1 - zoom)}) scale(${zoom})`}>
              {layout.edges.map((e) => {
                const p1 = layout.pos[e.source]
                const p2 = layout.pos[e.target]
                if (!p1 || !p2) return null
                const active = selectedId === e.source || selectedId === e.target
                const mx = (p1.x + p2.x) / 2
                const my = (p1.y + p2.y) / 2
                return (
                  <g key={e.id} opacity={selectedId && !active ? 0.25 : 0.9}>
                    <line
                      x1={p1.x}
                      y1={p1.y}
                      x2={p2.x}
                      y2={p2.y}
                      stroke={active ? 'var(--color-accent)' : 'var(--color-text-muted)'}
                      strokeWidth={active ? 2 : 1.2}
                    />
                    <text
                      x={mx}
                      y={my - 4}
                      textAnchor="middle"
                      fontSize="10"
                      fill="var(--color-text-dim)"
                    >
                      {e.relation}
                    </text>
                  </g>
                )
              })}

              {layout.nodes.map((n) => {
                const p = layout.pos[n.id]
                if (!p) return null
                const color = TYPE_COLORS[n.type] || TYPE_COLORS.concept
                const r = n.name === '用户' ? 22 : Math.min(19, 12 + n.mentions)
                const isSel = selectedId === n.id
                return (
                  <g
                    key={n.id}
                    transform={`translate(${p.x}, ${p.y})`}
                    onClick={() => setSelectedId(isSel ? null : n.id)}
                    style={{ cursor: 'pointer' }}
                  >
                    <circle
                      r={r + (isSel ? 3 : 0)}
                      fill={color}
                      stroke={isSel ? '#fff' : 'var(--color-surface)'}
                      strokeWidth={isSel ? 3 : 2}
                    />
                    <text
                      y={r + 13}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight={n.name === '用户' || isSel ? '700' : '500'}
                      fill="var(--color-text)"
                    >
                      {n.name.slice(0, 10)}
                    </text>
                  </g>
                )
              })}
            </g>
          </svg>

          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              padding: '8px 12px',
              borderTop: '1px solid var(--color-border)',
              fontSize: 11.5,
              color: 'var(--color-text-dim)',
              flexWrap: 'wrap',
              gap: 8,
            }}
          >
            <span>
              实体 {graph?.stats.node_count || 0} 个 · 关系 {graph?.stats.edge_count || 0} 条
            </span>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              {Object.entries(TYPE_COLORS)
                .slice(0, 6)
                .map(([t, c]) => (
                  <span key={t} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                    <span style={{ width: 8, height: 8, borderRadius: '50%', background: c }} />
                    {t}
                  </span>
                ))}
            </div>
          </div>
        </div>
      )}

      {selectedNode && (
        <div className="mem-card">
          <div className="mem-card-header">
            <span className="mem-layer-badge mem-layer--core">{selectedNode.type}</span>
            <strong>{selectedNode.name}</strong>
            <span className="mem-meta-count">提及 {selectedNode.mentions} 次</span>
          </div>
          {relatedEdges.length === 0 ? (
            <div style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>暂无关联边</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              {relatedEdges.map((e) => (
                <div key={e.id} style={{ fontSize: 12.5 }}>
                  <b>{nodeMap[e.source]?.name || e.source}</b> —{' '}
                  <span style={{ color: 'var(--color-accent)' }}>{e.relation}</span> →{' '}
                  <b>{nodeMap[e.target]?.name || e.target}</b>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
