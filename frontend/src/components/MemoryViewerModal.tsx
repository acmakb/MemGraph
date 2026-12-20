import { useCallback, useEffect, useState } from 'react'
import { Edit3, History, Network, Plug, Save, Trash2, X } from 'lucide-react'
import { api } from '../api'
import { useStore } from '../store'
import KnowledgeGraphView from './KnowledgeGraphView'
import type {
  KnowledgeGraphData,
  MCPToolsResponse,
  MemoryDetail,
  MemoryDetailResponse,
  PendingReview,
  TodoItem,
  UserProfileData,
} from '../types'
import './MemoryViewerModal.css'

interface Props {
  onClose: () => void
}

type TabKey = 'memories' | 'graph' | 'profile' | 'reviews' | 'todos' | 'mcp'

const CATEGORY_LABELS: Record<string, string> = {
  emotion: '情感',
  fact: '事实',
  relationship: '关系',
  event: '事件',
  preference: '偏好',
  goal: '目标',
  concern: '困扰',
}

const EMOTION_LABELS: Record<string, string> = {
  happy: '开心',
  sad: '难过',
  anxious: '焦虑',
  angry: '生气',
  neutral: '平静',
  excited: '兴奋',
  fearful: '害怕',
  grateful: '感恩',
  lonely: '孤独',
  hopeful: '希望',
  stressed: '压力',
  relieved: '安心',
}

function formatTime(ts: number): string {
  if (!ts) return ''
  const d = new Date(ts * 1000)
  const y = d.getFullYear()
  const m = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  const t = `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
  return `${y}-${m}-${day} ${t}`
}

function getTemporalLabel(temporal: Record<string, unknown>): string | null {
  if (!temporal) return null
  const et = temporal.event_time as Record<string, unknown> | undefined
  if (et?.description) return String(et.description)
  const tc = temporal.time_context as Record<string, unknown> | undefined
  if (tc?.season) return String(tc.season)
  if (tc?.life_stage) return String(tc.life_stage)
  return null
}

function splitTags(raw: string): string[] {
  return raw
    .split(/[,，、\n]/)
    .map((s) => s.trim())
    .filter(Boolean)
}

export default function MemoryViewerModal({ onClose }: Props) {
  const userId = useStore((s) => s.userId)
  const resolveReviewStore = useStore((s) => s.resolveReview)
  const loadMemoryStats = useStore((s) => s.loadMemoryStats)

  const [activeTab, setActiveTab] = useState<TabKey>('memories')
  const [loading, setLoading] = useState(true)
  const [memoryData, setMemoryData] = useState<MemoryDetailResponse | null>(null)
  const [graphData, setGraphData] = useState<KnowledgeGraphData | null>(null)
  const [mcpData, setMcpData] = useState<MCPToolsResponse | null>(null)
  const [profile, setProfile] = useState<UserProfileData | null>(null)
  const [todos, setTodos] = useState<TodoItem[]>([])
  const [reviews, setReviews] = useState<PendingReview[]>([])
  const [error, setError] = useState('')

  // RAG Debugger state
  const [ragQuery, setRagQuery] = useState('')
  const [ragMode, setRagMode] = useState('hybrid_rerank_cutoff')
  const [ragResults, setRagResults] = useState<MemoryDetail[] | null>(null)
  const [ragTriples, setRagTriples] = useState<
    Array<{ source: string; relation: string; target: string; hop: number }>
  >([])
  const [ragLatency, setRagLatency] = useState<number | null>(null)
  const [ragSearching, setRagSearching] = useState(false)
  const [showSuperseded, setShowSuperseded] = useState(false)

  // Review inline edits
  const [reviewEdits, setReviewEdits] = useState<Record<string, string>>({})

  // Todo creation state
  const [newTodoText, setNewTodoText] = useState('')
  const [newTodoPriority, setNewTodoPriority] = useState('medium')

  // External MCP server registration state
  const [mcpName, setMcpName] = useState('')
  const [mcpTransport, setMcpTransport] = useState<'streamable_http' | 'stdio'>('streamable_http')
  const [mcpEndpoint, setMcpEndpoint] = useState('')
  const [mcpBusy, setMcpBusy] = useState(false)
  const [mcpNotice, setMcpNotice] = useState('')

  const loadAll = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const [memRes, profRes, todoRes, graphRes, mcpRes] = await Promise.allSettled([
        api.getMemoryDetail(userId),
        api.getUserProfile(userId),
        api.getTodos(userId),
        api.getUserGraph(userId, 80),
        api.getMCPTools(userId),
      ])
      if (memRes.status === 'fulfilled') {
        setMemoryData(memRes.value)
        setReviews(memRes.value.pending_reviews || [])
      } else {
        throw memRes.reason
      }
      if (profRes.status === 'fulfilled') setProfile(profRes.value.profile)
      if (todoRes.status === 'fulfilled') setTodos(todoRes.value.todos || [])
      if (graphRes.status === 'fulfilled') setGraphData(graphRes.value)
      if (mcpRes.status === 'fulfilled') setMcpData(mcpRes.value)
    } catch (e) {
      setError(e instanceof Error ? e.message : '加载失败')
    } finally {
      setLoading(false)
    }
  }, [userId])

  useEffect(() => {
    loadAll()
  }, [loadAll])

  const allMemories: (MemoryDetail & { layerName: 'core' | 'important' | 'regular' })[] = []
  if (memoryData) {
    for (const m of memoryData.layers.core ?? []) allMemories.push({ ...m, layerName: 'core' })
    for (const m of memoryData.layers.important ?? [])
      allMemories.push({ ...m, layerName: 'important' })
    for (const m of memoryData.layers.regular ?? []) allMemories.push({ ...m, layerName: 'regular' })
    allMemories.sort((a, b) => b.created_at - a.created_at)
  }
  const supersededMemories = memoryData?.superseded ?? []

  const handleRunRagSearch = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!ragQuery.trim()) {
      setRagResults(null)
      setRagTriples([])
      setRagLatency(null)
      return
    }
    setRagSearching(true)
    try {
      const res = await api.searchMemory(userId, ragQuery.trim(), ragMode, 6)
      setRagResults(res.results)
      setRagTriples(res.graph_triples || [])
      setRagLatency(res.latency_ms)
    } catch (err) {
      setError(err instanceof Error ? err.message : '检索失败')
    } finally {
      setRagSearching(false)
    }
  }

  const handleChangeLayer = async (memoryId: string, newLayer: number) => {
    await api.updateMemoryLayer(userId, memoryId, newLayer)
    await loadAll()
  }

  const handleDeleteMemory = async (memoryId: string) => {
    await api.deleteSingleMemory(userId, memoryId)
    await Promise.all([loadAll(), loadMemoryStats()])
  }

  const handleReviewDecision = async (reviewId: string, decision: 'approve' | 'reject') => {
    const edited = decision === 'approve' ? reviewEdits[reviewId] : undefined
    await resolveReviewStore(reviewId, decision, edited)
    await loadAll()
  }

  const handleAddTodo = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newTodoText.trim()) return
    await api.createTodo(userId, newTodoText.trim(), newTodoPriority)
    setNewTodoText('')
    await loadAll()
  }

  const handleToggleTodo = async (todo: TodoItem) => {
    await api.toggleTodo(userId, todo.id, !todo.done)
    await loadAll()
  }

  const handleDeleteTodo = async (todoId: string) => {
    await api.deleteTodo(userId, todoId)
    await loadAll()
  }

  const handleSaveProfile = async (updates: Record<string, unknown>) => {
    await api.updateUserProfile(userId, updates)
    await loadAll()
  }

  const handleRegisterMCP = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!mcpName.trim() || !mcpEndpoint.trim()) return
    setMcpBusy(true)
    setMcpNotice('')
    try {
      const res = await api.registerMCPServer(mcpName.trim(), mcpTransport, mcpEndpoint.trim())
      setMcpName('')
      setMcpEndpoint('')
      setMcpNotice(
        `已注册 ${res.server.name}，探测到 ${res.server.discovered_tools.length} 个远程工具`
      )
      await loadAll()
    } catch (err) {
      setMcpNotice(err instanceof Error ? `注册失败：${err.message}` : '注册失败')
    } finally {
      setMcpBusy(false)
    }
  }

  const handleDeleteMCP = async (name: string) => {
    setMcpBusy(true)
    setMcpNotice('')
    try {
      await api.deleteMCPServer(name)
      setMcpNotice(`已移除 MCP 服务 ${name}`)
      await loadAll()
    } catch (err) {
      setMcpNotice(err instanceof Error ? `移除失败：${err.message}` : '移除失败')
    } finally {
      setMcpBusy(false)
    }
  }

  const openTodoCount = todos.filter((t) => !t.done).length
  const graphNodeCount = graphData?.stats.node_count ?? 0
  const mcpToolCount =
    (mcpData?.builtin_tools.length ?? 0) +
    (mcpData?.external_servers.reduce((acc, s) => acc + s.discovered_tools.length, 0) ?? 0)

  return (
    <div className="mem-viewer-overlay" onClick={onClose}>
      <div className="mem-viewer-content" onClick={(e) => e.stopPropagation()}>
        <div className="mem-viewer-header">
          <span className="mem-viewer-title">记忆图谱与工作台 · {userId}</span>
          <button className="mem-viewer-close" onClick={onClose}>
            &times;
          </button>
        </div>

        {memoryData?.working_memory?.summary && (
          <div className="mem-working-bar">
            <div className="mem-working-label">跨会话工作记忆</div>
            <div className="mem-working-summary">{memoryData.working_memory.summary}</div>
            {memoryData.working_memory.open_topics.length > 0 && (
              <div className="mem-working-topics">
                {memoryData.working_memory.open_topics.map((t, i) => (
                  <span key={i} className="mem-topic-tag">
                    {t}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        <div className="mem-viewer-tabs">
          <button
            className={`mem-tab ${activeTab === 'memories' ? 'mem-tab--active' : ''}`}
            onClick={() => setActiveTab('memories')}
          >
            长期记忆 <span className="mem-tab-count">{allMemories.length}</span>
          </button>
          <button
            className={`mem-tab ${activeTab === 'graph' ? 'mem-tab--active' : ''}`}
            onClick={() => setActiveTab('graph')}
          >
            <Network size={13} /> 知识图谱 <span className="mem-tab-count">{graphNodeCount}</span>
          </button>
          <button
            className={`mem-tab ${activeTab === 'profile' ? 'mem-tab--active' : ''}`}
            onClick={() => setActiveTab('profile')}
          >
            用户档案卡
          </button>
          <button
            className={`mem-tab ${activeTab === 'reviews' ? 'mem-tab--active' : ''}`}
            onClick={() => setActiveTab('reviews')}
          >
            敏感审核 <span className="mem-tab-count">{reviews.length}</span>
          </button>
          <button
            className={`mem-tab ${activeTab === 'todos' ? 'mem-tab--active' : ''}`}
            onClick={() => setActiveTab('todos')}
          >
            待办事项 <span className="mem-tab-count">{openTodoCount}</span>
          </button>
          <button
            className={`mem-tab ${activeTab === 'mcp' ? 'mem-tab--active' : ''}`}
            onClick={() => setActiveTab('mcp')}
          >
            <Plug size={13} /> MCP 工具 <span className="mem-tab-count">{mcpToolCount}</span>
          </button>
        </div>

        <div className="mem-viewer-body">
          {loading && <div className="mem-viewer-loading">加载中...</div>}
          {error && <div className="mem-viewer-error">{error}</div>}

          {!loading && !error && activeTab === 'memories' && (
            <div>
              <form
                onSubmit={handleRunRagSearch}
                style={{ display: 'flex', gap: 8, marginBottom: 14, flexWrap: 'wrap' }}
              >
                <input
                  type="text"
                  value={ragQuery}
                  onChange={(e) => setRagQuery(e.target.value)}
                  placeholder="3-Way GraphRAG 检索调试：对比 BM25 / Qdrant / 2-Hop 图谱与自适应截断..."
                  style={{
                    flex: 1,
                    minWidth: 200,
                    padding: '8px 12px',
                    borderRadius: 8,
                    border: '1px solid var(--color-border)',
                    background: 'var(--color-bg)',
                    color: 'var(--color-text)',
                    fontSize: 13,
                  }}
                />
                <select
                  value={ragMode}
                  onChange={(e) => setRagMode(e.target.value)}
                  style={{
                    padding: '8px 10px',
                    borderRadius: 8,
                    border: '1px solid var(--color-border)',
                    fontSize: 12,
                    background: 'var(--color-surface)',
                    color: 'var(--color-text)',
                  }}
                >
                  <option value="hybrid_rerank_cutoff">GraphRAG + Adaptive Cutoff</option>
                  <option value="hybrid_rerank">Hybrid RRF + Rerank</option>
                  <option value="hybrid_rrf">3-Way Hybrid RRF</option>
                  <option value="bm25">BM25 稀疏检索</option>
                  <option value="vector">Qdrant 向量检索</option>
                </select>
                <button
                  type="submit"
                  disabled={ragSearching}
                  style={{
                    padding: '8px 14px',
                    borderRadius: 8,
                    background: 'var(--color-accent)',
                    color: '#fff',
                    fontSize: 12.5,
                    fontWeight: 600,
                  }}
                >
                  {ragSearching ? '检索中...' : '检索'}
                </button>
                {ragResults !== null && (
                  <button
                    type="button"
                    onClick={() => {
                      setRagQuery('')
                      setRagResults(null)
                      setRagTriples([])
                      setRagLatency(null)
                    }}
                    style={{
                      padding: '8px 10px',
                      borderRadius: 8,
                      border: '1px solid var(--color-border)',
                      fontSize: 12,
                    }}
                  >
                    重置
                  </button>
                )}
              </form>

              {ragResults !== null && (
                <div style={{ marginBottom: 16 }}>
                  <div className="mem-section-title">
                    RAG 调试结果（模式：{ragMode} · 耗时 {ragLatency}ms · 命中 {ragResults.length} 条）
                  </div>
                  {ragTriples.length > 0 && (
                    <div
                      style={{
                        marginBottom: 10,
                        padding: '8px 12px',
                        borderRadius: 8,
                        background: 'var(--color-accent-subtle)',
                        fontSize: 12,
                      }}
                    >
                      <div style={{ fontWeight: 700, marginBottom: 4, color: 'var(--color-accent)' }}>
                        2-Hop 图谱关联路径（{ragTriples.length}）
                      </div>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                        {ragTriples.map((t, idx) => (
                          <span key={idx} className="mem-tag">
                            [{t.hop}-hop] {t.source} —{t.relation}→ {t.target}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                  {ragResults.length === 0 ? (
                    <div className="mem-empty">未命中相关记忆</div>
                  ) : (
                    <div className="mem-list">
                      {ragResults.map((m) => (
                        <div key={m.id} className="mem-card">
                          <div className="mem-card-content">{m.content}</div>
                          {m.scores && (
                            <div className="mem-card-meta" style={{ flexWrap: 'wrap' }}>
                              {Object.entries(m.scores).map(([k, v]) => (
                                <span key={k} className="mem-tag">
                                  {k}: {String(v)}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {ragResults === null && (
                <>
                  <MemoryList
                    memories={allMemories}
                    onChangeLayer={handleChangeLayer}
                    onDelete={handleDeleteMemory}
                  />

                  {supersededMemories.length > 0 && (
                    <div style={{ marginTop: 20 }}>
                      <button
                        type="button"
                        onClick={() => setShowSuperseded((v) => !v)}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 6,
                          fontSize: 12.5,
                          fontWeight: 700,
                          color: 'var(--color-text-dim)',
                          marginBottom: 10,
                        }}
                      >
                        <History size={14} />
                        {showSuperseded ? '收起' : '查看'}历史演化归档（被矛盾更新取代：
                        {supersededMemories.length} 条）
                      </button>

                      {showSuperseded && (
                        <div className="mem-list">
                          {supersededMemories.map((m) => (
                            <div
                              key={m.id}
                              className="mem-card"
                              style={{ opacity: 0.72, borderStyle: 'dashed' }}
                            >
                              <div className="mem-card-header">
                                <span className="mem-layer-badge mem-layer--regular">已取代</span>
                                <span className="mem-card-category">
                                  {CATEGORY_LABELS[m.category] || m.category}
                                </span>
                                <span className="mem-card-time">{formatTime(m.created_at)}</span>
                              </div>
                              <div
                                className="mem-card-content"
                                style={{ textDecoration: 'line-through' }}
                              >
                                {m.content}
                              </div>
                              {m.superseded_by && (
                                <div className="mem-card-meta">
                                  <span className="mem-meta-count">
                                    Superseded by: <code>{m.superseded_by}</code>
                                  </span>
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {!loading && !error && activeTab === 'graph' && (
            <KnowledgeGraphView userId={userId} graph={graphData} onRefresh={loadAll} />
          )}

          {!loading && !error && activeTab === 'profile' && profile && (
            <ProfileView
              profile={profile}
              coreMemories={memoryData?.layers.core ?? []}
              onSaveProfile={handleSaveProfile}
            />
          )}

          {!loading && !error && activeTab === 'reviews' && (
            <div>
              {reviews.length === 0 ? (
                <div className="mem-empty">当前没有等待审批的敏感记忆</div>
              ) : (
                <div className="mem-list">
                  {reviews.map((rev) => {
                    const draft = reviewEdits[rev.id] ?? rev.candidate_content
                    return (
                      <div key={rev.id} className="mem-card">
                        <div className="mem-card-header">
                          <span className="mem-layer-badge mem-layer--important">
                            {rev.sensitivity_type}
                          </span>
                          <span className="mem-card-time">{formatTime(rev.created_at)}</span>
                        </div>
                        <div style={{ fontSize: 12, color: 'var(--color-text-dim)', marginBottom: 8 }}>
                          原因：{rev.reason}（支持批准前手动脱敏编辑）
                        </div>
                        <input
                          type="text"
                          value={draft}
                          onChange={(e) =>
                            setReviewEdits((prev) => ({ ...prev, [rev.id]: e.target.value }))
                          }
                          style={{
                            width: '100%',
                            padding: '7px 10px',
                            borderRadius: 8,
                            border: '1px solid var(--color-border)',
                            background: 'var(--color-surface)',
                            color: 'var(--color-text)',
                            fontSize: 13,
                            marginBottom: 10,
                          }}
                        />
                        <div style={{ display: 'flex', gap: 8 }}>
                          <button
                            type="button"
                            disabled={!draft.trim()}
                            onClick={() => handleReviewDecision(rev.id, 'approve')}
                            style={{
                              padding: '5px 12px',
                              borderRadius: 6,
                              background: 'var(--color-success)',
                              color: '#fff',
                              fontSize: 12,
                              fontWeight: 600,
                            }}
                          >
                            批准写入
                          </button>
                          <button
                            type="button"
                            onClick={() => handleReviewDecision(rev.id, 'reject')}
                            style={{
                              padding: '5px 12px',
                              borderRadius: 6,
                              border: '1px solid var(--color-border)',
                              fontSize: 12,
                            }}
                          >
                            拒绝丢弃
                          </button>
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          )}

          {!loading && !error && activeTab === 'todos' && (
            <div>
              <form onSubmit={handleAddTodo} style={{ display: 'flex', gap: 8, marginBottom: 14 }}>
                <input
                  type="text"
                  value={newTodoText}
                  onChange={(e) => setNewTodoText(e.target.value)}
                  placeholder="新增持久化待办（与 Agent 工具 / MCP 实时同步）..."
                  style={{
                    flex: 1,
                    padding: '8px 12px',
                    borderRadius: 8,
                    border: '1px solid var(--color-border)',
                    background: 'var(--color-bg)',
                    color: 'var(--color-text)',
                    fontSize: 13,
                  }}
                />
                <select
                  value={newTodoPriority}
                  onChange={(e) => setNewTodoPriority(e.target.value)}
                  style={{
                    padding: '8px 10px',
                    borderRadius: 8,
                    border: '1px solid var(--color-border)',
                    background: 'var(--color-surface)',
                    color: 'var(--color-text)',
                    fontSize: 12,
                  }}
                >
                  <option value="high">高优先级</option>
                  <option value="medium">中优先级</option>
                  <option value="low">低优先级</option>
                </select>
                <button
                  type="submit"
                  style={{
                    padding: '8px 14px',
                    borderRadius: 8,
                    background: 'var(--color-accent)',
                    color: '#fff',
                    fontSize: 12.5,
                    fontWeight: 600,
                  }}
                >
                  添加
                </button>
              </form>

              {todos.length === 0 ? (
                <div className="mem-empty">暂无待办事项，可在对话中让 Agent 帮你创建</div>
              ) : (
                <div className="mem-list">
                  {todos.map((t) => (
                    <div
                      key={t.id}
                      className="mem-card"
                      style={{ display: 'flex', alignItems: 'center', gap: 10 }}
                    >
                      <input
                        type="checkbox"
                        checked={t.done}
                        onChange={() => handleToggleTodo(t)}
                      />
                      <div style={{ flex: 1 }}>
                        <div
                          className="mem-card-content"
                          style={{
                            textDecoration: t.done ? 'line-through' : 'none',
                            opacity: t.done ? 0.55 : 1,
                          }}
                        >
                          {t.content}
                        </div>
                        <div className="mem-card-meta">
                          <span className="mem-tag">优先级: {t.priority}</span>
                          {t.due_date && <span className="mem-tag mem-tag--time">{t.due_date}</span>}
                          <span className="mem-meta-count">ID: {t.id}</span>
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => handleDeleteTodo(t.id)}
                        style={{ color: 'var(--color-danger)', fontSize: 12, padding: '4px 8px' }}
                      >
                        删除
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {!loading && !error && activeTab === 'mcp' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div className="mem-section" style={{ marginBottom: 0 }}>
                <div className="mem-section-title">
                  注册外部 MCP Server（Streamable HTTP / stdio 热插拔）
                </div>
                <form
                  onSubmit={handleRegisterMCP}
                  style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}
                >
                  <input
                    type="text"
                    value={mcpName}
                    onChange={(e) => setMcpName(e.target.value)}
                    placeholder="服务名称（如 github / docs）"
                    style={{
                      width: 150,
                      padding: '8px 10px',
                      borderRadius: 8,
                      border: '1px solid var(--color-border)',
                      background: 'var(--color-bg)',
                      color: 'var(--color-text)',
                      fontSize: 12.5,
                    }}
                  />
                  <select
                    value={mcpTransport}
                    onChange={(e) =>
                      setMcpTransport(e.target.value as 'streamable_http' | 'stdio')
                    }
                    style={{
                      padding: '8px 10px',
                      borderRadius: 8,
                      border: '1px solid var(--color-border)',
                      background: 'var(--color-surface)',
                      color: 'var(--color-text)',
                      fontSize: 12.5,
                    }}
                  >
                    <option value="streamable_http">Streamable HTTP</option>
                    <option value="stdio">stdio 命令</option>
                  </select>
                  <input
                    type="text"
                    value={mcpEndpoint}
                    onChange={(e) => setMcpEndpoint(e.target.value)}
                    placeholder={
                      mcpTransport === 'streamable_http'
                        ? 'http://localhost:8001/mcp'
                        : 'uv run python path/to/mcp_server.py'
                    }
                    style={{
                      flex: 1,
                      minWidth: 220,
                      padding: '8px 10px',
                      borderRadius: 8,
                      border: '1px solid var(--color-border)',
                      background: 'var(--color-bg)',
                      color: 'var(--color-text)',
                      fontSize: 12.5,
                    }}
                  />
                  <button
                    type="submit"
                    disabled={mcpBusy}
                    style={{
                      padding: '8px 14px',
                      borderRadius: 8,
                      background: 'var(--color-accent)',
                      color: '#fff',
                      fontSize: 12.5,
                      fontWeight: 600,
                    }}
                  >
                    {mcpBusy ? '连接中...' : '添加并探测'}
                  </button>
                </form>
                {mcpNotice && (
                  <div style={{ fontSize: 12, color: 'var(--color-accent)', marginBottom: 8 }}>
                    {mcpNotice}
                  </div>
                )}

                {mcpData && mcpData.external_servers.length > 0 ? (
                  <div className="mem-list">
                    {mcpData.external_servers.map((srv) => (
                      <div key={srv.name} className="mem-card">
                        <div className="mem-card-header">
                          <span className="mem-layer-badge mem-layer--important">
                            {srv.transport}
                          </span>
                          <strong>{srv.name}</strong>
                          <code style={{ fontSize: 11.5, color: 'var(--color-text-dim)' }}>
                            {srv.endpoint}
                          </code>
                          <button
                            type="button"
                            onClick={() => handleDeleteMCP(srv.name)}
                            style={{
                              marginLeft: 'auto',
                              color: 'var(--color-danger)',
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: 4,
                              fontSize: 11.5,
                            }}
                          >
                            <Trash2 size={12} /> 移除
                          </button>
                        </div>
                        <div className="mem-card-tags">
                          {srv.discovered_tools.length === 0 ? (
                            <span className="mem-meta-count">暂未发现远程工具（可检查端点连通性）</span>
                          ) : (
                            srv.discovered_tools.map((t) => (
                              <span key={t.name} className="mem-tag" title={t.description}>
                                {t.name}
                              </span>
                            ))
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div style={{ fontSize: 12.5, color: 'var(--color-text-muted)' }}>
                    尚未挂载外部 MCP Server。挂载后将自动转换为 LangChain StructuredTool 并接入多步 ReAct Agent。
                  </div>
                )}
              </div>

              <div className="mem-section" style={{ marginBottom: 0 }}>
                <div className="mem-section-title">
                  内置 Agent 工具集（{mcpData?.builtin_tools.length ?? 0} 个 · 同时作为 MCP Server 暴露）
                </div>
                <div className="mem-list">
                  {(mcpData?.builtin_tools || []).map((t) => (
                    <div key={t.name} className="mem-card">
                      <div className="mem-card-header" style={{ marginBottom: 4 }}>
                        <code style={{ fontWeight: 700, color: 'var(--color-accent)' }}>{t.name}</code>
                      </div>
                      <div style={{ fontSize: 12.5, color: 'var(--color-text-dim)' }}>
                        {t.description}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function ProfileView({
  profile,
  coreMemories,
  onSaveProfile,
}: {
  profile: UserProfileData
  coreMemories: MemoryDetail[]
  onSaveProfile: (updates: Record<string, unknown>) => Promise<void>
}) {
  const { identity, preferences, relationships, emotional_profile } = profile
  const [editing, setEditing] = useState(false)
  const [saving, setSaving] = useState(false)

  const [name, setName] = useState(String(identity.name ?? ''))
  const [age, setAge] = useState(identity.age != null ? String(identity.age) : '')
  const [location, setLocation] = useState(String(identity.location ?? ''))
  const [occupation, setOccupation] = useState(String(identity.occupation ?? ''))
  const [hobbies, setHobbies] = useState(
    Array.isArray(preferences.hobbies) ? preferences.hobbies.map(String).join('、') : ''
  )
  const [goals, setGoals] = useState(
    Array.isArray(preferences.goals) ? preferences.goals.map(String).join('、') : ''
  )
  const [dislikes, setDislikes] = useState(
    Array.isArray(preferences.dislikes) ? preferences.dislikes.map(String).join('、') : ''
  )

  const startEdit = () => {
    setName(String(identity.name ?? ''))
    setAge(identity.age != null ? String(identity.age) : '')
    setLocation(String(identity.location ?? ''))
    setOccupation(String(identity.occupation ?? ''))
    setHobbies(Array.isArray(preferences.hobbies) ? preferences.hobbies.map(String).join('、') : '')
    setGoals(Array.isArray(preferences.goals) ? preferences.goals.map(String).join('、') : '')
    setDislikes(
      Array.isArray(preferences.dislikes) ? preferences.dislikes.map(String).join('、') : ''
    )
    setEditing(true)
  }

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault()
    setSaving(true)
    try {
      const nextIdentity: Record<string, unknown> = {
        name: name.trim() || null,
        location: location.trim() || null,
        occupation: occupation.trim() || null,
      }
      if (age.trim() && /^\d+$/.test(age.trim())) {
        nextIdentity.age = Number(age.trim())
      }
      await onSaveProfile({
        identity: nextIdentity,
        preferences: {
          hobbies: splitTags(hobbies),
          goals: splitTags(goals),
          dislikes: splitTags(dislikes),
        },
      })
      setEditing(false)
    } finally {
      setSaving(false)
    }
  }

  const hasData = (obj: Record<string, unknown>) =>
    Object.values(obj).some(
      (v) => v !== null && v !== undefined && v !== '' && !(Array.isArray(v) && v.length === 0)
    )

  const isEmpty =
    !hasData(identity) &&
    !hasData(preferences) &&
    !hasData(relationships) &&
    !hasData(emotional_profile) &&
    coreMemories.length === 0

  if (editing) {
    const inputStyle = {
      width: '100%',
      padding: '7px 10px',
      borderRadius: 8,
      border: '1px solid var(--color-border)',
      background: 'var(--color-bg)',
      color: 'var(--color-text)',
      fontSize: 13,
    }
    return (
      <form onSubmit={handleSave} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div className="mem-section-title">编辑用户结构化档案</div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
          <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
            称呼 / 姓名
            <input style={inputStyle} value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
            年龄
            <input style={inputStyle} value={age} onChange={(e) => setAge(e.target.value)} />
          </label>
          <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
            城市 / 所在地
            <input
              style={inputStyle}
              value={location}
              onChange={(e) => setLocation(e.target.value)}
            />
          </label>
          <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
            职业 / 专业
            <input
              style={inputStyle}
              value={occupation}
              onChange={(e) => setOccupation(e.target.value)}
            />
          </label>
        </div>
        <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
          兴趣偏好（逗号或顿号分隔）
          <input style={inputStyle} value={hobbies} onChange={(e) => setHobbies(e.target.value)} />
        </label>
        <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
          长期目标（逗号或顿号分隔）
          <input style={inputStyle} value={goals} onChange={(e) => setGoals(e.target.value)} />
        </label>
        <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
          忌口 / 雷区（逗号或顿号分隔）
          <input style={inputStyle} value={dislikes} onChange={(e) => setDislikes(e.target.value)} />
        </label>
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            type="submit"
            disabled={saving}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '7px 14px',
              borderRadius: 8,
              background: 'var(--color-accent)',
              color: '#fff',
              fontSize: 12.5,
              fontWeight: 600,
            }}
          >
            <Save size={13} /> {saving ? '保存中...' : '保存档案'}
          </button>
          <button
            type="button"
            onClick={() => setEditing(false)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '7px 12px',
              borderRadius: 8,
              border: '1px solid var(--color-border)',
              fontSize: 12.5,
            }}
          >
            <X size={13} /> 取消
          </button>
        </div>
      </form>
    )
  }

  return (
    <div className="mem-profile">
      <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 10 }}>
        <button
          type="button"
          onClick={startEdit}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 5,
            padding: '5px 12px',
            borderRadius: 8,
            border: '1px solid var(--color-border)',
            fontSize: 12,
            fontWeight: 600,
            color: 'var(--color-accent)',
          }}
        >
          <Edit3 size={12} /> 编辑档案
        </button>
      </div>

      {isEmpty ? (
        <div className="mem-empty">
          暂无结构化档案信息，随着对话推进将自动抽取，也可点击右上角手动编辑
        </div>
      ) : (
        <>
          {hasData(identity) && (
            <div className="mem-section">
              <div className="mem-section-title">基本信息</div>
              <div className="mem-kv-grid">
                {Object.entries(identity).map(([k, v]) =>
                  v ? (
                    <div key={k} className="mem-kv-item">
                      <span className="mem-kv-key">{k}</span>
                      <span className="mem-kv-val">{String(v)}</span>
                    </div>
                  ) : null
                )}
              </div>
            </div>
          )}

          {hasData(preferences) && (
            <div className="mem-section">
              <div className="mem-section-title">偏好与目标</div>
              {Object.entries(preferences).map(([key, val]) => {
                if (!val || (Array.isArray(val) && val.length === 0)) return null
                const items = Array.isArray(val) ? val : [val]
                return (
                  <div key={key} className="mem-pref-row">
                    <span className="mem-pref-key">{key}</span>
                    <div className="mem-pref-tags">
                      {items.map((item, i) => (
                        <span key={i} className="mem-pref-tag">
                          {String(item)}
                        </span>
                      ))}
                    </div>
                  </div>
                )
              })}
            </div>
          )}

          {hasData(emotional_profile) && (
            <div className="mem-section">
              <div className="mem-section-title">状态特征</div>
              {Object.entries(emotional_profile).map(([k, v]) =>
                v ? (
                  <div key={k} className="mem-emo-row">
                    <span className="mem-emo-key">{k}</span>
                    <span className="mem-emo-val">
                      {Array.isArray(v) ? v.join('、') : String(v)}
                    </span>
                  </div>
                ) : null
              )}
            </div>
          )}

          {coreMemories.length > 0 && (
            <div className="mem-section">
              <div className="mem-section-title">核心记忆（永不自动遗忘）</div>
              <div className="mem-core-list">
                {coreMemories.map((m) => (
                  <div key={m.id} className="mem-core-card">
                    <span className="mem-core-emoji">{m.emotion_emoji}</span>
                    <span className="mem-core-content">{m.content}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}

const LAYER_BADGES: Record<string, { label: string; cls: string; num: number }> = {
  core: { label: '核心', cls: 'mem-layer--core', num: 1 },
  important: { label: '重要', cls: 'mem-layer--important', num: 2 },
  regular: { label: '常规', cls: 'mem-layer--regular', num: 3 },
}

function MemoryList({
  memories,
  onChangeLayer,
  onDelete,
}: {
  memories: (MemoryDetail & { layerName: 'core' | 'important' | 'regular' })[]
  onChangeLayer: (id: string, layer: number) => void
  onDelete: (id: string) => void
}) {
  if (memories.length === 0) {
    return <div className="mem-empty">暂无长期记忆</div>
  }

  return (
    <div className="mem-list">
      {memories.map((m) => {
        const temporalLabel = getTemporalLabel(m.temporal_data)
        const badge = LAYER_BADGES[m.layerName]
        return (
          <div key={m.id} className="mem-card">
            <div className="mem-card-header">
              <span className={`mem-layer-badge ${badge.cls}`}>{badge.label}</span>
              <span className="mem-card-emoji">{m.emotion_emoji}</span>
              <span className="mem-card-emotion">{EMOTION_LABELS[m.emotion] || m.emotion}</span>
              <span className="mem-card-category">
                {CATEGORY_LABELS[m.category] || m.category}
              </span>
              <span className="mem-card-time">{formatTime(m.created_at)}</span>
            </div>

            <div className="mem-card-content">{m.content}</div>

            {(temporalLabel || m.tags.length > 0) && (
              <div className="mem-card-tags">
                {temporalLabel && <span className="mem-tag mem-tag--time">{temporalLabel}</span>}
                {m.tags.map((t, i) => (
                  <span key={i} className="mem-tag">
                    {t}
                  </span>
                ))}
              </div>
            )}

            <div className="mem-card-meta">
              {m.is_consolidated && <span className="mem-meta-badge">已巩固</span>}
              <span className="mem-meta-count">召回 {m.access_count} 次</span>
              <span className="mem-meta-count">重要性 {(m.importance * 100).toFixed(0)}%</span>
              <select
                value={badge.num}
                onChange={(e) => onChangeLayer(m.id, Number(e.target.value))}
                style={{
                  marginLeft: 'auto',
                  fontSize: 11,
                  padding: '2px 6px',
                  borderRadius: 6,
                  border: '1px solid var(--color-border)',
                  background: 'var(--color-surface)',
                  color: 'var(--color-text)',
                }}
              >
                <option value={1}>核心层</option>
                <option value={2}>重要层</option>
                <option value={3}>常规层</option>
              </select>
              <button
                type="button"
                onClick={() => onDelete(m.id)}
                style={{ fontSize: 11, color: 'var(--color-danger)', padding: '2px 6px' }}
              >
                删除
              </button>
            </div>
          </div>
        )
      })}
    </div>
  )
}
