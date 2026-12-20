import { useCallback, useEffect, useState } from 'react'
import { api } from '../../services/api'
import { useStore } from '../../store'
import RagEvalPanel from './RagEvalPanel'
import type {
  AgentTrace,
  EvalReportData,
  HealthResponse,
  LogEntry,
  MetricsSnapshot,
} from '../../types'
import './ObservabilityModal.css'

interface Props {
  onClose: () => void
}

type ObsTab = 'traces' | 'metrics' | 'eval' | 'logs'

export default function ObservabilityModal({ onClose }: Props) {
  const userId = useStore((s) => s.userId)
  const [tab, setTab] = useState<ObsTab>('traces')
  const [traces, setTraces] = useState<AgentTrace[]>([])
  const [metrics, setMetrics] = useState<MetricsSnapshot | null>(null)
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [evalReport, setEvalReport] = useState<EvalReportData | null>(null)
  const [logs, setLogs] = useState<LogEntry[]>([])
  const [loading, setLoading] = useState(true)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const [traceRes, healthRes, metricsRes, evalRes, logsRes] = await Promise.allSettled([
        api.getTraces(userId, 30),
        api.getHealth(),
        api.getMetrics(),
        api.getLatestEvalReport(),
        api.getLogs(200),
      ])
      if (traceRes.status === 'fulfilled') setTraces(traceRes.value.traces || [])
      if (healthRes.status === 'fulfilled') setHealth(healthRes.value)
      if (metricsRes.status === 'fulfilled') setMetrics(metricsRes.value)
      if (evalRes.status === 'fulfilled' && evalRes.value.available) {
        setEvalReport(evalRes.value.report)
      }
      if (logsRes.status === 'fulfilled') setLogs(logsRes.value.logs || [])
    } finally {
      setLoading(false)
    }
  }, [userId])

  useEffect(() => {
    refresh()
  }, [refresh])

  return (
    <div className="obs-overlay" onClick={onClose}>
      <div className="obs-modal" onClick={(e) => e.stopPropagation()}>
        <div className="obs-header">
          <div>
            <div className="obs-title">LLMOps 链路追踪与 RAG 评测看板</div>
            <div className="obs-sub">
              Agent Node Latency · TTFT · Token Usage · GraphRAG Ablation · Checkpointer Health
            </div>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="obs-btn" onClick={refresh}>
              刷新
            </button>
            <button type="button" className="obs-btn" onClick={onClose}>
              ✕
            </button>
          </div>
        </div>

        <div className="obs-tabs">
          <button
            className={`obs-tab ${tab === 'traces' ? 'obs-tab--active' : ''}`}
            onClick={() => setTab('traces')}
          >
            Agent Traces ({traces.length})
          </button>
          <button
            className={`obs-tab ${tab === 'metrics' ? 'obs-tab--active' : ''}`}
            onClick={() => setTab('metrics')}
          >
            Metrics & 基础设施
          </button>
          <button
            className={`obs-tab ${tab === 'eval' ? 'obs-tab--active' : ''}`}
            onClick={() => setTab('eval')}
          >
            RAG 消融评测
          </button>
          <button
            className={`obs-tab ${tab === 'logs' ? 'obs-tab--active' : ''}`}
            onClick={() => setTab('logs')}
          >
            服务日志 ({logs.length})
          </button>
        </div>

        <div className="obs-body">
          {loading && <div className="obs-empty">加载监控数据中...</div>}

          {!loading && tab === 'traces' && (
            <div className="obs-trace-list">
              {traces.length === 0 ? (
                <div className="obs-empty">暂无对话链路记录，发送一条消息即可查看 Trace</div>
              ) : (
                traces.map((tr) => (
                  <div key={tr.trace_id} className="obs-trace-card">
                    <div className="obs-trace-top">
                      <code>{tr.trace_id}</code>
                      <span className={`obs-status obs-status--${tr.status}`}>{tr.status}</span>
                      <span className="obs-chip">{tr.intent}</span>
                      <span className="obs-chip">{tr.model}</span>
                      <span
                        style={{ marginLeft: 'auto', fontSize: 11, color: 'var(--color-text-muted)' }}
                      >
                        {new Date(tr.created_at * 1000).toLocaleString()}
                      </span>
                    </div>
                    <div className="obs-trace-metrics">
                      <span>总耗时: <b>{tr.total_ms}ms</b></span>
                      <span>TTFT: <b>{tr.ttft_ms}ms</b></span>
                      <span>意图: {tr.intent_ms}ms</span>
                      <span>RAG检索: {tr.retrieval_ms}ms ({tr.retrieved_count}条)</span>
                      <span>工具: {tr.tool_ms}ms ({tr.tool_calls.length}次)</span>
                      <span>生成: {tr.generation_ms}ms</span>
                      <span>
                        Tokens: <b>{tr.total_tokens}</b> ({tr.prompt_tokens}/{tr.completion_tokens})
                      </span>
                    </div>
                  </div>
                ))
              )}
            </div>
          )}

          {!loading && tab === 'metrics' && (
            <div className="obs-metrics-wrap">
              {health?.storage && (
                <div className="obs-section">
                  <div className="obs-section-title">基础设施连接状态</div>
                  <div className="obs-stat-grid">
                    <div className="obs-stat-card">
                      <div className="obs-stat-label">关系数据库</div>
                      <div className="obs-stat-val">
                        {health.storage.database?.driver?.toUpperCase() || 'SQLITE'}
                      </div>
                      <div className="obs-stat-hint">
                        {health.storage.database?.healthy ? 'Healthy' : 'Degraded'}
                      </div>
                    </div>
                    <div className="obs-stat-card">
                      <div className="obs-stat-label">LangGraph Checkpointer</div>
                      <div className="obs-stat-val">
                        {(health.storage.checkpointer || metrics?.checkpointer || 'memory').toUpperCase()}
                      </div>
                      <div className="obs-stat-hint">
                        {health.storage.checkpointer === 'postgres'
                          ? 'Durable PostgresSaver'
                          : 'In-Memory Fallback'}
                      </div>
                    </div>
                    <div className="obs-stat-card">
                      <div className="obs-stat-label">Qdrant 向量库</div>
                      <div className="obs-stat-val">
                        {health.storage.vector?.enabled ? 'Connected' : 'Local Fallback'}
                      </div>
                      <div className="obs-stat-hint">{health.storage.vector?.collection || '-'}</div>
                    </div>
                    <div className="obs-stat-card">
                      <div className="obs-stat-label">Redis 缓存</div>
                      <div className="obs-stat-val">
                        {health.storage.redis_cache?.enabled ? 'Connected' : 'Disabled'}
                      </div>
                      <div className="obs-stat-hint">
                        命中率 {((metrics?.redis_cache?.hit_rate || 0) * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="obs-stat-card">
                      <div className="obs-stat-label">LangSmith Trace</div>
                      <div className="obs-stat-val">
                        {health.observability?.langsmith?.enabled ? 'Active' : 'Local Only'}
                      </div>
                      <div className="obs-stat-hint">
                        {health.observability?.langsmith?.project || '-'}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {metrics && (
                <>
                  <div className="obs-section">
                    <div className="obs-section-title">LLM 调用统计</div>
                    <div className="obs-stat-grid">
                      <div className="obs-stat-card">
                        <div className="obs-stat-label">总调用次数</div>
                        <div className="obs-stat-val">{metrics.llm.calls_total}</div>
                        <div className="obs-stat-hint">错误 {metrics.llm.errors_total}</div>
                      </div>
                      <div className="obs-stat-card">
                        <div className="obs-stat-label">平均 TTFT</div>
                        <div className="obs-stat-val">{metrics.llm.avg_ttft_ms}ms</div>
                        <div className="obs-stat-hint">平均总耗时 {metrics.llm.avg_duration_ms}ms</div>
                      </div>
                      <div className="obs-stat-card">
                        <div className="obs-stat-label">累计 Token</div>
                        <div className="obs-stat-val">{metrics.llm.total_tokens}</div>
                        <div className="obs-stat-hint">
                          In {metrics.llm.prompt_tokens} / Out {metrics.llm.completion_tokens}
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="obs-section">
                    <div className="obs-section-title">API 端点指标</div>
                    <table className="obs-table">
                      <thead>
                        <tr>
                          <th>Endpoint</th>
                          <th>请求数</th>
                          <th>错误率</th>
                          <th>平均延迟</th>
                        </tr>
                      </thead>
                      <tbody>
                        {metrics.endpoints.map((ep) => (
                          <tr key={ep.path}>
                            <td><code>{ep.path}</code></td>
                            <td>{ep.requests_total}</td>
                            <td>{(ep.error_rate * 100).toFixed(1)}%</td>
                            <td>{ep.avg_duration_ms}ms</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          )}

          {!loading && tab === 'eval' && <RagEvalPanel evalReport={evalReport} />}

          {!loading && tab === 'logs' && (
            <div className="obs-log-box">
              {logs.length === 0 ? (
                <div className="obs-empty">暂无日志（如已开启管理员密钥，请先验证管理员密钥）</div>
              ) : (
                logs.map((log, i) => (
                  <div key={i} className="obs-log-line">
                    <span className="obs-log-idx">{i + 1}</span>
                    <span className={`obs-log-lvl obs-log-lvl--${log.level}`}>{log.level}</span>
                    <span>{log.message}</span>
                  </div>
                ))
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
