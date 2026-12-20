import { useCallback, useEffect, useState } from 'react'
import { api } from '../api'
import { useStore } from '../store'
import type {
  AgentTrace,
  EvalReportData,
  HealthResponse,
  LogEntry,
  MetricsSnapshot,
} from '../types'
import './ObservabilityModal.css'

interface Props {
  onClose: () => void
}

type ObsTab = 'traces' | 'metrics' | 'eval' | 'logs'

const MODE_LABELS: Record<string, string> = {
  bm25: 'BM25 稀疏检索',
  vector: 'Qdrant 向量检索',
  hybrid_rrf: '3-Way GraphRAG RRF',
  hybrid_rerank: '3-Way RRF + Rerank',
  hybrid_rerank_cutoff: '3-Way GraphRAG + Adaptive Cutoff (v3.0)',
}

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
                      <span style={{ marginLeft: 'auto', fontSize: 11, color: 'var(--color-text-muted)' }}>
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

          {!loading && tab === 'eval' && (
            <div>
              {!evalReport ? (
                <div className="obs-empty">
                  暂无离线评测快照。运行{' '}
                  <code>uv run python backend/eval_memory.py --with-embeddings --llm-judge --save-latest</code>{' '}
                  即可生成。
                </div>
              ) : (
                <>
                  {evalReport.llm_judge && (
                    <div className="obs-section">
                      <div className="obs-section-title">
                        端到端生成质量（LLM-as-a-Judge · {evalReport.llm_judge.mode}）
                      </div>
                      <div className="obs-stat-grid">
                        <div className="obs-stat-card">
                          <div className="obs-stat-label">Context Precision</div>
                          <div className="obs-stat-val">
                            {(evalReport.llm_judge.context_precision * 100).toFixed(1)}%
                          </div>
                          <div className="obs-stat-hint">Adaptive Score Cutoff 过滤噪声</div>
                        </div>
                        <div className="obs-stat-card">
                          <div className="obs-stat-label">Context Recall</div>
                          <div className="obs-stat-val">
                            {(evalReport.llm_judge.context_recall * 100).toFixed(1)}%
                          </div>
                          <div className="obs-stat-hint">
                            样本 {evalReport.llm_judge.evaluated_cases} 题
                          </div>
                        </div>
                        <div className="obs-stat-card">
                          <div className="obs-stat-label">Faithfulness</div>
                          <div className="obs-stat-val">
                            {(evalReport.llm_judge.faithfulness * 100).toFixed(1)}%
                          </div>
                          <div className="obs-stat-hint">零幻觉忠实度</div>
                        </div>
                        <div className="obs-stat-card">
                          <div className="obs-stat-label">平均注入记忆条数</div>
                          <div className="obs-stat-val">
                            {evalReport.llm_judge.avg_context_items}
                          </div>
                          <div className="obs-stat-hint">较 Top-5 降低 Prompt 噪声</div>
                        </div>
                      </div>
                    </div>
                  )}

                  <div className="obs-section">
                    <div className="obs-section-title">
                      检索消融实验对比（{evalReport.dataset_cases} 评测题 +{' '}
                      {evalReport.distractor_count} 干扰项 · Top-{evalReport.top_k}）
                    </div>
                    <div className="obs-eval-bars">
                      {evalReport.ablation.map((row) => {
                        const isBest = row.mode === 'hybrid_rerank_cutoff'
                        const hit1Pct = Math.round(row['hit@1'] * 1000) / 10
                        const mrrPct = Math.round(row.mrr * 1000) / 10
                        const ndcgVal = row['ndcg@5'] ?? row.mrr
                        const ndcgPct = Math.round(ndcgVal * 1000) / 10
                        return (
                          <div
                            key={row.mode}
                            className={`obs-eval-row ${isBest ? 'obs-eval-row--best' : ''}`}
                          >
                            <div className="obs-eval-head">
                              <strong>{MODE_LABELS[row.mode] || row.mode}</strong>
                              <span style={{ color: 'var(--color-text-muted)', fontSize: 11.5 }}>
                                平均召回 {row.avg_returned ?? evalReport.top_k} 条 · 延迟{' '}
                                {row.avg_latency_ms}ms
                              </span>
                            </div>
                            <div className="obs-bar-grid">
                              <div className="obs-bar-item">
                                <span>Hit@1</span>
                                <div className="obs-bar-track">
                                  <div
                                    className="obs-bar-fill obs-bar-fill--hit"
                                    style={{ width: `${hit1Pct}%` }}
                                  />
                                </div>
                                <b>{hit1Pct.toFixed(1)}%</b>
                              </div>
                              <div className="obs-bar-item">
                                <span>MRR</span>
                                <div className="obs-bar-track">
                                  <div
                                    className="obs-bar-fill obs-bar-fill--mrr"
                                    style={{ width: `${mrrPct}%` }}
                                  />
                                </div>
                                <b>{row.mrr.toFixed(4)}</b>
                              </div>
                              <div className="obs-bar-item">
                                <span>NDCG@5</span>
                                <div className="obs-bar-track">
                                  <div
                                    className="obs-bar-fill obs-bar-fill--ndcg"
                                    style={{ width: `${ndcgPct}%` }}
                                  />
                                </div>
                                <b>{ndcgVal.toFixed(4)}</b>
                              </div>
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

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
