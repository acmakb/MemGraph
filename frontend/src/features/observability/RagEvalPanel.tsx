import type { EvalReportData } from '../../types'

const MODE_LABELS: Record<string, string> = {
  bm25: 'BM25 稀疏检索',
  vector: 'Qdrant 向量检索',
  hybrid_rrf: '3-Way GraphRAG RRF',
  hybrid_rerank: '3-Way RRF + Rerank',
  hybrid_rerank_cutoff: '3-Way GraphRAG + Adaptive Cutoff (v3.0)',
}

interface Props {
  evalReport: EvalReportData | null
}

export default function RagEvalPanel({ evalReport }: Props) {
  if (!evalReport) {
    return (
      <div className="obs-empty">
        暂无离线评测快照。运行{' '}
        <code>
          uv run --directory backend python -m app.evaluation.eval_memory --with-embeddings
          --llm-judge --save-latest
        </code>{' '}
        即可生成。
      </div>
    )
  }

  return (
    <div>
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
              <div className="obs-stat-hint">样本 {evalReport.llm_judge.evaluated_cases} 题</div>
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
              <div className="obs-stat-val">{evalReport.llm_judge.avg_context_items}</div>
              <div className="obs-stat-hint">较 Top-5 降低 Prompt 噪声</div>
            </div>
          </div>
        </div>
      )}

      <div className="obs-section">
        <div className="obs-section-title">
          检索消融实验对比（{evalReport.dataset_cases} 评测题 + {evalReport.distractor_count}{' '}
          干扰项 · Top-{evalReport.top_k}）
        </div>
        <div className="obs-eval-bars">
          {evalReport.ablation.map((row) => {
            const isBest = row.mode === 'hybrid_rerank_cutoff'
            const hit1Pct = Math.round(row['hit@1'] * 1000) / 10
            const mrrPct = Math.round(row.mrr * 1000) / 10
            const ndcgVal = row['ndcg@5'] ?? row.mrr
            const ndcgPct = Math.round(ndcgVal * 1000) / 10
            return (
              <div key={row.mode} className={`obs-eval-row ${isBest ? 'obs-eval-row--best' : ''}`}>
                <div className="obs-eval-head">
                  <strong>{MODE_LABELS[row.mode] || row.mode}</strong>
                  <span style={{ color: 'var(--color-text-muted)', fontSize: 11.5 }}>
                    平均召回 {row.avg_returned ?? evalReport.top_k} 条 · 延迟 {row.avg_latency_ms}ms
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
    </div>
  )
}
