# MemGraph Long-Term Memory RAG Evaluation Report

- **Dataset**: `40` eval cases + `10` distractors
- **Embeddings Enabled**: `True`
- **Top-K**: `5`

## Retrieval Ablation Study

| Mode | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Avg Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 67.50% | 75.00% | 80.00% | 80.00% | 0.7196 | 0.7395 | 20.24 | 19.20 |
| `vector` | 90.00% | 95.00% | 100.00% | 100.00% | 0.9321 | 0.9487 | 251.44 | 335.61 |
| `hybrid_rrf` | 90.00% | 97.50% | 97.50% | 97.50% | 0.9333 | 0.9440 | 237.80 | 324.74 |
| `hybrid_rerank` | 95.00% | 97.50% | 97.50% | 97.50% | 0.9625 | 0.9658 | 246.86 | 266.97 |

## End-to-End Generation Quality (LLM-as-a-Judge / RAGAS-style)

- **Evaluated Sample**: `10` cases
- **Context Precision**: `45.00%`
- **Context Recall**: `92.00%`
- **Faithfulness**: `99.00%`
