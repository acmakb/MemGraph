# MemGraph v3.0 GraphRAG & Hybrid Memory Evaluation Report

- **Dataset**: `40` eval cases + `10` distractors
- **Embeddings Enabled**: `True`
- **Top-K**: `5`

## Retrieval Ablation Study (BM25 vs Vector vs 3-Way GraphRAG RRF vs Adaptive Cutoff)

| Mode | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | Avg Items | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 67.50% | 75.00% | 80.00% | 80.00% | 0.7196 | 0.7395 | 2.75 | 31.35 |
| `vector` | 90.00% | 95.00% | 100.00% | 100.00% | 0.9321 | 0.9487 | 5.00 | 266.11 |
| `hybrid_rrf` | 90.00% | 97.50% | 97.50% | 97.50% | 0.9333 | 0.9440 | 5.00 | 270.01 |
| `hybrid_rerank` | 95.00% | 97.50% | 97.50% | 97.50% | 0.9625 | 0.9658 | 5.00 | 265.03 |
| `hybrid_rerank_cutoff` | 95.00% | 97.50% | 97.50% | 97.50% | 0.9625 | 0.9658 | 1.30 | 271.33 |

## End-to-End Generation Quality (`hybrid_rerank_cutoff` · LLM-as-a-Judge)

- **Evaluated Sample**: `10` cases (avg `1.1` memories injected/query)
- **Context Precision**: `85.00%`
- **Context Recall**: `90.00%`
- **Faithfulness**: `100.00%`
