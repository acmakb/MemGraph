"""MemGraph Long-Term Memory RAG Evaluation & Ablation Benchmark.

Run offline BM25 / Hybrid benchmark:
    python backend/eval_memory.py --k 5

Run full ablation with live Embedding + Qdrant (requires API key in .env):
    python backend/eval_memory.py --k 5 --with-embeddings --markdown docs/eval_report.md

Run RAGAS-style LLM-as-a-Judge (Context Precision / Recall / Faithfulness):
    python backend/eval_memory.py --k 5 --with-embeddings --llm-judge --judge-sample 10
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))
load_dotenv(BACKEND_DIR.parent / ".env")


def load_dataset(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_ndcg_at_k(relevances: List[int], k: int) -> float:
    dcg = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel:
            dcg += rel / math.log2(idx + 1)
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(ideal, start=1) if rel)
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_mode(
    manager,
    user_id: str,
    cases: List[Dict[str, Any]],
    mode: str,
    k: int,
) -> Dict[str, Any]:
    hit1 = 0
    hit3 = 0
    hitk = 0
    mrr_sum = 0.0
    recall_sum = 0.0
    ndcg_sum = 0.0
    latencies: List[float] = []
    details: List[Dict[str, Any]] = []

    for case in cases:
        t0 = time.perf_counter()
        results = manager.search_memories(
            user_id=user_id,
            query=case["query"],
            limit=k,
            mode=mode,
            update_access_stats=False,
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        expected = case["expected_terms"]
        first_hit_rank = 0
        matched_terms = set()
        relevances: List[int] = []

        for idx, mem in enumerate(results, start=1):
            content = mem.content
            is_match = all(term.lower() in content.lower() for term in expected)
            relevances.append(1 if is_match else 0)
            if is_match and first_hit_rank == 0:
                first_hit_rank = idx
            for term in expected:
                if term.lower() in content.lower():
                    matched_terms.add(term)

        if first_hit_rank == 1:
            hit1 += 1
        if 0 < first_hit_rank <= 3:
            hit3 += 1
        if first_hit_rank > 0:
            hitk += 1
            mrr_sum += 1.0 / first_hit_rank

        recall = len(matched_terms) / max(len(expected), 1)
        recall_sum += recall
        ndcg = compute_ndcg_at_k(relevances, k) if first_hit_rank > 0 else 0.0
        ndcg_sum += ndcg

        details.append(
            {
                "id": case["id"],
                "type": case.get("type", "exact"),
                "query": case["query"],
                "expected_terms": expected,
                "hit": first_hit_rank > 0,
                "rank": first_hit_rank or None,
                "recall": round(recall, 3),
                "latency_ms": round(lat_ms, 2),
                "top_results": [m.content for m in results[:3]],
            }
        )

    n = max(len(cases), 1)
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
    return {
        "mode": mode,
        "case_count": len(cases),
        "hit@1": round(hit1 / n, 4),
        "hit@3": round(hit3 / n, 4),
        f"hit@{k}": round(hitk / n, 4),
        f"recall@{k}": round(recall_sum / n, 4),
        "mrr": round(mrr_sum / n, 4),
        f"ndcg@{k}": round(ndcg_sum / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "p95_latency_ms": round(sorted_lat[p95_idx] if sorted_lat else 0.0, 2),
        "details": details,
    }


def run_llm_judge(
    manager,
    user_id: str,
    cases: List[Dict[str, Any]],
    k: int,
    sample_size: int = 10,
) -> Dict[str, Any]:
    """RAGAS-style LLM-as-a-Judge evaluating Context Precision, Context Recall & Faithfulness."""
    from langchain_core.messages import HumanMessage
    from llm_config import get_llm_client

    llm = get_llm_client(temperature=0.0, use_thinking=False, timeout=25.0)
    subset = cases[: max(1, min(sample_size, len(cases)))]
    precisions: List[float] = []
    recalls: List[float] = []
    faithfulness_scores: List[float] = []

    for case in subset:
        retrieved = manager.search_memories(
            user_id=user_id,
            query=case["query"],
            limit=k,
            mode="hybrid_rerank",
            update_access_stats=False,
        )
        context_text = "\n".join(f"- {m.content}" for m in retrieved) or "（无召回记忆）"
        gen_prompt = (
            f"仅根据以下召回记忆回答用户问题，严禁编造未提及信息：\n{context_text}\n\n"
            f"用户问题：{case['query']}\n简短回答："
        )
        answer = str(llm.invoke([HumanMessage(content=gen_prompt)]).content).strip()

        judge_prompt = f"""你是严格的 RAG 评测裁判。根据以下信息打分（均在 0.0 到 1.0 之间），严格输出 JSON：
- context_precision: 召回记忆中与问题相关内容的占比及靠前程度
- context_recall: 召回记忆是否完整覆盖了标准事实
- faithfulness: 生成回答是否完全忠实于召回记忆、无幻觉

问题：{case['query']}
标准事实：{case['memory']}
召回记忆：
{context_text}
生成回答：{answer}

严格输出 JSON：{{"context_precision": 0.9, "context_recall": 1.0, "faithfulness": 1.0}}"""
        raw = str(llm.invoke([HumanMessage(content=judge_prompt)]).content).strip()
        if "```json" in raw:
            raw = raw.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in raw:
            raw = raw.split("```", 1)[1].split("```", 1)[0].strip()
        try:
            scores = json.loads(raw)
            precisions.append(float(scores.get("context_precision", 0.0)))
            recalls.append(float(scores.get("context_recall", 0.0)))
            faithfulness_scores.append(float(scores.get("faithfulness", 0.0)))
        except Exception:
            continue

    cnt = max(len(faithfulness_scores), 1)
    return {
        "evaluated_cases": len(faithfulness_scores),
        "context_precision": round(sum(precisions) / cnt, 4),
        "context_recall": round(sum(recalls) / cnt, 4),
        "faithfulness": round(sum(faithfulness_scores) / cnt, 4),
    }


def render_markdown_report(report: Dict[str, Any], k: int) -> str:
    lines = [
        "# MemGraph Long-Term Memory RAG Evaluation Report",
        "",
        f"- **Dataset**: `{report['dataset_cases']}` eval cases + `{report['distractor_count']}` distractors",
        f"- **Embeddings Enabled**: `{report['embeddings_enabled']}`",
        f"- **Top-K**: `{k}`",
        "",
        "## Retrieval Ablation Study",
        "",
        f"| Mode | Hit@1 | Hit@3 | Hit@{k} | Recall@{k} | MRR | NDCG@{k} | Avg Latency (ms) | P95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in report["ablation"]:
        lines.append(
            f"| `{m['mode']}` | {m['hit@1']:.2%} | {m['hit@3']:.2%} | {m[f'hit@{k}']:.2%} | "
            f"{m[f'recall@{k}']:.2%} | {m['mrr']:.4f} | {m[f'ndcg@{k}']:.4f} | "
            f"{m['avg_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |"
        )

    if report.get("llm_judge"):
        j = report["llm_judge"]
        lines.extend(
            [
                "",
                "## End-to-End Generation Quality (LLM-as-a-Judge / RAGAS-style)",
                "",
                f"- **Evaluated Sample**: `{j['evaluated_cases']}` cases",
                f"- **Context Precision**: `{j['context_precision']:.2%}`",
                f"- **Context Recall**: `{j['context_recall']:.2%}`",
                f"- **Faithfulness**: `{j['faithfulness']:.2%}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    k: int = 5,
    with_embeddings: bool = False,
    llm_judge: bool = False,
    judge_sample: int = 10,
    dataset_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if not with_embeddings:
        os.environ["MEMGRAPH_DISABLE_EMBEDDING"] = "1"
    else:
        os.environ.pop("MEMGRAPH_DISABLE_EMBEDDING", None)
        os.environ.pop("MEMGRAPH_DISABLE_EXTERNAL_INFRA", None)

    from database import DatabaseManager
    from memory_manager import EmbeddingService, EmotionType, MemoryCategory, MemoryManager
    from vector_store import QdrantMemoryVectorStore

    data = load_dataset(dataset_path or (BACKEND_DIR / "eval_dataset.json"))
    cases = data["cases"]
    distractors = data.get("distractors", [])

    with tempfile.TemporaryDirectory() as tmpdir:
        db = DatabaseManager(sqlite_path=os.path.join(tmpdir, "eval.db"), use_external=False)
        emb = EmbeddingService(disable=(not with_embeddings))
        # Use local vector fallback inside isolated temp DB so eval never pollutes production Qdrant
        vs = QdrantMemoryVectorStore(url="")
        manager = MemoryManager(db=db, vector_store=vs, embedding_service=emb)
        user_id = "benchmark_user"

        for d in distractors:
            manager.add_memory(
                user_id=user_id,
                content=d["content"],
                category=MemoryCategory.from_string(d.get("category", "fact")),
                emotion=EmotionType.from_string(d.get("emotion", "neutral")),
                importance=float(d.get("importance", 0.35)),
            )

        for c in cases:
            manager.add_memory(
                user_id=user_id,
                content=c["memory"],
                category=MemoryCategory.from_string(c.get("category", "fact")),
                emotion=EmotionType.from_string(c.get("emotion", "neutral")),
                importance=float(c.get("importance", 0.75)),
            )

        modes = ["bm25", "vector", "hybrid_rrf", "hybrid_rerank"] if emb.enabled else ["bm25", "hybrid_rrf", "hybrid_rerank"]
        ablation = [evaluate_mode(manager, user_id, cases, mode, k) for mode in modes]

        judge_res = None
        if llm_judge:
            judge_res = run_llm_judge(manager, user_id, cases, k, sample_size=judge_sample)

        db.close()

    return {
        "dataset_cases": len(cases),
        "distractor_count": len(distractors),
        "embeddings_enabled": emb.enabled,
        "top_k": k,
        "ablation": [
            {key: val for key, val in row.items() if key != "details"}
            for row in ablation
        ],
        "llm_judge": judge_res,
        "details_by_mode": {row["mode"]: row["details"] for row in ablation},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MemGraph Hybrid RAG Evaluation Suite")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--with-embeddings", action="store_true", help="Enable live Embedding API for dense+hybrid ablation")
    parser.add_argument("--llm-judge", action="store_true", help="Run LLM-as-a-Judge (Context Precision/Recall/Faithfulness)")
    parser.add_argument("--judge-sample", type=int, default=10)
    parser.add_argument("--json", action="store_true", help="Print JSON output only")
    parser.add_argument("--markdown", type=str, default="", help="Write Markdown report to file")
    args = parser.parse_args()

    report = run_benchmark(
        k=args.k,
        with_embeddings=args.with_embeddings,
        llm_judge=args.llm_judge,
        judge_sample=args.judge_sample,
    )

    if args.markdown:
        out_path = Path(args.markdown)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_markdown_report(report, args.k), encoding="utf-8")
        if not args.json:
            print(f"Markdown report saved to: {out_path}")

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    print(render_markdown_report(report, args.k))


if __name__ == "__main__":
    main()
