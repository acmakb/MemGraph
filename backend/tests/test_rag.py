"""Hybrid RAG, deduplication, forgetting-curve pruning, and LangGraph HITL tests."""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["MEMGRAPH_DISABLE_EXTERNAL_INFRA"] = "1"
os.environ["MEMGRAPH_DISABLE_EMBEDDING"] = "1"

from app.agent.graph import MemoryGovernanceGraph  # noqa: E402
from app.infra.database import DatabaseManager  # noqa: E402
from app.memory.manager import EmotionType, MemoryCategory, MemoryManager  # noqa: E402


class TestHybridRAGAndLifecycle:
    def _make_mm(self, tmpdir: str) -> MemoryManager:
        db = DatabaseManager(sqlite_path=os.path.join(tmpdir, "rag.db"), use_external=False)
        return MemoryManager(db=db, use_external=False)

    def test_bm25_and_hybrid_rerank_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            mm = self._make_mm(tmp)
            mm.add_memory("u1", "用户在南京读计算机研究生", category=MemoryCategory.FACT, importance=0.85)
            mm.add_memory("u1", "用户每周三打羽毛球", category=MemoryCategory.EVENT, importance=0.6)

            hits = mm.search_memories_explained("u1", "我在哪个城市读研究生？", limit=3, mode="hybrid_rerank")
            assert hits
            assert "南京" in hits[0][0].content
            assert "final" in hits[0][1]
            assert "bm25" in hits[0][1]

    def test_exact_deduplication_boosts_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            mm = self._make_mm(tmp)
            m1 = mm.add_memory("u1", "用户熟练掌握 Python 和 FastAPI", importance=0.6)
            m2 = mm.add_memory("u1", "用户熟练掌握 Python 和 FastAPI", importance=0.6)
            assert m1.id == m2.id
            assert m2.access_count >= 1
            assert len(mm.list_memories("u1")) == 1

    def test_prune_removes_from_db_and_preserves_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            mm = self._make_mm(tmp)
            core = mm.add_memory("u1", "核心身份信息", importance=0.9)
            reg = mm.add_memory("u1", "很久以前的一条低价值记录", importance=0.12)

            # Age both memories by 500 days
            old_ts = time.time() - 500 * 86400
            p = mm.db.placeholder
            with mm.db.connection() as conn:
                conn.execute(
                    f"UPDATE memories SET created_at = {p}, last_accessed = {p} WHERE user_id = {p}",
                    (old_ts, old_ts, "u1"),
                )

            pruned = mm.prune_memories("u1", threshold=0.15)
            assert reg.id in pruned
            assert core.id not in pruned
            remaining_ids = [m.id for m in mm.list_memories("u1")]
            assert core.id in remaining_ids
            assert reg.id not in remaining_ids

    def test_langgraph_hitl_interrupt_and_resume_approve_reject(self):
        """Verify genuine LangGraph interrupt() pauses and Command(resume=...) commits or discards."""
        with tempfile.TemporaryDirectory() as tmp:
            mm = self._make_mm(tmp)
            gov = MemoryGovernanceGraph(memory_manager=mm)

            # 1. Approve flow
            rev1 = gov.submit_sensitive_candidate(
                user_id="u1",
                candidate_content="用户的手机号是 13800138000",
                reason="包含手机号码",
                sensitivity_type="phone",
                category=MemoryCategory.FACT,
                emotion=EmotionType.NEUTRAL,
                emotion_intensity=0.3,
                importance=0.8,
                temporal_data={},
            )
            assert len(mm.list_pending_reviews("u1")) == 1
            assert len(mm.list_memories("u1")) == 0  # NOT persisted before approval!

            res1 = gov.resolve_review(rev1["id"], decision="approve", edited_content="用户的联系电话尾号 8000")
            assert res1["ok"] is True
            assert res1["resumed_checkpoint"] is True
            assert res1["status"] == "approved"
            assert res1["stored_memory_id"] is not None
            assert len(mm.list_pending_reviews("u1")) == 0
            stored = mm.list_memories("u1")
            assert len(stored) == 1
            assert "尾号 8000" in stored[0].content

            # 2. Reject flow
            rev2 = gov.submit_sensitive_candidate(
                user_id="u1",
                candidate_content="银行卡号 6222021234567890123",
                reason="包含银行卡号",
                sensitivity_type="bank_card",
                category=MemoryCategory.FACT,
                emotion=EmotionType.NEUTRAL,
                emotion_intensity=0.3,
                importance=0.8,
                temporal_data={},
            )
            res2 = gov.resolve_review(rev2["id"], decision="reject")
            assert res2["status"] == "rejected"
            assert res2["stored_memory_id"] is None
            assert len(mm.list_memories("u1")) == 1  # unchanged

    def test_eval_benchmark_runs_cleanly(self):
        from app.evaluation.eval_memory import run_benchmark

        report = run_benchmark(k=5, with_embeddings=False)
        assert report["dataset_cases"] == 40
        assert len(report["ablation"]) >= 3
        bm25_row = next(r for r in report["ablation"] if r["mode"] == "bm25")
        assert bm25_row["hit@5"] >= 0.7
