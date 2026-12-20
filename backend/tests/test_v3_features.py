"""MemGraph v3.0 feature tests: GraphRAG, Contradiction Evolution, Adaptive Cutoff, TokenBudget, MCP."""

import json
import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["MEMGRAPH_DISABLE_EXTERNAL_INFRA"] = "1"
os.environ["MEMGRAPH_DISABLE_EMBEDDING"] = "1"

from app.agent.token_budget import TokenBudgetManager, count_tokens  # noqa: E402
from app.infra.database import DatabaseManager  # noqa: E402
from app.mcp.client import MCPClientManager  # noqa: E402
from app.memory.knowledge_graph import KnowledgeGraphStore, extract_triples_rule_based  # noqa: E402
from app.memory.manager import MemoryCategory, MemoryManager  # noqa: E402


class TestKnowledgeGraphAndGraphRAG:
    def test_two_hop_bfs_and_graph_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(sqlite_path=os.path.join(tmp, "kg.db"), use_external=False)
            kg = KnowledgeGraphStore(db=db)

            added = kg.upsert_triples(
                user_id="u_kg",
                triples=[
                    {
                        "source": "用户",
                        "source_type": "user",
                        "relation": "好友是",
                        "target": "阿杰",
                        "target_type": "person",
                    },
                    {
                        "source": "阿杰",
                        "source_type": "person",
                        "relation": "就职于",
                        "target": "腾讯",
                        "target_type": "organization",
                    },
                    {
                        "source": "腾讯",
                        "source_type": "organization",
                        "relation": "位于",
                        "target": "深圳",
                        "target_type": "location",
                    },
                ],
                source_memory_id="mem_ajie",
            )
            assert added == 3

            # 2-hop query starting from "阿杰" should reach "腾讯" (1-hop) and "深圳" (2-hop)
            res = kg.search_graph_context("u_kg", "阿杰在哪家公司工作？", max_hops=2)
            assert "阿杰" in res["seed_entities"]
            targets = {t["target"] for t in res["triples"]}
            assert "腾讯" in targets
            assert "深圳" in targets
            assert "mem_ajie" in res["linked_memory_ids"]
            assert res["graph_context"]

            exported = kg.get_user_graph("u_kg")
            assert exported["stats"]["node_count"] == 4
            assert exported["stats"]["edge_count"] == 3

            # Superseding memory drops its edges cleanly
            kg.mark_memory_superseded("u_kg", "mem_ajie")
            after = kg.get_user_graph("u_kg")
            assert after["stats"]["edge_count"] == 0

            kg.delete_user_graph("u_kg")
            assert kg.get_user_graph("u_kg")["stats"]["node_count"] == 0

    def test_rule_based_triple_extraction_fallback(self):
        triples = extract_triples_rule_based("我住在南京，我喜欢拿铁咖啡")
        assert len(triples) >= 2
        relations = {t["relation"] for t in triples}
        assert "位于" in relations and "喜欢" in relations


class TestContradictionEvolutionAndCutoff:
    def test_supersede_deterministic_and_llm_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(sqlite_path=os.path.join(tmp, "evo.db"), use_external=False)
            mm = MemoryManager(db=db, use_external=False)

            old_mem = mm.add_memory("u_evo", "用户目前在南京工作，做后端开发", importance=0.8)

            # 1. Deterministic mutable-attribute SUPERSEDE (南京 -> 杭州)
            new_mem, action, superseded_id = mm.reconcile_and_store_memory(
                user_id="u_evo",
                content="用户搬到杭州工作，做 AI Agent 架构",
                category=MemoryCategory.FACT,
                importance=0.85,
            )
            assert action == "SUPERSEDE"
            assert superseded_id == old_mem.id
            assert "杭州" in new_mem.content

            active = mm.list_memories("u_evo")
            assert len(active) == 1
            assert active[0].id == new_mem.id

            superseded = mm.list_superseded_memories("u_evo")
            assert len(superseded) == 1
            assert superseded[0].id == old_mem.id
            assert superseded[0].superseded_by == new_mem.id

            # 2. LLM-judged UPDATE merge
            pet_mem = mm.add_memory("u_evo", "用户的猫叫布丁", importance=0.75)

            class FakeLLM:
                def invoke(self, _messages):
                    return SimpleNamespace(
                        content=json.dumps(
                            {
                                "action": "UPDATE",
                                "target_id": pet_mem.id,
                                "merged_content": "用户的猫叫布丁，是一只三岁的英短银渐层",
                            },
                            ensure_ascii=False,
                        )
                    )

            updated, act2, _ = mm.reconcile_and_store_memory(
                user_id="u_evo",
                content="布丁是一只三岁的英短银渐层猫",
                category=MemoryCategory.FACT,
                importance=0.78,
                llm_client=FakeLLM(),
            )
            assert act2 == "UPDATE"
            assert updated.id == pet_mem.id
            assert "英短银渐层" in updated.content

    def test_adaptive_cutoff_reduces_irrelevant_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(sqlite_path=os.path.join(tmp, "cut.db"), use_external=False)
            mm = MemoryManager(db=db, use_external=False)
            mm.add_memory("u_cut", "用户的猫叫布丁，是一只英短银渐层", importance=0.8)
            mm.add_memory("u_cut", "用户下周二要提交财务报销单", importance=0.5)
            mm.add_memory("u_cut", "用户正在准备英语六级听力考试", importance=0.5)
            mm.add_memory("u_cut", "用户计划年底去北海道滑雪旅游", importance=0.5)

            full = mm.search_memories_explained(
                "u_cut", "我的猫叫什么名字？", limit=4, mode="hybrid_rerank"
            )
            cut = mm.search_memories_explained(
                "u_cut", "我的猫叫什么名字？", limit=4, mode="hybrid_rerank_cutoff"
            )
            assert cut and "布丁" in cut[0][0].content
            assert len(cut) <= len(full)
            assert len(cut) <= 2


class TestTokenBudgetAndMCPClient:
    def test_token_budget_manager_trims_sections_and_history(self):
        mgr = TokenBudgetManager(
            total_input_budget=400,
            system_budget=40,
            profile_budget=30,
            working_memory_budget=30,
            graph_budget=30,
            rag_budget=40,
            tool_budget=30,
        )
        assert count_tokens("hello memgraph") >= 2

        history = [
            {"role": "user", "content": f"历史消息 {i} " + ("x" * 160)}
            for i in range(12)
        ]
        sections, trimmed_history, usage = mgr.trim_sections(
            persona="你是 MemGraph " + ("P" * 300),
            profile_context="档案：" + ("A" * 300),
            working_memory_text="工作记忆：" + ("W" * 300),
            graph_context="图谱：" + ("G" * 300),
            memory_context="记忆：" + ("M" * 300),
            tool_context="工具：" + ("T" * 300),
            history=history,
            current_user_message="今天有什么安排？",
        )
        assert count_tokens(sections["profile"]) <= 35
        assert count_tokens(sections["rag"]) <= 45
        assert 1 <= len(trimmed_history) < len(history)
        assert trimmed_history[-1]["content"] == history[-1]["content"]
        assert usage["total_budget"] == 400

    def test_mcp_client_registry_crud_and_server_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(sqlite_path=os.path.join(tmp, "mcp.db"), use_external=False)
            client = MCPClientManager(db=db)
            srv = client.register_server(
                name="local-docs",
                transport="streamable_http",
                endpoint="http://127.0.0.1:9999/mcp",
            )
            assert srv["name"] == "local-docs"
            assert len(client.list_servers()) == 1
            assert client.delete_server("local-docs") is True
            assert client.list_servers() == []

        import app.mcp.server as mcp_server

        assert mcp_server.mcp is not None
        assert callable(mcp_server.query_knowledge_graph)
        assert callable(mcp_server.get_memory_graph)

    def test_durable_checkpointer_fallback_and_async_interface(self):
        import inspect

        from app.agent.graph import TURN_EXTRACTION_PROMPT, create_durable_checkpointer

        rendered = TURN_EXTRACTION_PROMPT.format(
            current_wm="{}",
            user_msg="我在杭州工作",
            assistant_reply="记住了",
        )
        assert "我在杭州工作" in rendered

        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(sqlite_path=os.path.join(tmp, "cp.db"), use_external=False)
            saver, cm, backend = create_durable_checkpointer(db)
            assert backend == "memory"
            assert cm is None
            assert inspect.iscoroutinefunction(saver.aget_tuple)
            assert inspect.iscoroutinefunction(saver.aput)
            assert inspect.iscoroutinefunction(saver.aput_writes)
