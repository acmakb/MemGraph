"""MemGraph FastAPI endpoint & MCP integration tests."""

import os
import sys
import tempfile
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["MEMGRAPH_DISABLE_EXTERNAL_INFRA"] = "1"
os.environ["MEMGRAPH_DISABLE_EMBEDDING"] = "1"
os.environ.setdefault("DEEPSEEK_API_KEY", "sk-test-key-for-api-tests")


@pytest.fixture(scope="module")
def client():
    import server

    with tempfile.TemporaryDirectory() as tmp:
        server._app_state.clear()
        server._init_runtime_services(
            use_external=False,
            sqlite_path=os.path.join(tmp, "api_test.db"),
        )
        with TestClient(server.app) as test_client:
            yield test_client


class TestHealthAndObservability:
    def test_health_and_v1_mirror(self, client):
        r1 = client.get("/api/health")
        assert r1.status_code == 200
        body = r1.json()
        assert body["status"] == "ok"
        assert body["service"] == "MemGraph"
        assert "storage" in body and "database" in body["storage"]

        r2 = client.get("/api/v1/health")
        assert r2.status_code == 200

    def test_metrics_and_traces_and_logs(self, client):
        m = client.get("/api/metrics")
        assert m.status_code == 200
        assert "llm" in m.json() and "endpoints" in m.json()

        t = client.get("/api/traces")
        assert t.status_code == 200
        assert isinstance(t.json()["traces"], list)

        logs = client.get("/api/logs")
        assert logs.status_code == 200
        assert isinstance(logs.json()["logs"], list)


class TestConversationsAndUsers:
    def test_conversation_lifecycle(self, client):
        r = client.post("/api/users?user_id=test_api_u")
        assert r.status_code == 200

        c = client.post("/api/conversations/test_api_u")
        assert c.status_code == 200
        cid = c.json()["id"]

        rn = client.patch(f"/api/conversations/test_api_u/{cid}", json={"title": "RAG 优化"})
        assert rn.status_code == 200
        assert rn.json()["title"] == "RAG 优化"

        got = client.get(f"/api/conversations/test_api_u/{cid}")
        assert got.status_code == 200
        assert got.json()["title"] == "RAG 优化"

        d = client.delete(f"/api/conversations/test_api_u/{cid}")
        assert d.status_code == 200
        assert "current_id" in d.json()

        missing = client.get("/api/conversations/test_api_u/does-not-exist")
        assert missing.status_code == 404


class TestMemoryProfileTodoAndHITLAPI:
    def test_memory_search_layer_and_delete(self, client):
        import server

        mm = server._app_state["memory_manager"]
        mem = mm.add_memory("rag_u", "用户在上海实习，做大模型 Agent 开发", importance=0.75)

        sr = client.post(
            "/api/memory/rag_u/search",
            json={"query": "我在哪实习？", "mode": "hybrid_rerank", "limit": 5},
        )
        assert sr.status_code == 200
        assert len(sr.json()["results"]) >= 1
        assert "上海" in sr.json()["results"][0]["content"]

        upd = client.patch(f"/api/memory/rag_u/{mem.id}/layer?new_layer=1")
        assert upd.status_code == 200

        detail = client.get("/api/memory/rag_u/detail")
        assert detail.status_code == 200
        assert len(detail.json()["layers"]["core"]) >= 1

        del_r = client.delete(f"/api/memory/rag_u/{mem.id}")
        assert del_r.status_code == 200

    def test_hitl_review_endpoint(self, client):
        import server
        from app.memory.manager import EmotionType, MemoryCategory

        gov = server._app_state["governance"]
        rev = gov.submit_sensitive_candidate(
            user_id="hitl_u",
            candidate_content="用户手机号 13912345678",
            reason="包含手机号",
            sensitivity_type="phone",
            category=MemoryCategory.FACT,
            emotion=EmotionType.NEUTRAL,
            emotion_intensity=0.3,
            importance=0.8,
            temporal_data={},
        )
        lst = client.get("/api/memory/hitl_u/reviews")
        assert lst.status_code == 200
        assert len(lst.json()["reviews"]) == 1

        dec = client.post(
            f"/api/memory/reviews/{rev['id']}/decision",
            json={"decision": "approve"},
        )
        assert dec.status_code == 200
        assert dec.json()["status"] == "approved"
        assert dec.json()["stored_memory_id"] is not None

    def test_todos_and_profile_endpoints(self, client):
        t = client.post("/api/todos/todo_u", json={"content": "准备算法面试", "priority": "high"})
        assert t.status_code == 200
        tid = t.json()["id"]

        listed = client.get("/api/todos/todo_u")
        assert len(listed.json()["todos"]) == 1

        done = client.patch(f"/api/todos/todo_u/{tid}", json={"done": True})
        assert done.status_code == 200 and done.json()["done"] is True

        prof = client.put(
            "/api/profile/todo_u",
            json={"identity": {"name": "Tom", "location": "南京"}, "version": 999},
        )
        assert prof.status_code == 200
        assert prof.json()["profile"]["identity"]["name"] == "Tom"
        assert prof.json()["version"] == 2  # internal version field cannot be spoofed


class TestConfigValidationAndRateLimit:
    def test_prompt_and_model_endpoints(self, client):
        assert client.get("/api/config/model").status_code == 200
        assert client.get("/api/config/model-presets").status_code == 200
        p = client.put("/api/config/prompt", json={"prompt": "你是技术导师"})
        assert p.status_code == 200 and p.json()["is_custom"] is True
        reset = client.put("/api/config/prompt", json={"prompt": ""})
        assert reset.status_code == 200 and reset.json()["is_custom"] is False

    def test_chat_validation_and_rate_limit(self, client):
        assert client.post("/api/chat/u1", json={"message": ""}).status_code == 422
        assert client.post("/api/chat/u1", json={"message": "x" * 10001}).status_code == 422
        with patch("app.core.security.chat_limiter.is_allowed", return_value=False):
            r = client.post("/api/chat/u1", json={"message": "hello"})
            assert r.status_code == 429


class TestV3GraphMCPCheckpointsAndEvalAPI:
    def test_graph_mcp_history_checkpoints_and_eval(self, client):
        import server

        kg = server._app_state["knowledge_graph"]
        kg.upsert_triples(
            user_id="graph_u",
            triples=[
                {
                    "source": "用户",
                    "source_type": "user",
                    "relation": "就读于",
                    "target": "南京大学",
                    "target_type": "organization",
                }
            ],
        )

        g = client.get("/api/graph/graph_u")
        assert g.status_code == 200
        assert g.json()["stats"]["node_count"] == 2

        gq = client.post("/api/graph/graph_u/query", json={"query": "南京大学", "max_hops": 2})
        assert gq.status_code == 200
        assert len(gq.json()["triples"]) >= 1

        hist = client.get("/api/memory/graph_u/history")
        assert hist.status_code == 200
        assert isinstance(hist.json()["superseded"], list)

        tools_res = client.get("/api/mcp/tools?user_id=graph_u")
        assert tools_res.status_code == 200
        tool_names = [t["name"] for t in tools_res.json()["builtin_tools"]]
        assert "query_knowledge_graph" in tool_names

        reg = client.post(
            "/api/mcp/servers",
            json={
                "name": "demo_srv",
                "transport": "streamable_http",
                "endpoint": "http://127.0.0.1:9999/mcp",
                "enabled": False,
            },
        )
        assert reg.status_code == 200
        assert reg.json()["server"]["name"] == "demo_srv"

        rm = client.delete("/api/mcp/servers/demo_srv")
        assert rm.status_code == 200

        cp = client.get("/api/checkpoints/nonexistent_thread")
        assert cp.status_code == 200
        assert cp.json()["backend"] in ("memory", "postgres")

        ev = client.get("/api/eval/latest")
        assert ev.status_code == 200
        assert "available" in ev.json()

        health = client.get("/api/health").json()
        assert "checkpointer" in health["storage"]
