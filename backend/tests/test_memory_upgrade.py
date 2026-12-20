"""Storage, UserProfile, TemporalMetadata, TodoStore, and MemoryLayer tests."""

import os
import sys
import tempfile
import time
from datetime import datetime, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["MEMGRAPH_DISABLE_EXTERNAL_INFRA"] = "1"

from app.infra.database import DatabaseManager  # noqa: E402
from app.memory.layers import MemoryLayer  # noqa: E402
from app.memory.temporal import TemporalExtractor  # noqa: E402
from app.memory.user_profile import ProfileManager, UserProfile  # noqa: E402
from app.memory.working_memory import WorkingMemoryStore  # noqa: E402
from app.repositories.conversation import ConversationStore  # noqa: E402
from app.repositories.todo import TodoStore  # noqa: E402


class TestNormalizedStorageRepositories:
    def test_conversations_and_messages_crud(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(sqlite_path=os.path.join(tmp, "test.db"), use_external=False)
            store = ConversationStore(db=db)
            convs, cid = store.ensure_conversation("alice")
            assert len(convs) == 1

            cid2 = store.append_turn("alice", cid, "你好", "你好，请问有什么可以帮你？", trace_id="tr_1")
            assert cid2 == cid
            detail = store.get_conversation("alice", cid)
            assert detail is not None
            assert len(detail["messages"]) == 2
            assert detail["messages"][1]["trace_id"] == "tr_1"

            assert store.rename_conversation("alice", cid, "技术讨论") is True
            assert store.get_conversation("alice", cid)["title"] == "技术讨论"

            next_id = store.delete_conversation("alice", cid)
            assert next_id is not None and next_id != cid

    def test_todo_store_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(sqlite_path=os.path.join(tmp, "test.db"), use_external=False)
            todos = TodoStore(db=db)
            created = todos.create_todo("alice", "完成 MemGraph 架构图", priority="high", due_date="周五")
            assert created["status"] == "open"
            assert len(todos.list_todos("alice", status="open")) == 1

            updated = todos.update_status("alice", created["id"], done=True)
            assert updated is not None and updated["done"] is True
            assert len(todos.list_todos("alice", status="open")) == 0
            assert todos.delete_todo("alice", created["id"]) is True

    def test_profile_whitelisted_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(sqlite_path=os.path.join(tmp, "test.db"), use_external=False)
            pm = ProfileManager(db=db)
            profile, updated = pm.update_sections(
                "alice",
                {
                    "identity": {"name": "Alice", "location": "南京"},
                    "preferences.hobbies": ["编程", "羽毛球"],
                    "user_id": "HACKED_SHOULD_IGNORE",
                },
            )
            assert "identity" in updated
            assert "preferences.hobbies" in updated
            assert profile.user_id == "alice"
            loaded = pm.get_profile("alice")
            assert loaded is not None
            assert loaded.identity["name"] == "Alice"
            assert "南京" in loaded.to_prompt_context()

    def test_working_memory_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(sqlite_path=os.path.join(tmp, "test.db"), use_external=False)
            wm = WorkingMemoryStore(db=db)
            wm.save("alice", "准备 AI 应用开发面试", ["RAG 评估", "LangGraph HITL"], "hopeful")
            prompt = wm.format_for_prompt("alice")
            assert "准备 AI 应用开发面试" in prompt
            assert "RAG 评估" in prompt
            wm.clear("alice")
            assert wm.format_for_prompt("alice") == ""


class TestTemporalAndLayer:
    def test_temporal_extractor(self):
        meta = TemporalExtractor.extract_from_text("昨天我去图书馆复习算法")
        assert meta.event_time["description"] == "昨天"
        expected = (datetime.now() - timedelta(days=1)).date()
        assert datetime.fromtimestamp(meta.event_time["timestamp"]).date() == expected

        compound = TemporalExtractor.extract_from_text("去年夏天去了青岛")
        assert compound.time_context["season"] == "夏天"

    def test_memory_layer_classification(self):
        assert MemoryLayer.from_importance(0.9, 0.4) == MemoryLayer.CORE
        assert MemoryLayer.from_importance(0.5, 0.85) == MemoryLayer.CORE
        assert MemoryLayer.from_importance(0.65, 0.4) == MemoryLayer.IMPORTANT
        assert MemoryLayer.from_importance(0.3, 0.3) == MemoryLayer.REGULAR
        assert UserProfile(user_id="u").to_prompt_context() == ""
        assert time.time() > 0
