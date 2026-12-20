"""MemGraph Model Context Protocol (MCP) Server.

Run:
    python backend/mcp_server.py

Exposes MemGraph's long-term cognitive memory, user profile, persistent todos,
pending HITL reviews, and conversation summaries through standardized MCP Tools
and Resources backed by the exact same PostgreSQL + Redis + Qdrant storage layer
as the FastAPI backend.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from conversation_store import ConversationStore  # noqa: E402
from database import DatabaseManager  # noqa: E402
from memory_manager import MemoryCategory, MemoryManager  # noqa: E402
from redis_backend import RedisCache  # noqa: E402
from todo_store import TodoStore  # noqa: E402
from user_profile import ProfileManager, UserProfile  # noqa: E402
from working_memory import WorkingMemoryStore  # noqa: E402

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    try:
        from mcp.server.fastmcp import FastMCP as _MCPServer
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("请先同步 MCP 依赖：uv sync") from exc

mcp = _MCPServer("memgraph-memory")

_db = DatabaseManager()
_cache = RedisCache()
_memory_manager = MemoryManager(db=_db)
_conversation_store = ConversationStore(db=_db, cache=_cache)
_profile_manager = ProfileManager(db=_db, cache=_cache)
_working_memory_store = WorkingMemoryStore(db=_db, cache=_cache)
_todo_store = TodoStore(db=_db)


@mcp.tool()
def search_memory(
    user_id: str,
    query: str,
    limit: int = 5,
    mode: str = "hybrid_rerank",
) -> List[Dict[str, Any]]:
    """Search a user's long-term memories with Hybrid BM25 + Qdrant Vector + RRF + Rerank."""
    results = _memory_manager.search_memories_explained(
        user_id=user_id,
        query=query,
        limit=max(1, min(limit, 20)),
        mode=mode,
    )
    return [
        {
            "id": m.id,
            "content": m.content,
            "importance": m.importance,
            "emotion": m.emotion.value,
            "category": m.category.value,
            "layer": m.layer,
            "temporal_data": m.temporal_data,
            "created_at": m.created_at,
            "scores": scores,
        }
        for m, scores in results
    ]


@mcp.tool()
def add_memory(
    user_id: str,
    content: str,
    category: str = "fact",
    importance: Optional[float] = None,
) -> Dict[str, Any]:
    """Persist a new long-term memory entry into PostgreSQL and Qdrant."""
    mem = _memory_manager.add_memory(
        user_id=user_id,
        content=content,
        category=MemoryCategory.from_string(category),
        importance=importance,
    )
    return mem.to_dict()


@mcp.tool()
def get_profile(user_id: str) -> Dict[str, Any]:
    """Retrieve the user's structured profile card."""
    profile = _profile_manager.get_profile(user_id) or UserProfile(user_id=user_id)
    return {
        "user_id": user_id,
        "profile": profile.to_dict(),
        "prompt_context": profile.to_prompt_context(),
        "version": profile.version,
    }


@mcp.tool()
def update_profile(user_id: str, fields: Dict[str, Any]) -> Dict[str, Any]:
    """Safely update whitelisted user profile sections or dotted paths."""
    profile, updated = _profile_manager.update_sections(user_id, fields)
    return {
        "ok": True,
        "updated_fields": updated,
        "version": profile.version,
        "profile": profile.to_dict(),
    }


@mcp.tool()
def create_todo(
    user_id: str,
    content: str,
    priority: str = "medium",
    due_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a persistent todo item stored in PostgreSQL/SQLite."""
    return _todo_store.create_todo(
        user_id=user_id,
        content=content,
        priority=priority,
        due_date=due_date,
    )


@mcp.tool()
def list_todos(user_id: str, status: Optional[str] = None) -> List[Dict[str, Any]]:
    """List a user's persistent todos (status: open | done | None)."""
    return _todo_store.list_todos(user_id=user_id, status=status)


@mcp.tool()
def complete_todo(user_id: str, todo_id: str, done: bool = True) -> Dict[str, Any]:
    """Mark a todo item as completed or reopen it."""
    item = _todo_store.update_status(user_id=user_id, todo_id=todo_id, done=done)
    if not item:
        return {"ok": False, "error": f"Todo '{todo_id}' not found"}
    return {"ok": True, "todo": item}


@mcp.tool()
def list_pending_reviews(user_id: str) -> List[Dict[str, Any]]:
    """List sensitive candidate memories awaiting Human-in-the-loop approval."""
    return _memory_manager.list_pending_reviews(user_id)


@mcp.tool()
def summarize_conversation(user_id: str, limit: int = 10) -> Dict[str, Any]:
    """Return a summary of recent messages from the user's active conversation."""
    messages = _conversation_store.get_recent_messages(user_id, limit=limit)
    if not messages:
        return {"user_id": user_id, "message_count": 0, "summary": "暂无对话记录"}
    text = "；".join(f"{m['role']}: {m['content'][:80]}" for m in messages)
    return {
        "user_id": user_id,
        "message_count": len(messages),
        "summary": text,
    }


@mcp.resource("memgraph://profile/{user_id}")
def profile_resource(user_id: str) -> str:
    """MCP Resource exposing the user's structured profile JSON."""
    profile = _profile_manager.get_profile(user_id) or UserProfile(user_id=user_id)
    return json.dumps(profile.to_dict(), ensure_ascii=False, indent=2)


@mcp.resource("memgraph://working-memory/{user_id}")
def working_memory_resource(user_id: str) -> str:
    """MCP Resource exposing the user's cross-session working memory."""
    return json.dumps(_working_memory_store.load(user_id), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run()
