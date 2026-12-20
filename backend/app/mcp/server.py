"""MemGraph Model Context Protocol (MCP) Server.

Run:
    uv run --directory backend python -m app.mcp.server

Exposes MemGraph's long-term cognitive memory, GraphRAG knowledge graph,
structured user profile, persistent todos, pending HITL reviews, and conversation
summaries through standardized MCP Tools & Resources.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))
load_dotenv(_BACKEND_DIR.parent / ".env")

from app.infra.database import DatabaseManager  # noqa: E402
from app.infra.redis_cache import RedisCache  # noqa: E402
from app.memory.knowledge_graph import KnowledgeGraphStore, extract_triples_rule_based  # noqa: E402
from app.memory.manager import MemoryCategory, MemoryManager  # noqa: E402
from app.memory.user_profile import ProfileManager, UserProfile  # noqa: E402
from app.memory.working_memory import WorkingMemoryStore  # noqa: E402
from app.repositories.conversation import ConversationStore  # noqa: E402
from app.repositories.todo import TodoStore  # noqa: E402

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
_knowledge_graph = KnowledgeGraphStore(db=_db)
_conversation_store = ConversationStore(db=_db, cache=_cache)
_profile_manager = ProfileManager(db=_db, cache=_cache)
_working_memory_store = WorkingMemoryStore(db=_db, cache=_cache)
_todo_store = TodoStore(db=_db)


@mcp.tool()
def search_memory(
    user_id: str,
    query: str,
    limit: int = 5,
    mode: str = "hybrid_rerank_cutoff",
) -> List[Dict[str, Any]]:
    """Search long-term memories with 3-Way Hybrid RAG (BM25 + Qdrant + 2-Hop Knowledge Graph)."""
    g = _knowledge_graph.search_graph_context(user_id, query, max_hops=2, limit=8)
    results = _memory_manager.search_memories_explained(
        user_id=user_id,
        query=query,
        limit=max(1, min(limit, 20)),
        mode=mode,
        graph_memory_ids=g.get("linked_memory_ids", []),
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
def query_knowledge_graph(user_id: str, query: str, max_hops: int = 2) -> Dict[str, Any]:
    """Run multi-hop entity-relation traversal on the user's MemGraph Knowledge Graph."""
    return _knowledge_graph.search_graph_context(
        user_id=user_id,
        query=query,
        max_hops=max(1, min(max_hops, 3)),
        limit=12,
    )


@mcp.tool()
def get_memory_graph(user_id: str, limit_nodes: int = 80) -> Dict[str, Any]:
    """Export the user's entity-relation graph (nodes, edges, stats)."""
    return _knowledge_graph.get_user_graph(user_id=user_id, limit_nodes=limit_nodes)


@mcp.tool()
def add_memory(
    user_id: str,
    content: str,
    category: str = "fact",
    importance: Optional[float] = None,
) -> Dict[str, Any]:
    """Persist a new long-term memory with contradiction evolution & automatic graph triple extraction."""
    mem, action, superseded_id = _memory_manager.reconcile_and_store_memory(
        user_id=user_id,
        content=content,
        category=MemoryCategory.from_string(category),
        importance=importance,
        knowledge_graph=_knowledge_graph,
    )
    triples = extract_triples_rule_based(content)
    if triples:
        _knowledge_graph.upsert_triples(user_id, triples, source_memory_id=mem.id)
    return {
        **mem.to_dict(),
        "evolution_action": action,
        "superseded_memory_id": superseded_id,
    }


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


@mcp.resource("memgraph://graph/{user_id}")
def graph_resource(user_id: str) -> str:
    """MCP Resource exposing the user's entity-relation Knowledge Graph JSON."""
    return json.dumps(_knowledge_graph.get_user_graph(user_id), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run()
