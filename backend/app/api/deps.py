"""Runtime dependency container and lifecycle helpers for MemGraph API routers."""

from __future__ import annotations

from typing import Any, Dict

from app.agent.graph import (
    MemoryGovernanceGraph,
    build_memgraph_workflow,
    create_durable_checkpointer,
    load_prompt_config,
)
from app.core.media import is_multimodal_model
from app.core.model_config import get_chat_api_key, load_runtime_model_config
from app.core.observability import ObservabilityStore
from app.infra.database import DatabaseManager
from app.infra.redis_cache import RedisCache
from app.mcp.client import MCPClientManager
from app.memory.knowledge_graph import KnowledgeGraphStore
from app.memory.manager import MemoryManager
from app.memory.user_profile import ProfileManager
from app.memory.working_memory import WorkingMemoryStore
from app.repositories.conversation import ConversationStore
from app.repositories.todo import TodoStore

app_state: Dict[str, Any] = {}


def has_valid_chat_key() -> bool:
    try:
        return bool(get_chat_api_key())
    except ValueError:
        return False


def init_runtime_services(use_external: bool = True, sqlite_path: str = "") -> Dict[str, Any]:
    """Initialize all domain services, repositories, LangGraph workflow, and durable checkpointer."""
    load_runtime_model_config()
    load_prompt_config()

    db = DatabaseManager(sqlite_path=sqlite_path, use_external=use_external)
    cache = RedisCache(url="" if not use_external else None)
    mm = MemoryManager(db=db, use_external=use_external)
    kg = KnowledgeGraphStore(db=db)
    conv_store = ConversationStore(db=db, cache=cache)
    wm_store = WorkingMemoryStore(db=db, cache=cache)
    profile_mgr = ProfileManager(db=db, cache=cache)
    todo_store = TodoStore(db=db)
    obs_store = ObservabilityStore(db=db)
    mcp_client = MCPClientManager(db=db)

    checkpointer, checkpointer_cm, checkpointer_backend = create_durable_checkpointer(db)

    workflow = build_memgraph_workflow(
        memory_manager=mm,
        working_memory_store=wm_store,
        profile_manager=profile_mgr,
        todo_store=todo_store,
        knowledge_graph=kg,
        conversation_store=conv_store,
        mcp_client_manager=mcp_client,
        checkpointer=checkpointer,
    )
    governance = MemoryGovernanceGraph(
        memory_manager=mm,
        knowledge_graph=kg,
        checkpointer=checkpointer,
        checkpointer_backend=checkpointer_backend,
    )

    app_state.update(
        {
            "db": db,
            "cache": cache,
            "memory_manager": mm,
            "knowledge_graph": kg,
            "conversation_store": conv_store,
            "working_memory_store": wm_store,
            "profile_manager": profile_mgr,
            "todo_store": todo_store,
            "observability_store": obs_store,
            "mcp_client": mcp_client,
            "checkpointer": checkpointer,
            "checkpointer_cm": checkpointer_cm,
            "checkpointer_backend": checkpointer_backend,
            "workflow": workflow,
            "governance": governance,
            "multimodal": is_multimodal_model(),
        }
    )
    return app_state


def shutdown_runtime_services() -> None:
    cm = app_state.get("checkpointer_cm")
    if cm is not None:
        try:
            cm.__exit__(None, None, None)
        except Exception:
            pass
    db = app_state.get("db")
    if db is not None:
        db.close()
