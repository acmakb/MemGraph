"""LLMOps observability, durable checkpoints, RAG eval snapshot, logs, and health router."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import app_state, has_valid_chat_key
from app.core.llm import get_llm_client
from app.core.media import is_multimodal_model
from app.core.model_config import get_active_model_config
from app.core.observability import ObservabilityStore, langsmith_status, metrics_registry
from app.core.paths import EVAL_LATEST_PATH
from app.core.security import (
    ACCESS_KEY,
    ADMIN_KEY,
    chat_limiter,
    log_handler,
    verify_access_key,
    verify_admin_key,
)
from app.infra.redis_cache import RedisCache
from app.memory.manager import MemoryManager

logger = logging.getLogger("memgraph.api.ops")
router = APIRouter(tags=["LLMOps & Health"])

_health_cache: dict = {"result": None, "timestamp": 0.0}
_HEALTH_CACHE_TTL = 20


@router.get("/traces", dependencies=[Depends(verify_access_key)])
async def list_traces(
    user_id: Optional[str] = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
):
    obs: ObservabilityStore = app_state["observability_store"]
    return {"traces": obs.list_traces(user_id=user_id, limit=limit)}


@router.get("/traces/{trace_id}", dependencies=[Depends(verify_access_key)])
async def get_trace(trace_id: str):
    obs: ObservabilityStore = app_state["observability_store"]
    trace = obs.get_trace(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail="Trace 不存在")
    return trace


@router.get("/checkpoints/{thread_id}", dependencies=[Depends(verify_access_key)])
async def inspect_checkpoints(thread_id: str, limit: int = Query(default=10, ge=1, le=30)):
    """Inspect durable LangGraph Checkpointer state snapshots for Time-Travel debugging."""
    workflow = app_state["workflow"]
    config = {"configurable": {"thread_id": thread_id}}
    snapshots = []
    try:
        for idx, state_snap in enumerate(workflow.get_state_history(config)):
            if idx >= limit:
                break
            vals = state_snap.values if isinstance(state_snap.values, dict) else {}
            snapshots.append(
                {
                    "checkpoint_id": state_snap.config.get("configurable", {}).get("checkpoint_id", ""),
                    "next": list(state_snap.next or []),
                    "created_at": getattr(state_snap, "created_at", None),
                    "intent": vals.get("intent"),
                    "retrieved_count": len(vals.get("retrieved_memories") or []),
                    "tool_steps": vals.get("tool_step", 0),
                    "workflow_log": vals.get("workflow_log", []),
                }
            )
    except Exception as exc:
        logger.warning("[Checkpoints] inspect failed: %s", exc)
    return {
        "thread_id": thread_id,
        "backend": app_state.get("checkpointer_backend", "memory"),
        "snapshots": snapshots,
    }


@router.get("/eval/latest", dependencies=[Depends(verify_access_key)])
async def get_latest_eval_report():
    """Return latest structured RAG evaluation report JSON for UI visualization."""
    if not EVAL_LATEST_PATH.exists():
        return {"available": False, "report": None}
    try:
        data = json.loads(EVAL_LATEST_PATH.read_text(encoding="utf-8"))
        return {"available": True, "report": data}
    except Exception:
        return {"available": False, "report": None}


@router.get("/logs", dependencies=[Depends(verify_admin_key)])
async def get_logs(limit: int = Query(default=200, ge=1, le=500)):
    return {"logs": log_handler.get_logs()[-limit:]}


@router.get("/metrics", dependencies=[Depends(verify_admin_key)])
async def get_metrics():
    snap = metrics_registry.snapshot()
    cache: Optional[RedisCache] = app_state.get("cache")
    if cache is not None:
        snap["redis_cache"] = cache.status()
    snap["checkpointer"] = app_state.get("checkpointer_backend", "memory")
    return snap


async def _check_llm_connectivity() -> str:
    if not has_valid_chat_key():
        return "not_configured"
    try:
        client = get_llm_client(temperature=0.0, use_thinking=False, timeout=5.0)
        resp = await asyncio.wait_for(client.ainvoke("ping"), timeout=6.0)
        return "ok" if resp else "unreachable"
    except Exception:
        return "unreachable"


@router.get("/health")
async def health(deep: bool = Query(default=False)):
    now = time.time()
    if not deep and _health_cache["result"] is not None and (now - _health_cache["timestamp"]) < _HEALTH_CACHE_TTL:
        return _health_cache["result"]

    llm_status = (
        await _check_llm_connectivity()
        if deep or os.environ.get("HEALTH_CHECK_LLM") == "1"
        else ("configured" if has_valid_chat_key() else "not_configured")
    )
    mm: MemoryManager = app_state["memory_manager"]
    cache: RedisCache = app_state["cache"]
    active = get_active_model_config()

    result = {
        "status": "ok",
        "service": "MemGraph",
        "version": "3.0.0",
        "dependencies": {
            "llm": llm_status,
            "model": active["model"],
            "provider": active["provider"],
        },
        "storage": {
            "database": app_state["db"].status(),
            "checkpointer": app_state.get("checkpointer_backend", "memory"),
            "vector": mm.storage_status()["vector"],
            "embedding": mm.storage_status()["embedding"],
            "redis_cache": cache.status(),
            "redis_rate_limit": chat_limiter.backend_status(),
        },
        "observability": {
            "langsmith": langsmith_status(),
        },
        "multimodal": is_multimodal_model(str(active["model"])),
        "auth_required": bool(ACCESS_KEY),
        "admin_key_configured": bool(ADMIN_KEY),
    }
    if not deep:
        _health_cache["result"] = result
        _health_cache["timestamp"] = now
    return result
