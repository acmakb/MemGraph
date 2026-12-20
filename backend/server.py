"""MemGraph v3.0 FastAPI Backend Server.

Run:
    uv run --directory backend uvicorn server:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import sys
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

load_dotenv()
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# ruff: noqa: E402
from agent_graph import (
    DEFAULT_ASSISTANT_PROMPT,
    MemoryGovernanceGraph,
    build_memgraph_workflow,
    create_durable_checkpointer,
    get_dialogue_prompt,
    load_prompt_config,
    run_memgraph_streaming,
    save_prompt_config,
)
from agent_tools import build_user_tools
from conversation_store import ConversationStore
from database import DatabaseManager
from file_processor import is_multimodal_model
from knowledge_graph import KnowledgeGraphStore
from llm_config import get_llm_client
from mcp_client import MCPClientManager
from memory_manager import MemoryManager
from model_config import (
    PROVIDER_KEY_MAP,
    detect_provider,
    get_active_model_config,
    get_chat_api_key,
    list_configured_providers,
    load_runtime_model_config,
    update_runtime_model_config,
)
from observability import ObservabilityStore, langsmith_status, metrics_registry
from redis_backend import RedisCache, RedisRateLimitBackend
from todo_store import TodoStore
from user_profile import ProfileManager, UserProfile
from working_memory import WorkingMemoryStore

# ================================================================
# Logging & Auth Configuration
# ================================================================

logger = logging.getLogger("memgraph.server")
DEFAULT_USER_ID = "default_user"

ACCESS_KEY = os.environ.get("MEMGRAPH_ACCESS_KEY", "").strip()
ADMIN_KEY = os.environ.get("MEMGRAPH_ADMIN_KEY", "").strip()

_access_key_header = APIKeyHeader(name="X-Access-Key", auto_error=False)
_admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


class MemoryLogHandler(logging.Handler):
    def __init__(self, maxlen: int = 500):
        super().__init__()
        self.buffer: deque = deque(maxlen=maxlen)
        self.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
        )

    def emit(self, record: logging.LogRecord) -> None:
        self.buffer.append(self.format(record))

    def get_logs(self) -> List[Dict[str, Any]]:
        return [
            {
                "timestamp": i,
                "level": r.split("[")[1].split("]")[0] if "[" in r else "INFO",
                "message": r,
            }
            for i, r in enumerate(self.buffer)
        ]


_log_handler = MemoryLogHandler(maxlen=500)
logging.getLogger().addHandler(_log_handler)
logging.getLogger().setLevel(logging.INFO)


def _has_valid_chat_key() -> bool:
    try:
        return bool(get_chat_api_key())
    except ValueError:
        return False


# ================================================================
# Rate Limiting & Metrics Middleware
# ================================================================


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: int = 60, namespace: str = "default"):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: Dict[str, List[float]] = defaultdict(list)
        self._redis = RedisRateLimitBackend(namespace=namespace, window_seconds=window_seconds)

    def is_allowed(self, key: str) -> bool:
        redis_count = self._redis.increment(key)
        if redis_count is not None:
            return redis_count <= self.max_requests
        return self.is_allowed_local(key)

    def is_allowed_local(self, key: str) -> bool:
        now = time.time()
        cutoff = now - self.window_seconds
        self._requests[key] = [t for t in self._requests[key] if t > cutoff]
        if len(self._requests[key]) >= self.max_requests:
            return False
        self._requests[key].append(now)
        return True

    def backend_status(self) -> dict:
        return self._redis.status()


async def _rate_limiter_allowed(limiter: RateLimiter, key: str) -> bool:
    try:
        return await asyncio.wait_for(asyncio.to_thread(limiter.is_allowed, key), timeout=1.0)
    except Exception:
        return limiter.is_allowed_local(key)


_chat_limiter = RateLimiter(max_requests=30, window_seconds=60, namespace="chat")
_default_limiter = RateLimiter(max_requests=120, window_seconds=60, namespace="default")


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - start
        path = request.url.path
        for prefix in (
            "/api/chat/",
            "/api/conversations/",
            "/api/memory/",
            "/api/profile/",
            "/api/todos/",
            "/api/traces/",
            "/api/graph/",
            "/api/checkpoints/",
        ):
            if path.startswith(prefix):
                path = f"{prefix}{{id}}"
                break
        metrics_registry.record_http(path, duration, response.status_code)
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if "/api/chat" not in request.url.path and not request.url.path.endswith("/health"):
            client_ip = request.client.host if request.client else "unknown"
            if not await _rate_limiter_allowed(_default_limiter, client_ip):
                return JSONResponse(status_code=429, content={"detail": "请求过于频繁，请稍后再试"})
        return await call_next(request)


# ================================================================
# Application Lifespan & Service Registry
# ================================================================

_app_state: Dict[str, Any] = {}


def _init_runtime_services(use_external: bool = True, sqlite_path: str = "") -> None:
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

    _app_state.update(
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not _app_state.get("db"):
        _init_runtime_services(use_external=True)

    active = get_active_model_config()
    db_status = _app_state["db"].status()
    mm_status = _app_state["memory_manager"].storage_status()
    cache_status = _app_state["cache"].status()
    logger.info(
        "MemGraph v3 Ready | Model=%s (%s) | DB=%s | Checkpointer=%s | Qdrant=%s | RedisCache=%s",
        active["model"],
        active["provider"],
        db_status["driver"],
        _app_state.get("checkpointer_backend", "memory"),
        "on" if mm_status["vector"].get("enabled") else "off",
        "on" if cache_status.get("enabled") else "off",
    )
    yield
    cm = _app_state.get("checkpointer_cm")
    if cm is not None:
        try:
            cm.__exit__(None, None, None)
        except Exception:
            pass
    db = _app_state.get("db")
    if db is not None:
        db.close()
    logger.info("MemGraph stopped cleanly")


app = FastAPI(
    title="MemGraph API",
    description="LangGraph v3 Multi-Agent GraphRAG Memory Assistant API",
    version="3.0.0",
    lifespan=lifespan,
)

CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(MetricsMiddleware)
app.add_middleware(RateLimitMiddleware)


# ================================================================
# Auth & Request Schemas
# ================================================================


async def verify_access_key(api_key: Optional[str] = Security(_access_key_header)):
    if not ACCESS_KEY:
        return True
    if not api_key or not hmac.compare_digest(api_key, ACCESS_KEY):
        raise HTTPException(status_code=401, detail="无效的访问密钥")
    return True


async def verify_admin_key(api_key: Optional[str] = Security(_admin_key_header)):
    target = ADMIN_KEY or ACCESS_KEY
    if not target:
        return True
    if not api_key or not hmac.compare_digest(api_key, target):
        raise HTTPException(status_code=403, detail="需要管理员密钥")
    return True


async def rate_limit_chat(user_id: str):
    if not await _rate_limiter_allowed(_chat_limiter, user_id):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    conversation_id: Optional[str] = None
    conversation_history: List[Dict[str, Any]] = Field(default_factory=list)
    image_data: Optional[str] = None


class RenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=100)


class PromptUpdateRequest(BaseModel):
    prompt: str = Field(..., min_length=0, max_length=5000)


class ModelUpdateRequest(BaseModel):
    model: str = Field(..., min_length=1, max_length=120)
    base_url: str = Field(..., min_length=1, max_length=300)
    use_thinking: Optional[bool] = False


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="hybrid_rerank_cutoff")


class GraphQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    max_hops: int = Field(default=2, ge=1, le=3)


class ReviewDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(approve|reject)$")
    edited_content: Optional[str] = Field(default=None, max_length=1000)


class TodoCreateRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=500)
    priority: str = Field(default="medium")
    due_date: Optional[str] = None


class TodoUpdateRequest(BaseModel):
    done: bool


class MCPServerCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    transport: str = Field(default="streamable_http", pattern="^(streamable_http|stdio)$")
    endpoint: str = Field(..., min_length=1, max_length=300)
    enabled: bool = True


# ================================================================
# API: Chat (LangGraph v3 SSE Streaming + Disconnect Abort)
# ================================================================


@app.post("/api/chat/{user_id}", dependencies=[Depends(verify_access_key), Depends(rate_limit_chat)])
async def chat(user_id: str, req: ChatRequest, request: Request):
    if not _has_valid_chat_key():
        active = get_active_model_config()
        key_name = PROVIDER_KEY_MAP.get(str(active["provider"]), "API_KEY")
        raise HTTPException(status_code=500, detail=f"未配置有效 API Key，请在 .env 中配置 {key_name}")

    uid = user_id.strip() or DEFAULT_USER_ID
    conv_store: ConversationStore = _app_state["conversation_store"]
    effective_conv_id = req.conversation_id
    if not effective_conv_id:
        _, effective_conv_id = await asyncio.to_thread(conv_store.ensure_conversation, uid)
    cancel_event = asyncio.Event()

    async def _watch_disconnect():
        while not cancel_event.is_set():
            if await request.is_disconnected():
                cancel_event.set()
                break
            await asyncio.sleep(0.25)

    async def event_stream():
        reply = ""
        trace_id = None
        watcher = asyncio.create_task(_watch_disconnect())
        try:
            async for chunk in run_memgraph_streaming(
                workflow=_app_state["workflow"],
                governance=_app_state["governance"],
                memory_manager=_app_state["memory_manager"],
                working_memory_store=_app_state["working_memory_store"],
                profile_manager=_app_state["profile_manager"],
                knowledge_graph=_app_state["knowledge_graph"],
                observability_store=_app_state["observability_store"],
                user_id=uid,
                user_message=req.message,
                conversation_id=effective_conv_id,
                conversation_history=req.conversation_history,
                image_data=req.image_data,
                cancel_event=cancel_event,
            ):
                if cancel_event.is_set():
                    break
                ctype = chunk.get("type")
                if ctype == "token":
                    reply += chunk.get("text", "")
                elif ctype == "reply":
                    reply = chunk.get("text", reply)
                elif ctype == "trace":
                    trace_id = (chunk.get("trace") or {}).get("trace_id")
                elif ctype == "error":
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    return
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            cid = await asyncio.to_thread(
                conv_store.append_turn,
                uid,
                effective_conv_id,
                req.message,
                reply or "（已中止生成）",
                req.image_data,
                trace_id,
            )
            if not cancel_event.is_set():
                yield f"data: {json.dumps({'type': 'done', 'conversation_id': cid, 'trace_id': trace_id}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            logger.error("Chat stream failed: %s", exc, exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'text': str(exc)}, ensure_ascii=False)}\n\n"
        finally:
            cancel_event.set()
            watcher.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ================================================================
# API: Conversations & Users
# ================================================================


@app.get("/api/conversations/{user_id}", dependencies=[Depends(verify_access_key)])
async def get_conversations(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: ConversationStore = _app_state["conversation_store"]
    convs, current_id = store.ensure_conversation(uid)
    return {"conversations": convs, "current_id": current_id}


@app.get("/api/conversations/{user_id}/{conv_id}", dependencies=[Depends(verify_access_key)])
async def get_conversation(user_id: str, conv_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: ConversationStore = _app_state["conversation_store"]
    conv = store.get_conversation(uid, conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="对话不存在")
    store.set_active(uid, conv_id)
    return conv


@app.post("/api/conversations/{user_id}", dependencies=[Depends(verify_access_key)])
async def create_conversation(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: ConversationStore = _app_state["conversation_store"]
    return store.create_conversation(uid, title="新对话")


@app.patch("/api/conversations/{user_id}/{conv_id}", dependencies=[Depends(verify_access_key)])
async def rename_conversation(user_id: str, conv_id: str, req: RenameRequest):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: ConversationStore = _app_state["conversation_store"]
    if not store.rename_conversation(uid, conv_id, req.title):
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"ok": True, "title": req.title.strip()}


@app.delete("/api/conversations/{user_id}/{conv_id}", dependencies=[Depends(verify_access_key)])
async def delete_conversation(user_id: str, conv_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: ConversationStore = _app_state["conversation_store"]
    next_id = store.delete_conversation(uid, conv_id)
    if next_id is None:
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"ok": True, "current_id": next_id}


@app.get("/api/users", dependencies=[Depends(verify_access_key)])
async def get_users():
    mm: MemoryManager = _app_state["memory_manager"]
    all_users = mm.get_all_user_ids() or [DEFAULT_USER_ID]
    result = []
    for u in all_users:
        stats = mm.get_memory_stats(u)
        result.append(
            {
                "id": u,
                "memory_count": stats.get("total", 0),
                "consolidated_count": stats.get("consolidated_count", 0),
                "avg_importance": stats.get("avg_importance", 0.0),
                "pending_reviews": stats.get("pending_reviews", 0),
            }
        )
    return result


@app.post("/api/users", dependencies=[Depends(verify_access_key)])
async def create_user(user_id: str = Query(..., min_length=1, max_length=50)):
    uid = user_id.strip()
    store: ConversationStore = _app_state["conversation_store"]
    store.ensure_conversation(uid)
    return {"ok": True, "user_id": uid}


# ================================================================
# API: Memory, Evolution History, GraphRAG & HITL Reviews
# ================================================================


@app.get("/api/memory/{user_id}/stats", dependencies=[Depends(verify_access_key)])
async def get_memory_stats(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = _app_state["memory_manager"]
    return mm.get_memory_stats(uid)


@app.get("/api/memory/{user_id}/layers", dependencies=[Depends(verify_access_key)])
async def get_memory_layers(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = _app_state["memory_manager"]
    stats = {
        "core": {"count": 0, "sample": []},
        "important": {"count": 0, "sample": []},
        "regular": {"count": 0, "sample": []},
    }
    key_map = {1: "core", 2: "important", 3: "regular"}
    for m in mm.list_memories(uid):
        lname = key_map.get(m.layer, "regular")
        stats[lname]["count"] += 1
        if len(stats[lname]["sample"]) < 3:
            stats[lname]["sample"].append(
                {"id": m.id, "content": m.content[:60], "importance": m.importance}
            )
    return stats


@app.get("/api/memory/{user_id}/detail", dependencies=[Depends(verify_access_key)])
async def get_memory_detail(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = _app_state["memory_manager"]
    wm_store: WorkingMemoryStore = _app_state["working_memory_store"]

    layers: Dict[str, list] = {"core": [], "important": [], "regular": []}
    key_map = {1: "core", 2: "important", 3: "regular"}
    for m in mm.list_memories(uid):
        layers[key_map.get(m.layer, "regular")].append(m.to_dict())

    return {
        "layers": layers,
        "working_memory": wm_store.load(uid),
        "pending_reviews": mm.list_pending_reviews(uid),
        "superseded": [m.to_dict() for m in mm.list_superseded_memories(uid)],
    }


@app.get("/api/memory/{user_id}/history", dependencies=[Depends(verify_access_key)])
async def get_memory_evolution_history(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = _app_state["memory_manager"]
    return {"superseded": [m.to_dict() for m in mm.list_superseded_memories(uid)]}


@app.post("/api/memory/{user_id}/search", dependencies=[Depends(verify_access_key)])
async def search_user_memory(user_id: str, req: MemorySearchRequest):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = _app_state["memory_manager"]
    kg: KnowledgeGraphStore = _app_state["knowledge_graph"]
    t0 = time.perf_counter()
    graph_res = kg.search_graph_context(uid, req.query, max_hops=2, limit=8)
    results = mm.search_memories_explained(
        user_id=uid,
        query=req.query,
        limit=req.limit,
        mode=req.mode,
        graph_memory_ids=graph_res.get("linked_memory_ids", []),
        update_access_stats=False,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "query": req.query,
        "mode": req.mode,
        "latency_ms": elapsed_ms,
        "graph_triples": graph_res.get("triples", []),
        "results": [{**m.to_dict(), "scores": scores} for m, scores in results],
    }


@app.get("/api/graph/{user_id}", dependencies=[Depends(verify_access_key)])
async def get_user_graph(user_id: str, limit_nodes: int = Query(default=80, ge=5, le=200)):
    uid = user_id.strip() or DEFAULT_USER_ID
    kg: KnowledgeGraphStore = _app_state["knowledge_graph"]
    return kg.get_user_graph(uid, limit_nodes=limit_nodes)


@app.post("/api/graph/{user_id}/query", dependencies=[Depends(verify_access_key)])
async def query_user_graph(user_id: str, req: GraphQueryRequest):
    uid = user_id.strip() or DEFAULT_USER_ID
    kg: KnowledgeGraphStore = _app_state["knowledge_graph"]
    return kg.search_graph_context(uid, req.query, max_hops=req.max_hops, limit=12)


@app.patch("/api/memory/{user_id}/{memory_id}/layer", dependencies=[Depends(verify_access_key)])
async def update_memory_layer(user_id: str, memory_id: str, new_layer: int = Query(..., ge=1, le=3)):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = _app_state["memory_manager"]
    updated = mm.update_memory_layer(uid, memory_id, new_layer)
    if not updated:
        raise HTTPException(status_code=404, detail="记忆不存在")
    return {"ok": True, "memory_id": memory_id, "new_layer": new_layer}


@app.delete("/api/memory/{user_id}/{memory_id}", dependencies=[Depends(verify_access_key)])
async def delete_single_memory(user_id: str, memory_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = _app_state["memory_manager"]
    if not mm.delete_memory(uid, memory_id):
        raise HTTPException(status_code=404, detail="记忆不存在")
    return {"ok": True, "memory_id": memory_id}


@app.delete("/api/memory/{user_id}", dependencies=[Depends(verify_access_key)])
async def clear_memories(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = _app_state["memory_manager"]
    wm_store: WorkingMemoryStore = _app_state["working_memory_store"]
    kg: KnowledgeGraphStore = _app_state["knowledge_graph"]
    mm.delete_user_memories(uid)
    wm_store.clear(uid)
    kg.delete_user_graph(uid)
    return {"ok": True}


@app.get("/api/memory/{user_id}/reviews", dependencies=[Depends(verify_access_key)])
async def list_memory_reviews(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = _app_state["memory_manager"]
    return {"reviews": mm.list_pending_reviews(uid)}


@app.post("/api/memory/reviews/{review_id}/decision", dependencies=[Depends(verify_access_key)])
async def decide_memory_review(review_id: str, req: ReviewDecisionRequest):
    governance: MemoryGovernanceGraph = _app_state["governance"]
    try:
        return governance.resolve_review(
            review_id=review_id,
            decision=req.decision,
            edited_content=req.edited_content,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="审核记录不存在")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ================================================================
# API: User Profile & Persistent Todos
# ================================================================


@app.get("/api/profile/{user_id}", dependencies=[Depends(verify_access_key)])
async def get_user_profile(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    profile_mgr: ProfileManager = _app_state["profile_manager"]
    profile = profile_mgr.get_profile(uid) or UserProfile(user_id=uid)
    return {
        "user_id": uid,
        "profile": profile.to_dict(),
        "prompt_context": profile.to_prompt_context(),
        "version": profile.version,
    }


@app.put("/api/profile/{user_id}", dependencies=[Depends(verify_access_key)])
async def update_user_profile(user_id: str, updates: Dict[str, Any]):
    uid = user_id.strip() or DEFAULT_USER_ID
    profile_mgr: ProfileManager = _app_state["profile_manager"]
    profile, updated_fields = profile_mgr.update_sections(uid, updates)
    return {
        "ok": True,
        "updated_fields": updated_fields,
        "profile": profile.to_dict(),
        "version": profile.version,
    }


@app.get("/api/todos/{user_id}", dependencies=[Depends(verify_access_key)])
async def list_todos(user_id: str, status: Optional[str] = Query(default=None)):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: TodoStore = _app_state["todo_store"]
    return {"todos": store.list_todos(uid, status=status)}


@app.post("/api/todos/{user_id}", dependencies=[Depends(verify_access_key)])
async def create_todo(user_id: str, req: TodoCreateRequest):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: TodoStore = _app_state["todo_store"]
    return store.create_todo(uid, req.content, priority=req.priority, due_date=req.due_date)


@app.patch("/api/todos/{user_id}/{todo_id}", dependencies=[Depends(verify_access_key)])
async def update_todo(user_id: str, todo_id: str, req: TodoUpdateRequest):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: TodoStore = _app_state["todo_store"]
    item = store.update_status(uid, todo_id, done=req.done)
    if not item:
        raise HTTPException(status_code=404, detail="待办不存在")
    return item


@app.delete("/api/todos/{user_id}/{todo_id}", dependencies=[Depends(verify_access_key)])
async def delete_todo(user_id: str, todo_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: TodoStore = _app_state["todo_store"]
    if not store.delete_todo(uid, todo_id):
        raise HTTPException(status_code=404, detail="待办不存在")
    return {"ok": True}


# ================================================================
# API: MCP Client Management & Tool Catalog
# ================================================================


@app.get("/api/mcp/tools", dependencies=[Depends(verify_access_key)])
async def list_mcp_tools(user_id: str = Query(default=DEFAULT_USER_ID)):
    builtin = build_user_tools(
        user_id=user_id,
        memory_manager=_app_state["memory_manager"],
        profile_manager=_app_state["profile_manager"],
        todo_store=_app_state["todo_store"],
        conversation_store=_app_state["conversation_store"],
        knowledge_graph=_app_state["knowledge_graph"],
    )
    mcp_client: MCPClientManager = _app_state["mcp_client"]
    servers = mcp_client.list_servers()
    return {
        "builtin_tools": [{"name": t.name, "description": t.description} for t in builtin],
        "external_servers": servers,
    }


@app.post("/api/mcp/servers", dependencies=[Depends(verify_admin_key)])
async def register_mcp_server(req: MCPServerCreateRequest):
    mcp_client: MCPClientManager = _app_state["mcp_client"]
    srv = mcp_client.register_server(
        name=req.name,
        transport=req.transport,
        endpoint=req.endpoint,
        enabled=req.enabled,
    )
    discovered = await mcp_client.probe_server_tools(srv) if req.enabled else []
    return {"ok": True, "server": {**srv, "discovered_tools": discovered}}


@app.delete("/api/mcp/servers/{name}", dependencies=[Depends(verify_admin_key)])
async def delete_mcp_server(name: str):
    mcp_client: MCPClientManager = _app_state["mcp_client"]
    if not mcp_client.delete_server(name):
        raise HTTPException(status_code=404, detail="MCP 服务不存在")
    return {"ok": True}


# ================================================================
# API: LLMOps Observability, Checkpoints & RAG Eval Report
# ================================================================


@app.get("/api/traces", dependencies=[Depends(verify_access_key)])
async def list_traces(
    user_id: Optional[str] = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
):
    obs: ObservabilityStore = _app_state["observability_store"]
    return {"traces": obs.list_traces(user_id=user_id, limit=limit)}


@app.get("/api/traces/{trace_id}", dependencies=[Depends(verify_access_key)])
async def get_trace(trace_id: str):
    obs: ObservabilityStore = _app_state["observability_store"]
    trace = obs.get_trace(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail="Trace 不存在")
    return trace


@app.get("/api/checkpoints/{thread_id}", dependencies=[Depends(verify_access_key)])
async def inspect_checkpoints(thread_id: str, limit: int = Query(default=10, ge=1, le=30)):
    """Inspect durable LangGraph Checkpointer state snapshots for Time-Travel debugging."""
    workflow = _app_state["workflow"]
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
        "backend": _app_state.get("checkpointer_backend", "memory"),
        "snapshots": snapshots,
    }


@app.get("/api/eval/latest", dependencies=[Depends(verify_access_key)])
async def get_latest_eval_report():
    """Return latest structured RAG evaluation report JSON for UI visualization."""
    json_path = Path(__file__).resolve().parent / "eval_latest.json"
    if not json_path.exists():
        return {"available": False, "report": None}
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return {"available": True, "report": data}
    except Exception:
        return {"available": False, "report": None}


@app.get("/api/logs", dependencies=[Depends(verify_admin_key)])
async def get_logs(limit: int = Query(default=200, ge=1, le=500)):
    return {"logs": _log_handler.get_logs()[-limit:]}


@app.get("/api/metrics", dependencies=[Depends(verify_admin_key)])
async def get_metrics():
    snap = metrics_registry.snapshot()
    cache: Optional[RedisCache] = _app_state.get("cache")
    if cache is not None:
        snap["redis_cache"] = cache.status()
    snap["checkpointer"] = _app_state.get("checkpointer_backend", "memory")
    return snap


# ================================================================
# API: Dynamic Model & Prompt Configuration
# ================================================================


@app.get("/api/config/model", dependencies=[Depends(verify_access_key)])
async def get_model_config():
    active = get_active_model_config()
    return {
        **active,
        "multimodal": is_multimodal_model(str(active["model"])),
        "configured_providers": list_configured_providers(),
    }


@app.put("/api/config/model", dependencies=[Depends(verify_admin_key)])
async def set_model_config(req: ModelUpdateRequest):
    try:
        updated = update_runtime_model_config(
            model=req.model,
            base_url=req.base_url,
            use_thinking=req.use_thinking,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    multimodal = is_multimodal_model(str(updated["model"]))
    _app_state["multimodal"] = multimodal
    return {
        "ok": True,
        **get_active_model_config(),
        "multimodal": multimodal,
    }


@app.get("/api/config/model-presets", dependencies=[Depends(verify_access_key)])
async def get_model_presets():
    from model_presets import PRESET_MODELS

    return PRESET_MODELS


@app.get("/api/config/prompt", dependencies=[Depends(verify_access_key)])
async def get_prompt_config():
    current = get_dialogue_prompt()
    return {
        "prompt": current,
        "default_prompt": DEFAULT_ASSISTANT_PROMPT,
        "is_custom": current != DEFAULT_ASSISTANT_PROMPT,
    }


@app.put("/api/config/prompt", dependencies=[Depends(verify_admin_key)])
async def update_prompt_config(req: PromptUpdateRequest):
    save_prompt_config(req.prompt)
    current = get_dialogue_prompt()
    return {
        "ok": True,
        "prompt": current,
        "is_custom": current != DEFAULT_ASSISTANT_PROMPT,
    }


# ================================================================
# API: Health Check
# ================================================================

_health_cache: dict = {"result": None, "timestamp": 0.0}
_HEALTH_CACHE_TTL = 20


async def _check_llm_connectivity() -> str:
    if not _has_valid_chat_key():
        return "not_configured"
    try:
        client = get_llm_client(temperature=0.0, use_thinking=False, timeout=5.0)
        resp = await asyncio.wait_for(client.ainvoke("ping"), timeout=6.0)
        return "ok" if resp else "unreachable"
    except Exception:
        return "unreachable"


@app.get("/api/health")
async def health(deep: bool = Query(default=False)):
    now = time.time()
    if not deep and _health_cache["result"] is not None and (now - _health_cache["timestamp"]) < _HEALTH_CACHE_TTL:
        return _health_cache["result"]

    llm_status = (
        await _check_llm_connectivity()
        if deep or os.environ.get("HEALTH_CHECK_LLM") == "1"
        else ("configured" if _has_valid_chat_key() else "not_configured")
    )
    mm: MemoryManager = _app_state["memory_manager"]
    cache: RedisCache = _app_state["cache"]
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
            "database": _app_state["db"].status(),
            "checkpointer": _app_state.get("checkpointer_backend", "memory"),
            "vector": mm.storage_status()["vector"],
            "embedding": mm.storage_status()["embedding"],
            "redis_cache": cache.status(),
            "redis_rate_limit": _chat_limiter.backend_status(),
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


# ================================================================
# Mirror /api/* under /api/v1/*
# ================================================================

_V1_ADDED = False


def _add_v1_routes() -> None:
    global _V1_ADDED
    if _V1_ADDED:
        return
    _V1_ADDED = True
    for route in list(app.router.routes):
        if not hasattr(route, "path"):
            continue
        if not route.path.startswith("/api/") or "/api/v1/" in route.path:
            continue
        v1_path = route.path.replace("/api/", "/api/v1/", 1)
        if hasattr(route, "methods") and hasattr(route, "endpoint"):
            app.add_api_route(
                v1_path,
                route.endpoint,
                methods=route.methods,
                dependencies=route.dependencies,
                response_model=route.response_model,
                tags=route.tags,
                summary=route.summary,
                description=route.description,
            )


_add_v1_routes()


if __name__ == "__main__":
    import uvicorn

    if not _has_valid_chat_key():
        provider = detect_provider()
        logger.warning(
            "未检测到有效 Chat API Key (%s)，聊天接口将返回 500，直到在 .env 中配置。",
            PROVIDER_KEY_MAP.get(provider, "API_KEY"),
        )
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
