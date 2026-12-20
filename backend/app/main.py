"""MemGraph v3.0 FastAPI application factory, middleware stack, and router assembly.

Run:
    uv run --directory backend uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

load_dotenv()

from app.api import chat, config, conversations, graph, mcp, memory, ops, workspace  # noqa: E402
from app.api.deps import (  # noqa: E402
    app_state,
    has_valid_chat_key,
    init_runtime_services,
    shutdown_runtime_services,
)
from app.core.model_config import detect_provider, get_active_model_config  # noqa: E402
from app.core.observability import metrics_registry  # noqa: E402
from app.core.security import (  # noqa: E402
    configure_logging,
    default_limiter,
    rate_limiter_allowed,
)

configure_logging()
logger = logging.getLogger("memgraph.server")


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
            if not await rate_limiter_allowed(default_limiter, client_ip):
                return JSONResponse(status_code=429, content={"detail": "请求过于频繁，请稍后再试"})
        return await call_next(request)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not app_state.get("db"):
        init_runtime_services(use_external=True)

    active = get_active_model_config()
    db_status = app_state["db"].status()
    mm_status = app_state["memory_manager"].storage_status()
    cache_status = app_state["cache"].status()
    logger.info(
        "MemGraph v3 Ready | Model=%s (%s) | DB=%s | Checkpointer=%s | Qdrant=%s | RedisCache=%s",
        active["model"],
        active["provider"],
        db_status["driver"],
        app_state.get("checkpointer_backend", "memory"),
        "on" if mm_status["vector"].get("enabled") else "off",
        "on" if cache_status.get("enabled") else "off",
    )
    yield
    shutdown_runtime_services()
    logger.info("MemGraph stopped cleanly")


def create_app() -> FastAPI:
    application = FastAPI(
        title="MemGraph API",
        description="LangGraph v3 Multi-Agent GraphRAG Memory Assistant API",
        version="3.0.0",
        lifespan=lifespan,
    )

    cors_origins = [
        o.strip()
        for o in os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
        if o.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.add_middleware(MetricsMiddleware)
    application.add_middleware(RateLimitMiddleware)

    api_router = APIRouter()
    for module in (chat, conversations, memory, graph, workspace, mcp, ops, config):
        api_router.include_router(module.router)

    application.include_router(api_router, prefix="/api")
    application.include_router(api_router, prefix="/api/v1", include_in_schema=False)
    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    if not has_valid_chat_key():
        provider = detect_provider()
        logger.warning(
            "未检测到有效 Chat API Key (%s)，聊天接口将返回 500，直到在 .env 中配置。",
            provider,
        )
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
