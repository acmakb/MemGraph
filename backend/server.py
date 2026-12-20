"""Thin backward-compatible ASGI entrypoint for `uvicorn server:app`.

Canonical application entry lives in `app.main:app`.
"""

from __future__ import annotations

from app.api.deps import app_state as _app_state
from app.api.deps import init_runtime_services as _init_runtime_services
from app.core.security import chat_limiter as _chat_limiter
from app.main import app

__all__ = ["app", "_app_state", "_init_runtime_services", "_chat_limiter"]

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
