"""API authentication, Redis-backed rate limiting, and in-memory log ring buffer."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from app.infra.redis_cache import RedisRateLimitBackend

DEFAULT_USER_ID = "default_user"

ACCESS_KEY = os.environ.get("MEMGRAPH_ACCESS_KEY", "").strip()
ADMIN_KEY = os.environ.get("MEMGRAPH_ADMIN_KEY", "").strip()

_access_key_header = APIKeyHeader(name="X-Access-Key", auto_error=False)
_admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)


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


log_handler = MemoryLogHandler(maxlen=500)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    root = logging.getLogger()
    if log_handler not in root.handlers:
        root.addHandler(log_handler)
    root.setLevel(logging.INFO)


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


chat_limiter = RateLimiter(max_requests=30, window_seconds=60, namespace="chat")
default_limiter = RateLimiter(max_requests=120, window_seconds=60, namespace="default")


async def rate_limiter_allowed(limiter: RateLimiter, key: str) -> bool:
    try:
        return await asyncio.wait_for(asyncio.to_thread(limiter.is_allowed, key), timeout=1.0)
    except Exception:
        return limiter.is_allowed_local(key)


async def verify_access_key(api_key: Optional[str] = Security(_access_key_header)) -> bool:
    if not ACCESS_KEY:
        return True
    if not api_key or not hmac.compare_digest(api_key, ACCESS_KEY):
        raise HTTPException(status_code=401, detail="无效的访问密钥")
    return True


async def verify_admin_key(api_key: Optional[str] = Security(_admin_key_header)) -> bool:
    target = ADMIN_KEY or ACCESS_KEY
    if not target:
        return True
    if not api_key or not hmac.compare_digest(api_key, target):
        raise HTTPException(status_code=403, detail="需要管理员密钥")
    return True


async def rate_limit_chat(user_id: str) -> None:
    if not await rate_limiter_allowed(chat_limiter, user_id):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
