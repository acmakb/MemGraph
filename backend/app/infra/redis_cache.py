"""Redis infrastructure for MemGraph: atomic Lua rate limiting + hot-data cache.

Both components gracefully fall back to in-process memory when Redis is unavailable,
and automatically recover after a cooldown window rather than tripping permanently.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional

from app.infra.database import external_infra_disabled

logger = logging.getLogger(__name__)

# Atomic fixed-window counter with TTL set on first increment.
_RATE_LIMIT_LUA = """
local current = redis.call('INCR', KEYS[1])
if tonumber(current) == 1 then
    redis.call('PEXPIRE', KEYS[1], ARGV[1])
end
return current
"""


def mask_redis_url(url: str) -> str:
    if "@" not in url:
        return url
    prefix, host = url.rsplit("@", 1)
    scheme = prefix.split("://", 1)[0]
    return f"{scheme}://***@{host}"


class _RedisConnector:
    """Shared resilient Redis client with cooldown-based automatic recovery."""

    def __init__(self, url: Optional[str] = None, cooldown_seconds: float = 30.0):
        self.url = "" if external_infra_disabled() else (url if url is not None else os.environ.get("REDIS_URL", "")).strip()
        self.cooldown_seconds = cooldown_seconds
        self._client = None
        self._script = None
        self._down_until = 0.0
        self.enabled = False
        self.error = ""
        self._connect()

    def _connect(self) -> bool:
        if not self.url:
            self.enabled = False
            self.error = "REDIS_URL not configured"
            return False
        try:
            import redis

            client = redis.Redis.from_url(
                self.url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
                health_check_interval=30,
            )
            client.ping()
            self._client = client
            self._script = client.register_script(_RATE_LIMIT_LUA)
            self.enabled = True
            self.error = ""
            self._down_until = 0.0
            return True
        except Exception as exc:
            self.enabled = False
            self.error = str(exc)
            self._down_until = time.time() + self.cooldown_seconds
            logger.warning("[Redis] Connection failed, falling back temporarily: %s", exc)
            return False

    def get_client(self):
        if not self.url:
            return None
        if self.enabled and self._client is not None:
            return self._client
        if time.time() >= self._down_until:
            if self._connect():
                return self._client
        return None

    def mark_error(self, exc: Exception) -> None:
        self.enabled = False
        self.error = str(exc)
        self._down_until = time.time() + self.cooldown_seconds
        logger.warning("[Redis] Operation error (will retry in %.0fs): %s", self.cooldown_seconds, exc)

    def status(self) -> dict:
        client = self.get_client()
        healthy = False
        if client is not None:
            try:
                healthy = bool(client.ping())
            except Exception as exc:
                self.mark_error(exc)
                healthy = False
        return {
            "enabled": healthy,
            "configured": bool(self.url),
            "url": mask_redis_url(self.url) if self.url else "",
            "error": "" if healthy else self.error,
        }


class RedisRateLimitBackend:
    """Atomic Lua fixed-window Redis rate limiter."""

    def __init__(self, namespace: str, window_seconds: int, url: Optional[str] = None):
        self.namespace = namespace
        self.window_seconds = window_seconds
        self._conn = _RedisConnector(url=url)

    @property
    def enabled(self) -> bool:
        return self._conn.enabled

    def increment(self, key: str) -> Optional[int]:
        client = self._conn.get_client()
        if client is None:
            return None
        bucket = int(time.time() // self.window_seconds)
        redis_key = f"memgraph:rate:{self.namespace}:{bucket}:{key}"
        ttl_ms = int((self.window_seconds + 5) * 1000)
        try:
            if self._conn._script is not None:
                count = int(self._conn._script(keys=[redis_key], args=[ttl_ms]))
            else:
                count = int(client.incr(redis_key))
                if count == 1:
                    client.pexpire(redis_key, ttl_ms)
            return count
        except Exception as exc:
            self._conn.mark_error(exc)
            return None

    def status(self) -> dict:
        return self._conn.status()


class RedisCache:
    """Hot-data JSON cache backed by Redis with safe no-op fallback."""

    def __init__(self, prefix: str = "memgraph:cache", default_ttl: int = 300, url: Optional[str] = None):
        self.prefix = prefix
        self.default_ttl = default_ttl
        self._conn = _RedisConnector(url=url)
        self.hits = 0
        self.misses = 0

    def _k(self, key: str) -> str:
        return f"{self.prefix}:{key}"

    def get_json(self, key: str) -> Optional[Any]:
        client = self._conn.get_client()
        if client is None:
            return None
        try:
            raw = client.get(self._k(key))
            if raw is None:
                self.misses += 1
                return None
            self.hits += 1
            return json.loads(raw)
        except Exception as exc:
            self._conn.mark_error(exc)
            return None

    def set_json(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        client = self._conn.get_client()
        if client is None:
            return False
        try:
            payload = json.dumps(value, ensure_ascii=False)
            client.setex(self._k(key), ttl or self.default_ttl, payload)
            return True
        except Exception as exc:
            self._conn.mark_error(exc)
            return False

    def delete(self, *keys: str) -> None:
        client = self._conn.get_client()
        if client is None or not keys:
            return
        try:
            client.delete(*[self._k(k) for k in keys])
        except Exception as exc:
            self._conn.mark_error(exc)

    def invalidate_user(self, user_id: str) -> None:
        self.delete(
            f"profile:{user_id}",
            f"working_memory:{user_id}",
            f"conversations:{user_id}",
        )

    def status(self) -> dict:
        base = self._conn.status()
        total = self.hits + self.misses
        base["hits"] = self.hits
        base["misses"] = self.misses
        base["hit_rate"] = round(self.hits / total, 4) if total > 0 else 0.0
        return base
