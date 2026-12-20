"""Cross-session Working Memory store backed by PostgreSQL/SQLite + Redis cache."""

from __future__ import annotations

import json
import logging
import time
from typing import Dict, List, Optional

from app.infra.database import DatabaseManager
from app.infra.redis_cache import RedisCache

logger = logging.getLogger(__name__)


class WorkingMemoryStore:
    """Stores compact cross-conversation working context per user."""

    def __init__(
        self,
        db: Optional[DatabaseManager] = None,
        cache: Optional[RedisCache] = None,
        db_path: str = "",
        use_external: Optional[bool] = None,
    ):
        if db is not None:
            self.db = db
        else:
            ext = (not bool(db_path)) if use_external is None else use_external
            self.db = DatabaseManager(sqlite_path=db_path, use_external=ext)
        self.cache = cache

    def load(self, user_id: str) -> Dict:
        cache_key = f"working_memory:{user_id}"
        if self.cache is not None:
            cached = self.cache.get_json(cache_key)
            if isinstance(cached, dict):
                return cached

        p = self.db.placeholder
        with self.db.connection() as conn:
            row = conn.execute(
                f"SELECT summary, open_topics, current_emotion, updated_at FROM working_memory WHERE user_id = {p}",
                (user_id,),
            ).fetchone()

        if not row:
            return {
                "summary": "",
                "open_topics": [],
                "current_emotion": "neutral",
                "updated_at": 0.0,
            }
        try:
            topics = json.loads(row[1]) if row[1] else []
            if not isinstance(topics, list):
                topics = []
        except (json.JSONDecodeError, TypeError):
            topics = []

        data = {
            "summary": row[0] or "",
            "open_topics": topics,
            "current_emotion": row[2] or "neutral",
            "updated_at": float(row[3] or 0.0),
        }
        if self.cache is not None:
            self.cache.set_json(cache_key, data, ttl=300)
        return data

    def save(
        self,
        user_id: str,
        summary: str,
        open_topics: List[str],
        current_emotion: str,
    ) -> None:
        now = time.time()
        clean_topics = [str(t).strip() for t in (open_topics or []) if str(t).strip()][:5]
        payload = (
            user_id,
            (summary or "")[:400],
            json.dumps(clean_topics, ensure_ascii=False),
            current_emotion or "neutral",
            now,
        )
        with self.db.connection() as conn:
            if self.db.is_postgres:
                conn.execute(
                    """INSERT INTO working_memory (user_id, summary, open_topics, current_emotion, updated_at)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (user_id) DO UPDATE SET
                         summary = EXCLUDED.summary,
                         open_topics = EXCLUDED.open_topics,
                         current_emotion = EXCLUDED.current_emotion,
                         updated_at = EXCLUDED.updated_at""",
                    payload,
                )
            else:
                conn.execute(
                    """INSERT OR REPLACE INTO working_memory
                       (user_id, summary, open_topics, current_emotion, updated_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    payload,
                )

        if self.cache is not None:
            self.cache.set_json(
                f"working_memory:{user_id}",
                {
                    "summary": payload[1],
                    "open_topics": clean_topics,
                    "current_emotion": payload[3],
                    "updated_at": now,
                },
                ttl=300,
            )

    def clear(self, user_id: str) -> None:
        p = self.db.placeholder
        with self.db.connection() as conn:
            conn.execute(f"DELETE FROM working_memory WHERE user_id = {p}", (user_id,))
        if self.cache is not None:
            self.cache.delete(f"working_memory:{user_id}")

    def format_for_prompt(self, user_id: str) -> str:
        data = self.load(user_id)
        if not data["summary"] and not data["open_topics"]:
            return ""
        parts = []
        if data["summary"]:
            parts.append(data["summary"])
        if data["open_topics"]:
            parts.append(f"待跟进话题：{'、'.join(data['open_topics'][:5])}")
        if data["current_emotion"] and data["current_emotion"] != "neutral":
            parts.append(f"近期情绪状态：{data['current_emotion']}")
        return "\n".join(parts)

    def storage_status(self) -> dict:
        return self.db.status()


def update_working_memory_rule_based(
    store: WorkingMemoryStore,
    user_id: str,
    user_message: str,
    emotion: str = "neutral",
) -> Dict:
    """Fast deterministic fallback working-memory updater."""
    current = store.load(user_id)
    summary = current["summary"]
    open_topics = list(current["open_topics"])
    current_emotion = emotion if emotion != "neutral" else current["current_emotion"]

    text = user_message.strip()
    if len(text) >= 4:
        snippet = text[:80]
        if snippet not in summary:
            summary = f"{summary}；最近提到：{snippet}" if summary else f"最近提到：{snippet}"
            if len(summary) > 300:
                summary = summary[-300:]

    store.save(user_id, summary, open_topics, current_emotion)
    return store.load(user_id)
