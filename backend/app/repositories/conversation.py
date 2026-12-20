"""Normalized Conversation & Message repository backed by PostgreSQL/SQLite + Redis cache."""

from __future__ import annotations

import datetime
import time
import uuid
from typing import Dict, List, Optional, Tuple

from app.infra.database import DatabaseManager
from app.infra.redis_cache import RedisCache


def _format_ts(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts).strftime("%m/%d %H:%M")


class ConversationStore:
    """Stores conversations and individual messages in normalized relational tables."""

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

    def ensure_conversation(self, user_id: str) -> Tuple[List[Dict], str]:
        """Ensure the user has at least one conversation; return `(list, current_id)`."""
        self.db.ensure_user(user_id)
        convs = self.list_conversations(user_id)
        if not convs:
            created = self.create_conversation(user_id, title="新对话")
            convs = self.list_conversations(user_id)
            return convs, created["id"]
        active = next((c["id"] for c in convs if c["is_active"]), convs[0]["id"])
        return convs, active

    def list_conversations(self, user_id: str) -> List[Dict]:
        cache_key = f"conversations:{user_id}"
        if self.cache is not None:
            cached = self.cache.get_json(cache_key)
            if isinstance(cached, list):
                return cached

        p = self.db.placeholder
        with self.db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT c.id, c.title, c.is_active, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.user_id = {p}
                GROUP BY c.id, c.title, c.is_active, c.created_at, c.updated_at
                ORDER BY c.updated_at DESC
                """,
                (user_id,),
            ).fetchall()

        items = [
            {
                "id": r[0],
                "title": r[1],
                "is_active": bool(r[2]),
                "created": _format_ts(float(r[3])),
                "created_at": float(r[3]),
                "updated_at": float(r[4]),
                "message_count": int(r[5]),
            }
            for r in rows
        ]
        if self.cache is not None:
            self.cache.set_json(cache_key, items, ttl=120)
        return items

    def get_conversation(self, user_id: str, conv_id: str) -> Optional[Dict]:
        p = self.db.placeholder
        with self.db.connection() as conn:
            row = conn.execute(
                f"SELECT id, title, is_active, created_at, updated_at FROM conversations WHERE id = {p} AND user_id = {p}",
                (conv_id, user_id),
            ).fetchone()
            if not row:
                return None

            msg_rows = conn.execute(
                f"""
                SELECT id, role, content, image_data, trace_id, created_at
                FROM messages
                WHERE conversation_id = {p}
                ORDER BY created_at ASC
                """,
                (conv_id,),
            ).fetchall()

        messages = []
        for mr in msg_rows:
            msg: Dict = {
                "id": mr[0],
                "role": mr[1],
                "content": mr[2],
                "created_at": float(mr[5]),
            }
            if mr[3]:
                msg["image"] = mr[3]
            if mr[4]:
                msg["trace_id"] = mr[4]
            messages.append(msg)

        return {
            "id": row[0],
            "title": row[1],
            "is_active": bool(row[2]),
            "created": _format_ts(float(row[3])),
            "created_at": float(row[3]),
            "updated_at": float(row[4]),
            "messages": messages,
        }

    def create_conversation(self, user_id: str, title: str = "新对话") -> Dict:
        self.db.ensure_user(user_id)
        cid = str(uuid.uuid4())
        now = time.time()
        p = self.db.placeholder
        false_val = False if self.db.is_postgres else 0
        true_val = True if self.db.is_postgres else 1

        with self.db.connection() as conn:
            conn.execute(
                f"UPDATE conversations SET is_active = {p} WHERE user_id = {p}",
                (false_val, user_id),
            )
            conn.execute(
                f"""INSERT INTO conversations (id, user_id, title, is_active, created_at, updated_at)
                    VALUES ({p}, {p}, {p}, {p}, {p}, {p})""",
                (cid, user_id, title.strip() or "新对话", true_val, now, now),
            )

        if self.cache is not None:
            self.cache.delete(f"conversations:{user_id}")

        return {
            "id": cid,
            "title": title.strip() or "新对话",
            "created": _format_ts(now),
            "created_at": now,
        }

    def set_active(self, user_id: str, conv_id: str) -> None:
        p = self.db.placeholder
        false_val = False if self.db.is_postgres else 0
        true_val = True if self.db.is_postgres else 1
        with self.db.connection() as conn:
            conn.execute(
                f"UPDATE conversations SET is_active = {p} WHERE user_id = {p}",
                (false_val, user_id),
            )
            conn.execute(
                f"UPDATE conversations SET is_active = {p} WHERE id = {p} AND user_id = {p}",
                (true_val, conv_id, user_id),
            )
        if self.cache is not None:
            self.cache.delete(f"conversations:{user_id}")

    def append_turn(
        self,
        user_id: str,
        conv_id: Optional[str],
        user_message: str,
        assistant_reply: str,
        image_data: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> str:
        """Persist a user+assistant message turn atomically and update title/timestamp."""
        self.db.ensure_user(user_id)
        p = self.db.placeholder
        now = time.time()
        false_val = False if self.db.is_postgres else 0
        true_val = True if self.db.is_postgres else 1

        with self.db.connection() as conn:
            existing = None
            if conv_id:
                existing = conn.execute(
                    f"SELECT id, title FROM conversations WHERE id = {p} AND user_id = {p}",
                    (conv_id, user_id),
                ).fetchone()

            if existing is None:
                conv_id = str(uuid.uuid4())
                title = (user_message.strip()[:24] or "新对话")
                conn.execute(
                    f"UPDATE conversations SET is_active = {p} WHERE user_id = {p}",
                    (false_val, user_id),
                )
                conn.execute(
                    f"""INSERT INTO conversations (id, user_id, title, is_active, created_at, updated_at)
                        VALUES ({p}, {p}, {p}, {p}, {p}, {p})""",
                    (conv_id, user_id, title, true_val, now, now),
                )
            else:
                msg_count_row = conn.execute(
                    f"SELECT COUNT(id) FROM messages WHERE conversation_id = {p}",
                    (conv_id,),
                ).fetchone()
                msg_count = int(msg_count_row[0]) if msg_count_row else 0
                new_title = (
                    (user_message.strip()[:24] or existing[1])
                    if msg_count == 0 and existing[1] == "新对话"
                    else existing[1]
                )
                conn.execute(
                    f"UPDATE conversations SET is_active = {p} WHERE user_id = {p}",
                    (false_val, user_id),
                )
                conn.execute(
                    f"UPDATE conversations SET title = {p}, is_active = {p}, updated_at = {p} WHERE id = {p}",
                    (new_title, true_val, now, conv_id),
                )

            conn.execute(
                f"""INSERT INTO messages (id, conversation_id, user_id, role, content, image_data, trace_id, created_at)
                    VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})""",
                (str(uuid.uuid4()), conv_id, user_id, "user", user_message, image_data, trace_id, now),
            )
            conn.execute(
                f"""INSERT INTO messages (id, conversation_id, user_id, role, content, image_data, trace_id, created_at)
                    VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})""",
                (str(uuid.uuid4()), conv_id, user_id, "assistant", assistant_reply, None, trace_id, now + 0.001),
            )

        if self.cache is not None:
            self.cache.delete(f"conversations:{user_id}")
        return conv_id

    def rename_conversation(self, user_id: str, conv_id: str, title: str) -> bool:
        p = self.db.placeholder
        with self.db.connection() as conn:
            cur = conn.execute(
                f"UPDATE conversations SET title = {p}, updated_at = {p} WHERE id = {p} AND user_id = {p}",
                (title.strip(), time.time(), conv_id, user_id),
            )
            updated = cur.rowcount > 0
        if self.cache is not None:
            self.cache.delete(f"conversations:{user_id}")
        return updated

    def delete_conversation(self, user_id: str, conv_id: str) -> Optional[str]:
        p = self.db.placeholder
        with self.db.connection() as conn:
            exists = conn.execute(
                f"SELECT id FROM conversations WHERE id = {p} AND user_id = {p}",
                (conv_id, user_id),
            ).fetchone()
            if not exists:
                return None
            conn.execute(f"DELETE FROM messages WHERE conversation_id = {p}", (conv_id,))
            conn.execute(f"DELETE FROM conversations WHERE id = {p} AND user_id = {p}", (conv_id, user_id))

        if self.cache is not None:
            self.cache.delete(f"conversations:{user_id}")

        remaining = self.list_conversations(user_id)
        if not remaining:
            created = self.create_conversation(user_id, title="新对话")
            return created["id"]
        next_active = remaining[0]["id"]
        self.set_active(user_id, next_active)
        return next_active

    def get_recent_messages(self, user_id: str, limit: int = 12) -> List[Dict]:
        convs, active_id = self.ensure_conversation(user_id)
        if not active_id:
            return []
        detail = self.get_conversation(user_id, active_id)
        if not detail:
            return []
        return detail["messages"][-limit:]

    def list_user_ids(self) -> List[str]:
        return self.db.list_users()

    def storage_status(self) -> dict:
        return self.db.status()
