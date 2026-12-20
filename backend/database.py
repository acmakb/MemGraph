"""Unified relational database layer for MemGraph.

Provides:
- PostgreSQL connection pooling (`psycopg_pool.ConnectionPool`) when `DATABASE_URL`
  is configured and reachable.
- Thread-safe SQLite (WAL mode) fallback for local zero-dependency runs and tests.
- Normalized relational schema across users, conversations, messages, memories,
  memory_reviews (HITL), user_profiles, working_memory, todos, and agent_traces.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Iterator, Optional

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 4


def external_infra_disabled() -> bool:
    return os.environ.get("MEMGRAPH_DISABLE_EXTERNAL_INFRA") == "1"


def mask_database_url(url: str) -> str:
    if "@" not in url or "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    _, host = rest.rsplit("@", 1)
    return f"{scheme}://***:***@{host}"


class DatabaseManager:
    """Connection-pooled PostgreSQL manager with safe SQLite fallback."""

    def __init__(
        self,
        sqlite_path: str = "",
        database_url: Optional[str] = None,
        use_external: bool = True,
        min_pool_size: int = 1,
        max_pool_size: int = 10,
    ):
        if not sqlite_path:
            sqlite_path = os.path.join(
                os.path.abspath(os.path.dirname(__file__)), "memgraph.db"
            )
        self.sqlite_path = sqlite_path
        if external_infra_disabled() or not use_external:
            resolved_url = ""
        else:
            resolved_url = (
                os.environ.get("DATABASE_URL", "")
                if database_url is None
                else database_url
            ).strip()
        self.database_url = resolved_url
        self.driver = "sqlite"
        self.placeholder = "?"
        self._pool = None
        self._sqlite_lock = threading.RLock()
        self._error = ""

        if self.database_url:
            self._init_postgres_pool(min_pool_size, max_pool_size)

        self.init_schema()

    def _init_postgres_pool(self, min_size: int, max_size: int) -> None:
        try:
            import psycopg  # noqa: F401
            from psycopg_pool import ConnectionPool

            pool = ConnectionPool(
                conninfo=self.database_url,
                min_size=min_size,
                max_size=max_size,
                timeout=5.0,
                kwargs={"connect_timeout": 3},
                open=True,
            )
            with pool.connection(timeout=5.0) as conn:
                conn.execute("SELECT 1")
            self._pool = pool
            self.driver = "postgres"
            self.placeholder = "%s"
            logger.info("[Database] Connected to PostgreSQL pool (%s)", mask_database_url(self.database_url))
        except Exception as exc:
            self._error = str(exc)
            logger.warning("[Database] PostgreSQL unavailable, falling back to SQLite: %s", exc)
            self._pool = None
            self.driver = "sqlite"
            self.placeholder = "?"

    @property
    def is_postgres(self) -> bool:
        return self.driver == "postgres" and self._pool is not None

    @contextmanager
    def connection(self) -> Iterator:
        """Yield a transactional DB connection with automatic commit/rollback."""
        if self.is_postgres:
            assert self._pool is not None
            with self._pool.connection() as conn:
                try:
                    yield conn
                    conn.commit()
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    raise
        else:
            with self._sqlite_lock:
                os.makedirs(os.path.dirname(os.path.abspath(self.sqlite_path)), exist_ok=True)
                conn = sqlite3.connect(self.sqlite_path, timeout=10.0)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA foreign_keys=ON")
                try:
                    yield conn
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
                finally:
                    conn.close()

    def init_schema(self) -> None:
        """Create normalized MemGraph tables and indexes idempotently."""
        float_type = "DOUBLE PRECISION" if self.is_postgres else "REAL"
        bool_default_false = "FALSE" if self.is_postgres else "0"
        bool_type = "BOOLEAN" if self.is_postgres else "INTEGER"

        statements = [
            f"""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at {float_type} NOT NULL,
                description TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL DEFAULT '',
                created_at {float_type} NOT NULL,
                updated_at {float_type} NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '新对话',
                is_active {bool_type} NOT NULL DEFAULT {bool_default_false},
                created_at {float_type} NOT NULL,
                updated_at {float_type} NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id, updated_at DESC)",
            f"""
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                image_data TEXT,
                trace_id TEXT,
                created_at {float_type} NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at ASC)",
            f"""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                emotion TEXT NOT NULL DEFAULT 'neutral',
                emotion_intensity {float_type} NOT NULL DEFAULT 0.5,
                category TEXT NOT NULL DEFAULT 'fact',
                layer INTEGER NOT NULL DEFAULT 3,
                importance {float_type} NOT NULL DEFAULT 0.5,
                access_count INTEGER NOT NULL DEFAULT 0,
                is_consolidated {bool_type} NOT NULL DEFAULT {bool_default_false},
                tags_json TEXT NOT NULL DEFAULT '[]',
                temporal_json TEXT NOT NULL DEFAULT '{{}}',
                status TEXT NOT NULL DEFAULT 'active',
                superseded_by TEXT,
                created_at {float_type} NOT NULL,
                last_accessed {float_type} NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_memories_user_status ON memories(user_id, status, layer)",
            f"""
            CREATE TABLE IF NOT EXISTS memory_entities (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                entity_type TEXT NOT NULL DEFAULT 'concept',
                mention_count INTEGER NOT NULL DEFAULT 1,
                created_at {float_type} NOT NULL,
                updated_at {float_type} NOT NULL,
                UNIQUE(user_id, name)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_entities_user ON memory_entities(user_id, mention_count DESC)",
            f"""
            CREATE TABLE IF NOT EXISTS memory_relations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                source_entity_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                target_entity_id TEXT NOT NULL,
                source_memory_id TEXT,
                confidence {float_type} NOT NULL DEFAULT 0.85,
                status TEXT NOT NULL DEFAULT 'active',
                created_at {float_type} NOT NULL,
                updated_at {float_type} NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_rel_user_src ON memory_relations(user_id, source_entity_id, status)",
            "CREATE INDEX IF NOT EXISTS idx_rel_user_dst ON memory_relations(user_id, target_entity_id, status)",
            f"""
            CREATE TABLE IF NOT EXISTS mcp_servers (
                name TEXT PRIMARY KEY,
                transport TEXT NOT NULL DEFAULT 'streamable_http',
                endpoint TEXT NOT NULL,
                enabled {bool_type} NOT NULL DEFAULT {bool_default_false},
                created_at {float_type} NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS memory_embeddings_local (
                memory_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                updated_at {float_type} NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_mem_emb_user ON memory_embeddings_local(user_id)",
            f"""
            CREATE TABLE IF NOT EXISTS memory_reviews (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                candidate_content TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                sensitivity_type TEXT NOT NULL DEFAULT 'privacy',
                category TEXT NOT NULL DEFAULT 'fact',
                emotion TEXT NOT NULL DEFAULT 'neutral',
                emotion_intensity {float_type} NOT NULL DEFAULT 0.5,
                importance {float_type} NOT NULL DEFAULT 0.7,
                temporal_json TEXT NOT NULL DEFAULT '{{}}',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at {float_type} NOT NULL,
                resolved_at {float_type}
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_memory_reviews_user ON memory_reviews(user_id, status)",
            f"""
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                profile_data TEXT NOT NULL,
                created_at {float_type} NOT NULL,
                updated_at {float_type} NOT NULL,
                version INTEGER NOT NULL DEFAULT 1
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS working_memory (
                user_id TEXT PRIMARY KEY,
                summary TEXT NOT NULL DEFAULT '',
                open_topics TEXT NOT NULL DEFAULT '[]',
                current_emotion TEXT NOT NULL DEFAULT 'neutral',
                updated_at {float_type} NOT NULL DEFAULT 0
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS todos (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                priority TEXT NOT NULL DEFAULT 'medium',
                status TEXT NOT NULL DEFAULT 'open',
                due_date TEXT,
                created_at {float_type} NOT NULL,
                updated_at {float_type} NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_todos_user ON todos(user_id, status, created_at DESC)",
            f"""
            CREATE TABLE IF NOT EXISTS agent_traces (
                trace_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                conversation_id TEXT,
                model TEXT NOT NULL DEFAULT '',
                intent TEXT NOT NULL DEFAULT 'chat',
                total_ms {float_type} NOT NULL DEFAULT 0,
                ttft_ms {float_type} NOT NULL DEFAULT 0,
                intent_ms {float_type} NOT NULL DEFAULT 0,
                retrieval_ms {float_type} NOT NULL DEFAULT 0,
                tool_ms {float_type} NOT NULL DEFAULT 0,
                generation_ms {float_type} NOT NULL DEFAULT 0,
                retrieved_count INTEGER NOT NULL DEFAULT 0,
                tool_calls_json TEXT NOT NULL DEFAULT '[]',
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'ok',
                error TEXT NOT NULL DEFAULT '',
                created_at {float_type} NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_traces_created ON agent_traces(created_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_traces_user ON agent_traces(user_id, created_at DESC)",
        ]

        with self.connection() as conn:
            for stmt in statements:
                conn.execute(stmt)
            # Idempotent v3 -> v4 column migration for existing DBs
            if self.is_postgres:
                conn.execute("ALTER TABLE memories ADD COLUMN IF NOT EXISTS superseded_by TEXT")
            else:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
                if "superseded_by" not in cols:
                    conn.execute("ALTER TABLE memories ADD COLUMN superseded_by TEXT")

            p = self.placeholder
            existing = conn.execute(
                f"SELECT version FROM schema_migrations WHERE version = {p}",
                (SCHEMA_VERSION,),
            ).fetchone()
            if not existing:
                conn.execute(
                    f"INSERT INTO schema_migrations (version, applied_at, description) VALUES ({p}, {p}, {p})",
                    (SCHEMA_VERSION, time.time(), "MemGraph v4: GraphRAG entities/relations, memory evolution, MCP registry"),
                )

    def ensure_user(self, user_id: str, display_name: str = "") -> None:
        now = time.time()
        with self.connection() as conn:
            if self.is_postgres:
                conn.execute(
                    """INSERT INTO users (user_id, display_name, created_at, updated_at)
                       VALUES (%s, %s, %s, %s)
                       ON CONFLICT (user_id) DO NOTHING""",
                    (user_id, display_name or user_id, now, now),
                )
            else:
                conn.execute(
                    """INSERT OR IGNORE INTO users (user_id, display_name, created_at, updated_at)
                       VALUES (?, ?, ?, ?)""",
                    (user_id, display_name or user_id, now, now),
                )

    def list_users(self) -> list[str]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT user_id FROM users
                UNION
                SELECT DISTINCT user_id FROM conversations
                UNION
                SELECT DISTINCT user_id FROM memories WHERE status = 'active'
                ORDER BY user_id
                """
            ).fetchall()
            return [r[0] for r in rows]

    def status(self) -> dict:
        healthy = False
        try:
            with self.connection() as conn:
                conn.execute("SELECT 1").fetchone()
            healthy = True
        except Exception as exc:
            self._error = str(exc)

        pool_stats = {}
        if self._pool is not None:
            try:
                stats = self._pool.get_stats()
                pool_stats = {
                    "pool_size": stats.get("pool_size", 0),
                    "pool_available": stats.get("pool_available", 0),
                }
            except Exception:
                pass

        return {
            "driver": self.driver,
            "healthy": healthy,
            "external_configured": bool(self.database_url),
            "url": mask_database_url(self.database_url) if self.database_url else "",
            "pool": pool_stats,
            "error": self._error if not healthy else "",
        }

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._pool.close()
            except Exception:
                pass
            self._pool = None
