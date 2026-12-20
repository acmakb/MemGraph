"""Persistent Todo repository shared by Web API, LangGraph Agent Tools, and MCP Server."""

from __future__ import annotations

import time
import uuid
from typing import Dict, List, Optional

from app.infra.database import DatabaseManager

VALID_PRIORITIES = {"low", "medium", "high"}
VALID_STATUSES = {"open", "done"}


class TodoStore:
    """PostgreSQL/SQLite backed Todo manager."""

    def __init__(self, db: Optional[DatabaseManager] = None, db_path: str = "", use_external: Optional[bool] = None):
        if db is not None:
            self.db = db
        else:
            ext = (not bool(db_path)) if use_external is None else use_external
            self.db = DatabaseManager(sqlite_path=db_path, use_external=ext)

    def create_todo(
        self,
        user_id: str,
        content: str,
        priority: str = "medium",
        due_date: Optional[str] = None,
    ) -> Dict:
        self.db.ensure_user(user_id)
        todo_id = f"todo_{uuid.uuid4().hex[:10]}"
        now = time.time()
        clean_priority = priority if priority in VALID_PRIORITIES else "medium"
        p = self.db.placeholder
        with self.db.connection() as conn:
            conn.execute(
                f"""INSERT INTO todos (id, user_id, content, priority, status, due_date, created_at, updated_at)
                    VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})""",
                (todo_id, user_id, content.strip(), clean_priority, "open", due_date, now, now),
            )
        return {
            "id": todo_id,
            "user_id": user_id,
            "content": content.strip(),
            "priority": clean_priority,
            "status": "open",
            "done": False,
            "due_date": due_date,
            "created_at": now,
            "updated_at": now,
        }

    def list_todos(self, user_id: str, status: Optional[str] = None) -> List[Dict]:
        p = self.db.placeholder
        with self.db.connection() as conn:
            if status in VALID_STATUSES:
                rows = conn.execute(
                    f"""SELECT id, user_id, content, priority, status, due_date, created_at, updated_at
                        FROM todos WHERE user_id = {p} AND status = {p}
                        ORDER BY created_at DESC""",
                    (user_id, status),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""SELECT id, user_id, content, priority, status, due_date, created_at, updated_at
                        FROM todos WHERE user_id = {p}
                        ORDER BY CASE WHEN status = 'open' THEN 0 ELSE 1 END, created_at DESC""",
                    (user_id,),
                ).fetchall()
        return [
            {
                "id": r[0],
                "user_id": r[1],
                "content": r[2],
                "priority": r[3],
                "status": r[4],
                "done": r[4] == "done",
                "due_date": r[5],
                "created_at": float(r[6]),
                "updated_at": float(r[7]),
            }
            for r in rows
        ]

    def update_status(self, user_id: str, todo_id: str, done: bool) -> Optional[Dict]:
        status = "done" if done else "open"
        now = time.time()
        p = self.db.placeholder
        with self.db.connection() as conn:
            cur = conn.execute(
                f"UPDATE todos SET status = {p}, updated_at = {p} WHERE id = {p} AND user_id = {p}",
                (status, now, todo_id, user_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                f"""SELECT id, user_id, content, priority, status, due_date, created_at, updated_at
                    FROM todos WHERE id = {p} AND user_id = {p}""",
                (todo_id, user_id),
            ).fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "user_id": row[1],
            "content": row[2],
            "priority": row[3],
            "status": row[4],
            "done": row[4] == "done",
            "due_date": row[5],
            "created_at": float(row[6]),
            "updated_at": float(row[7]),
        }

    def delete_todo(self, user_id: str, todo_id: str) -> bool:
        p = self.db.placeholder
        with self.db.connection() as conn:
            cur = conn.execute(
                f"DELETE FROM todos WHERE id = {p} AND user_id = {p}",
                (todo_id, user_id),
            )
            return cur.rowcount > 0
