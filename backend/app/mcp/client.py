"""External MCP Client Manager for dynamic tool discovery and execution.

Supports registering external MCP servers (Streamable HTTP or stdio) in PostgreSQL/SQLite
or via `MEMGRAPH_MCP_SERVERS` env JSON, dynamically discovering their tools, and wrapping
them as LangChain `StructuredTool`s for the MemGraph ReAct Agent.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import time
from typing import Any, Dict, List

from langchain_core.tools import StructuredTool

from app.infra.database import DatabaseManager

logger = logging.getLogger(__name__)


class MCPClientManager:
    """Manages external MCP server registrations and bridges remote MCP tools into LangGraph."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self._tool_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._load_env_servers()

    def _load_env_servers(self) -> None:
        raw = os.environ.get("MEMGRAPH_MCP_SERVERS", "").strip()
        if not raw or raw == "[]":
            return
        try:
            items = json.loads(raw)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("name") and item.get("endpoint"):
                        self.register_server(
                            name=str(item["name"]),
                            transport=str(item.get("transport", "streamable_http")),
                            endpoint=str(item["endpoint"]),
                            enabled=bool(item.get("enabled", True)),
                        )
        except Exception as exc:
            logger.warning("[MCPClient] Failed to parse MEMGRAPH_MCP_SERVERS: %s", exc)

    def register_server(
        self,
        name: str,
        transport: str,
        endpoint: str,
        enabled: bool = True,
    ) -> Dict[str, Any]:
        clean_name = name.strip()[:60]
        clean_transport = transport if transport in ("streamable_http", "stdio") else "streamable_http"
        clean_endpoint = endpoint.strip()[:300]
        now = time.time()
        enabled_val = bool(enabled) if self.db.is_postgres else int(bool(enabled))
        with self.db.connection() as conn:
            if self.db.is_postgres:
                conn.execute(
                    """INSERT INTO mcp_servers (name, transport, endpoint, enabled, created_at)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (name) DO UPDATE SET
                         transport = EXCLUDED.transport,
                         endpoint = EXCLUDED.endpoint,
                         enabled = EXCLUDED.enabled""",
                    (clean_name, clean_transport, clean_endpoint, enabled_val, now),
                )
            else:
                conn.execute(
                    """INSERT OR REPLACE INTO mcp_servers (name, transport, endpoint, enabled, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (clean_name, clean_transport, clean_endpoint, enabled_val, now),
                )
        self._tool_cache.pop(clean_name, None)
        return {
            "name": clean_name,
            "transport": clean_transport,
            "endpoint": clean_endpoint,
            "enabled": bool(enabled),
            "created_at": now,
        }

    def list_servers(self) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT name, transport, endpoint, enabled, created_at FROM mcp_servers ORDER BY created_at DESC"
            ).fetchall()
        return [
            {
                "name": r[0],
                "transport": r[1],
                "endpoint": r[2],
                "enabled": bool(r[3]),
                "created_at": float(r[4]),
                "discovered_tools": self._tool_cache.get(r[0], []),
            }
            for r in rows
        ]

    def delete_server(self, name: str) -> bool:
        p = self.db.placeholder
        with self.db.connection() as conn:
            cur = conn.execute(f"DELETE FROM mcp_servers WHERE name = {p}", (name,))
            deleted = cur.rowcount > 0
        self._tool_cache.pop(name, None)
        return deleted

    async def probe_server_tools(self, server: Dict[str, Any], timeout_s: float = 4.0) -> List[Dict[str, Any]]:
        """Connect briefly to an external MCP server and discover its available tools."""
        name = server["name"]
        transport = server["transport"]
        endpoint = server["endpoint"]

        async def _discover() -> List[Dict[str, Any]]:
            from mcp import ClientSession

            if transport == "stdio":
                from mcp.client.stdio import StdioServerParameters, stdio_client

                parts = shlex.split(endpoint)
                if not parts:
                    return []
                params = StdioServerParameters(command=parts[0], args=parts[1:])
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        listed = await session.list_tools()
                        return [
                            {
                                "name": t.name,
                                "description": t.description or "",
                                "server": name,
                            }
                            for t in (listed.tools or [])
                        ]
            else:
                from mcp.client.streamable_http import streamablehttp_client

                async with streamablehttp_client(endpoint) as (read, write, _):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        listed = await session.list_tools()
                        return [
                            {
                                "name": t.name,
                                "description": t.description or "",
                                "server": name,
                            }
                            for t in (listed.tools or [])
                        ]

        try:
            tools = await asyncio.wait_for(_discover(), timeout=timeout_s)
            self._tool_cache[name] = tools
            return tools
        except Exception as exc:
            logger.warning("[MCPClient] Probe failed for '%s' (%s): %s", name, endpoint, exc)
            return []

    async def call_remote_tool(
        self, server: Dict[str, Any], tool_name: str, arguments: Dict[str, Any], timeout_s: float = 12.0
    ) -> str:
        """Invoke a single tool on an external MCP server."""
        transport = server["transport"]
        endpoint = server["endpoint"]

        async def _invoke() -> str:
            from mcp import ClientSession

            if transport == "stdio":
                from mcp.client.stdio import StdioServerParameters, stdio_client

                parts = shlex.split(endpoint)
                params = StdioServerParameters(command=parts[0], args=parts[1:])
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        res = await session.call_tool(tool_name, arguments=arguments)
                        return _format_mcp_result(res)
            else:
                from mcp.client.streamable_http import streamablehttp_client

                async with streamablehttp_client(endpoint) as (read, write, _):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        res = await session.call_tool(tool_name, arguments=arguments)
                        return _format_mcp_result(res)

        try:
            return await asyncio.wait_for(_invoke(), timeout=timeout_s)
        except Exception as exc:
            return f"外部 MCP 工具 `{tool_name}` 调用失败: {exc}"

    async def build_external_langchain_tools(self) -> List[StructuredTool]:
        """Return LangChain StructuredTools backed by all enabled external MCP servers."""
        servers = [s for s in self.list_servers() if s["enabled"]]
        wrapped: List[StructuredTool] = []
        for srv in servers:
            cached = self._tool_cache.get(srv["name"])
            if cached is None:
                cached = await self.probe_server_tools(srv)
            for meta in cached:
                tname = meta["name"]
                tdesc = meta.get("description") or f"External MCP tool from {srv['name']}"

                def _make_runner(server_cfg: Dict[str, Any], remote_name: str):
                    def _sync_runner(payload: str = "{}") -> str:
                        try:
                            args = json.loads(payload) if isinstance(payload, str) else dict(payload)
                        except Exception:
                            args = {"input": payload}
                        return asyncio.run(self.call_remote_tool(server_cfg, remote_name, args))

                    return _sync_runner

                wrapped.append(
                    StructuredTool.from_function(
                        func=_make_runner(srv, tname),
                        name=f"mcp_{srv['name']}_{tname}"[:60],
                        description=f"[External MCP:{srv['name']}] {tdesc}",
                    )
                )
        return wrapped


def _format_mcp_result(res: Any) -> str:
    content = getattr(res, "content", None)
    if isinstance(content, list):
        texts = [getattr(c, "text", str(c)) for c in content]
        return "\n".join(texts)
    return str(res)
