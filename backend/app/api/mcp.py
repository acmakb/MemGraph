"""MCP tool catalog and external MCP Server hot-plugging router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from app.agent.tools import build_user_tools
from app.api.deps import app_state
from app.core.security import DEFAULT_USER_ID, verify_access_key, verify_admin_key
from app.mcp.client import MCPClientManager
from app.schemas.api import MCPServerCreateRequest

router = APIRouter(prefix="/mcp", tags=["MCP Bridge"])


@router.get("/tools", dependencies=[Depends(verify_access_key)])
async def list_mcp_tools(user_id: str = Query(default=DEFAULT_USER_ID)):
    builtin = build_user_tools(
        user_id=user_id,
        memory_manager=app_state["memory_manager"],
        profile_manager=app_state["profile_manager"],
        todo_store=app_state["todo_store"],
        conversation_store=app_state["conversation_store"],
        knowledge_graph=app_state["knowledge_graph"],
    )
    mcp_client: MCPClientManager = app_state["mcp_client"]
    servers = mcp_client.list_servers()
    return {
        "builtin_tools": [{"name": t.name, "description": t.description} for t in builtin],
        "external_servers": servers,
    }


@router.post("/servers", dependencies=[Depends(verify_admin_key)])
async def register_mcp_server(req: MCPServerCreateRequest):
    mcp_client: MCPClientManager = app_state["mcp_client"]
    srv = mcp_client.register_server(
        name=req.name,
        transport=req.transport,
        endpoint=req.endpoint,
        enabled=req.enabled,
    )
    discovered = await mcp_client.probe_server_tools(srv) if req.enabled else []
    return {"ok": True, "server": {**srv, "discovered_tools": discovered}}


@router.delete("/servers/{name}", dependencies=[Depends(verify_admin_key)])
async def delete_mcp_server(name: str):
    mcp_client: MCPClientManager = app_state["mcp_client"]
    if not mcp_client.delete_server(name):
        raise HTTPException(status_code=404, detail="MCP 服务不存在")
    return {"ok": True}
