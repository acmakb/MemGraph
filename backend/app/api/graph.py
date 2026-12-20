"""GraphRAG knowledge graph export and multi-hop query router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import app_state
from app.core.security import DEFAULT_USER_ID, verify_access_key
from app.memory.knowledge_graph import KnowledgeGraphStore
from app.schemas.api import GraphQueryRequest

router = APIRouter(prefix="/graph", tags=["Knowledge Graph"])


@router.get("/{user_id}", dependencies=[Depends(verify_access_key)])
async def get_user_graph(user_id: str, limit_nodes: int = Query(default=80, ge=5, le=200)):
    uid = user_id.strip() or DEFAULT_USER_ID
    kg: KnowledgeGraphStore = app_state["knowledge_graph"]
    return kg.get_user_graph(uid, limit_nodes=limit_nodes)


@router.post("/{user_id}/query", dependencies=[Depends(verify_access_key)])
async def query_user_graph(user_id: str, req: GraphQueryRequest):
    uid = user_id.strip() or DEFAULT_USER_ID
    kg: KnowledgeGraphStore = app_state["knowledge_graph"]
    return kg.search_graph_context(uid, req.query, max_hops=req.max_hops, limit=12)
