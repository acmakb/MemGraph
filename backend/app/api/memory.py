"""Long-term memory, evolution history, hybrid search debugger, and HITL governance router."""

from __future__ import annotations

import time
from typing import Dict

from fastapi import APIRouter, Depends, HTTPException, Query

from app.agent.graph import MemoryGovernanceGraph
from app.api.deps import app_state
from app.core.security import DEFAULT_USER_ID, verify_access_key
from app.memory.knowledge_graph import KnowledgeGraphStore
from app.memory.manager import MemoryManager
from app.memory.working_memory import WorkingMemoryStore
from app.schemas.api import MemorySearchRequest, ReviewDecisionRequest

router = APIRouter(prefix="/memory", tags=["Memory & HITL"])


@router.get("/{user_id}/stats", dependencies=[Depends(verify_access_key)])
async def get_memory_stats(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = app_state["memory_manager"]
    return mm.get_memory_stats(uid)


@router.get("/{user_id}/layers", dependencies=[Depends(verify_access_key)])
async def get_memory_layers(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = app_state["memory_manager"]
    stats = {
        "core": {"count": 0, "sample": []},
        "important": {"count": 0, "sample": []},
        "regular": {"count": 0, "sample": []},
    }
    key_map = {1: "core", 2: "important", 3: "regular"}
    for m in mm.list_memories(uid):
        lname = key_map.get(m.layer, "regular")
        stats[lname]["count"] += 1
        if len(stats[lname]["sample"]) < 3:
            stats[lname]["sample"].append(
                {"id": m.id, "content": m.content[:60], "importance": m.importance}
            )
    return stats


@router.get("/{user_id}/detail", dependencies=[Depends(verify_access_key)])
async def get_memory_detail(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = app_state["memory_manager"]
    wm_store: WorkingMemoryStore = app_state["working_memory_store"]

    layers: Dict[str, list] = {"core": [], "important": [], "regular": []}
    key_map = {1: "core", 2: "important", 3: "regular"}
    for m in mm.list_memories(uid):
        layers[key_map.get(m.layer, "regular")].append(m.to_dict())

    return {
        "layers": layers,
        "working_memory": wm_store.load(uid),
        "pending_reviews": mm.list_pending_reviews(uid),
        "superseded": [m.to_dict() for m in mm.list_superseded_memories(uid)],
    }


@router.get("/{user_id}/history", dependencies=[Depends(verify_access_key)])
async def get_memory_evolution_history(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = app_state["memory_manager"]
    return {"superseded": [m.to_dict() for m in mm.list_superseded_memories(uid)]}


@router.post("/{user_id}/search", dependencies=[Depends(verify_access_key)])
async def search_user_memory(user_id: str, req: MemorySearchRequest):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = app_state["memory_manager"]
    kg: KnowledgeGraphStore = app_state["knowledge_graph"]
    t0 = time.perf_counter()
    graph_res = kg.search_graph_context(uid, req.query, max_hops=2, limit=8)
    results = mm.search_memories_explained(
        user_id=uid,
        query=req.query,
        limit=req.limit,
        mode=req.mode,
        graph_memory_ids=graph_res.get("linked_memory_ids", []),
        update_access_stats=False,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "query": req.query,
        "mode": req.mode,
        "latency_ms": elapsed_ms,
        "graph_triples": graph_res.get("triples", []),
        "results": [{**m.to_dict(), "scores": scores} for m, scores in results],
    }


@router.patch("/{user_id}/{memory_id}/layer", dependencies=[Depends(verify_access_key)])
async def update_memory_layer(user_id: str, memory_id: str, new_layer: int = Query(..., ge=1, le=3)):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = app_state["memory_manager"]
    if not mm.update_memory_layer(uid, memory_id, new_layer):
        raise HTTPException(status_code=404, detail="记忆不存在")
    return {"ok": True, "memory_id": memory_id, "new_layer": new_layer}


@router.delete("/{user_id}/{memory_id}", dependencies=[Depends(verify_access_key)])
async def delete_single_memory(user_id: str, memory_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = app_state["memory_manager"]
    if not mm.delete_memory(uid, memory_id):
        raise HTTPException(status_code=404, detail="记忆不存在")
    return {"ok": True, "memory_id": memory_id}


@router.delete("/{user_id}", dependencies=[Depends(verify_access_key)])
async def clear_memories(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = app_state["memory_manager"]
    wm_store: WorkingMemoryStore = app_state["working_memory_store"]
    kg: KnowledgeGraphStore = app_state["knowledge_graph"]
    mm.delete_user_memories(uid)
    wm_store.clear(uid)
    kg.delete_user_graph(uid)
    return {"ok": True}


@router.get("/{user_id}/reviews", dependencies=[Depends(verify_access_key)])
async def list_memory_reviews(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    mm: MemoryManager = app_state["memory_manager"]
    return {"reviews": mm.list_pending_reviews(uid)}


@router.post("/reviews/{review_id}/decision", dependencies=[Depends(verify_access_key)])
async def decide_memory_review(review_id: str, req: ReviewDecisionRequest):
    governance: MemoryGovernanceGraph = app_state["governance"]
    try:
        return governance.resolve_review(
            review_id=review_id,
            decision=req.decision,
            edited_content=req.edited_content,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="审核记录不存在")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
