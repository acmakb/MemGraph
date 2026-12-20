"""Conversations and multi-user management router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import app_state
from app.core.security import DEFAULT_USER_ID, verify_access_key
from app.memory.manager import MemoryManager
from app.repositories.conversation import ConversationStore
from app.schemas.api import RenameRequest

router = APIRouter(tags=["Conversations & Users"])


@router.get("/conversations/{user_id}", dependencies=[Depends(verify_access_key)])
async def get_conversations(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: ConversationStore = app_state["conversation_store"]
    convs, current_id = store.ensure_conversation(uid)
    return {"conversations": convs, "current_id": current_id}


@router.get("/conversations/{user_id}/{conv_id}", dependencies=[Depends(verify_access_key)])
async def get_conversation(user_id: str, conv_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: ConversationStore = app_state["conversation_store"]
    conv = store.get_conversation(uid, conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="对话不存在")
    store.set_active(uid, conv_id)
    return conv


@router.post("/conversations/{user_id}", dependencies=[Depends(verify_access_key)])
async def create_conversation(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: ConversationStore = app_state["conversation_store"]
    return store.create_conversation(uid, title="新对话")


@router.patch("/conversations/{user_id}/{conv_id}", dependencies=[Depends(verify_access_key)])
async def rename_conversation(user_id: str, conv_id: str, req: RenameRequest):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: ConversationStore = app_state["conversation_store"]
    if not store.rename_conversation(uid, conv_id, req.title):
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"ok": True, "title": req.title.strip()}


@router.delete("/conversations/{user_id}/{conv_id}", dependencies=[Depends(verify_access_key)])
async def delete_conversation(user_id: str, conv_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: ConversationStore = app_state["conversation_store"]
    next_id = store.delete_conversation(uid, conv_id)
    if next_id is None:
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"ok": True, "current_id": next_id}


@router.get("/users", dependencies=[Depends(verify_access_key)])
async def get_users():
    mm: MemoryManager = app_state["memory_manager"]
    all_users = mm.get_all_user_ids() or [DEFAULT_USER_ID]
    result = []
    for u in all_users:
        stats = mm.get_memory_stats(u)
        result.append(
            {
                "id": u,
                "memory_count": stats.get("total", 0),
                "consolidated_count": stats.get("consolidated_count", 0),
                "avg_importance": stats.get("avg_importance", 0.0),
                "pending_reviews": stats.get("pending_reviews", 0),
            }
        )
    return result


@router.post("/users", dependencies=[Depends(verify_access_key)])
async def create_user(user_id: str = Query(..., min_length=1, max_length=50)):
    uid = user_id.strip()
    store: ConversationStore = app_state["conversation_store"]
    store.ensure_conversation(uid)
    return {"ok": True, "user_id": uid}
