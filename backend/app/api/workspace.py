"""User profile card and persistent todos router."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import app_state
from app.core.security import DEFAULT_USER_ID, verify_access_key
from app.memory.user_profile import ProfileManager, UserProfile
from app.repositories.todo import TodoStore
from app.schemas.api import TodoCreateRequest, TodoUpdateRequest

router = APIRouter(tags=["Profile & Todos"])


@router.get("/profile/{user_id}", dependencies=[Depends(verify_access_key)])
async def get_user_profile(user_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    profile_mgr: ProfileManager = app_state["profile_manager"]
    profile = profile_mgr.get_profile(uid) or UserProfile(user_id=uid)
    return {
        "user_id": uid,
        "profile": profile.to_dict(),
        "prompt_context": profile.to_prompt_context(),
        "version": profile.version,
    }


@router.put("/profile/{user_id}", dependencies=[Depends(verify_access_key)])
async def update_user_profile(user_id: str, updates: Dict[str, Any]):
    uid = user_id.strip() or DEFAULT_USER_ID
    profile_mgr: ProfileManager = app_state["profile_manager"]
    profile, updated_fields = profile_mgr.update_sections(uid, updates)
    return {
        "ok": True,
        "updated_fields": updated_fields,
        "profile": profile.to_dict(),
        "version": profile.version,
    }


@router.get("/todos/{user_id}", dependencies=[Depends(verify_access_key)])
async def list_todos(user_id: str, status: Optional[str] = Query(default=None)):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: TodoStore = app_state["todo_store"]
    return {"todos": store.list_todos(uid, status=status)}


@router.post("/todos/{user_id}", dependencies=[Depends(verify_access_key)])
async def create_todo(user_id: str, req: TodoCreateRequest):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: TodoStore = app_state["todo_store"]
    return store.create_todo(uid, req.content, priority=req.priority, due_date=req.due_date)


@router.patch("/todos/{user_id}/{todo_id}", dependencies=[Depends(verify_access_key)])
async def update_todo(user_id: str, todo_id: str, req: TodoUpdateRequest):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: TodoStore = app_state["todo_store"]
    item = store.update_status(uid, todo_id, done=req.done)
    if not item:
        raise HTTPException(status_code=404, detail="待办不存在")
    return item


@router.delete("/todos/{user_id}/{todo_id}", dependencies=[Depends(verify_access_key)])
async def delete_todo(user_id: str, todo_id: str):
    uid = user_id.strip() or DEFAULT_USER_ID
    store: TodoStore = app_state["todo_store"]
    if not store.delete_todo(uid, todo_id):
        raise HTTPException(status_code=404, detail="待办不存在")
    return {"ok": True}
