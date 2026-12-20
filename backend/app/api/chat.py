"""Chat streaming router: LangGraph v3 multi-agent SSE stream with disconnect abort."""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.agent.graph import run_memgraph_streaming
from app.api.deps import app_state, has_valid_chat_key
from app.core.model_config import PROVIDER_KEY_MAP, get_active_model_config
from app.core.security import DEFAULT_USER_ID, rate_limit_chat, verify_access_key
from app.repositories.conversation import ConversationStore
from app.schemas.api import ChatRequest

logger = logging.getLogger("memgraph.api.chat")
router = APIRouter(tags=["Chat"])


@router.post("/chat/{user_id}", dependencies=[Depends(verify_access_key), Depends(rate_limit_chat)])
async def chat(user_id: str, req: ChatRequest, request: Request):
    if not has_valid_chat_key():
        active = get_active_model_config()
        key_name = PROVIDER_KEY_MAP.get(str(active["provider"]), "API_KEY")
        raise HTTPException(status_code=500, detail=f"未配置有效 API Key，请在 .env 中配置 {key_name}")

    uid = user_id.strip() or DEFAULT_USER_ID
    conv_store: ConversationStore = app_state["conversation_store"]
    effective_conv_id = req.conversation_id
    if not effective_conv_id:
        _, effective_conv_id = await asyncio.to_thread(conv_store.ensure_conversation, uid)
    cancel_event = asyncio.Event()

    async def _watch_disconnect():
        while not cancel_event.is_set():
            if await request.is_disconnected():
                cancel_event.set()
                break
            await asyncio.sleep(0.25)

    async def event_stream():
        reply = ""
        trace_id = None
        watcher = asyncio.create_task(_watch_disconnect())
        try:
            async for chunk in run_memgraph_streaming(
                workflow=app_state["workflow"],
                governance=app_state["governance"],
                memory_manager=app_state["memory_manager"],
                working_memory_store=app_state["working_memory_store"],
                profile_manager=app_state["profile_manager"],
                knowledge_graph=app_state["knowledge_graph"],
                observability_store=app_state["observability_store"],
                user_id=uid,
                user_message=req.message,
                conversation_id=effective_conv_id,
                conversation_history=req.conversation_history,
                image_data=req.image_data,
                cancel_event=cancel_event,
            ):
                if cancel_event.is_set():
                    break
                ctype = chunk.get("type")
                if ctype == "token":
                    reply += chunk.get("text", "")
                elif ctype == "reply":
                    reply = chunk.get("text", reply)
                elif ctype == "trace":
                    trace_id = (chunk.get("trace") or {}).get("trace_id")
                elif ctype == "error":
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    return
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            cid = await asyncio.to_thread(
                conv_store.append_turn,
                uid,
                effective_conv_id,
                req.message,
                reply or "（已中止生成）",
                req.image_data,
                trace_id,
            )
            if not cancel_event.is_set():
                yield f"data: {json.dumps({'type': 'done', 'conversation_id': cid, 'trace_id': trace_id}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            logger.error("Chat stream failed: %s", exc, exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'text': str(exc)}, ensure_ascii=False)}\n\n"
        finally:
            cancel_event.set()
            watcher.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
