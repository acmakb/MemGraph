"""Dynamic runtime model and system prompt configuration router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.agent.graph import DEFAULT_ASSISTANT_PROMPT, get_dialogue_prompt, save_prompt_config
from app.api.deps import app_state
from app.core.media import is_multimodal_model
from app.core.model_config import (
    get_active_model_config,
    list_configured_providers,
    update_runtime_model_config,
)
from app.core.model_presets import PRESET_MODELS
from app.core.security import verify_access_key, verify_admin_key
from app.schemas.api import ModelUpdateRequest, PromptUpdateRequest

router = APIRouter(prefix="/config", tags=["Configuration"])


@router.get("/model", dependencies=[Depends(verify_access_key)])
async def get_model_config():
    active = get_active_model_config()
    return {
        **active,
        "multimodal": is_multimodal_model(str(active["model"])),
        "configured_providers": list_configured_providers(),
    }


@router.put("/model", dependencies=[Depends(verify_admin_key)])
async def set_model_config(req: ModelUpdateRequest):
    try:
        updated = update_runtime_model_config(
            model=req.model,
            base_url=req.base_url,
            use_thinking=req.use_thinking,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    multimodal = is_multimodal_model(str(updated["model"]))
    app_state["multimodal"] = multimodal
    return {
        "ok": True,
        **get_active_model_config(),
        "multimodal": multimodal,
    }


@router.get("/model-presets", dependencies=[Depends(verify_access_key)])
async def get_model_presets():
    return PRESET_MODELS


@router.get("/prompt", dependencies=[Depends(verify_access_key)])
async def get_prompt_config():
    current = get_dialogue_prompt()
    return {
        "prompt": current,
        "default_prompt": DEFAULT_ASSISTANT_PROMPT,
        "is_custom": current != DEFAULT_ASSISTANT_PROMPT,
    }


@router.put("/prompt", dependencies=[Depends(verify_admin_key)])
async def update_prompt_config(req: PromptUpdateRequest):
    save_prompt_config(req.prompt)
    current = get_dialogue_prompt()
    return {
        "ok": True,
        "prompt": current,
        "is_custom": current != DEFAULT_ASSISTANT_PROMPT,
    }
