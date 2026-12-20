"""LLM client factory for MemGraph.

Constructs unified `ChatOpenAI` clients with runtime model settings,
streaming token usage reporting, and optional reasoning/thinking parameters.
"""

from __future__ import annotations

from typing import Optional

from app.core.model_config import (
    get_active_model_config,
    get_chat_api_key,
    get_model_profile,
)


def _build_extra_body(profile: dict, use_thinking: bool) -> Optional[dict]:
    if not profile or not use_thinking:
        return None
    extra_body: dict = {}
    if "thinking" in profile:
        extra_body["thinking"] = profile["thinking"]
    if "reasoning_effort" in profile:
        extra_body["reasoning_effort"] = profile["reasoning_effort"]
    if "extra_body" in profile:
        extra_body.update(profile["extra_body"])
    return extra_body or None


def get_llm_client(
    temperature: float = 0.7,
    top_p: Optional[float] = None,
    use_thinking: Optional[bool] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_retries: int = 1,
    timeout: float = 60.0,
    streaming: bool = False,
):
    """Create a configured ChatOpenAI instance."""
    from langchain_openai import ChatOpenAI

    active = get_active_model_config()
    target_model = model or str(active["model"])
    target_base_url = base_url or str(active["base_url"])
    target_api_key = api_key or get_chat_api_key(model=target_model, base_url=target_base_url)
    effective_thinking = (
        bool(active["use_thinking"]) if use_thinking is None else bool(use_thinking)
    )

    kwargs: dict = {
        "model": target_model,
        "base_url": target_base_url,
        "api_key": target_api_key,
        "temperature": temperature,
        "max_retries": max_retries,
        "timeout": timeout,
    }

    if streaming:
        kwargs["stream_usage"] = True

    if top_p is not None:
        kwargs["top_p"] = top_p

    profile = get_model_profile(target_model)
    extra_body = _build_extra_body(profile, effective_thinking)
    if extra_body:
        kwargs["extra_body"] = extra_body
        if "thinking" in extra_body or "enable_thinking" in extra_body:
            kwargs["temperature"] = 1.0
            kwargs.pop("top_p", None)

    return ChatOpenAI(**kwargs)
