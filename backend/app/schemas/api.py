"""Pydantic request payload schemas for MemGraph REST & SSE APIs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    conversation_id: Optional[str] = None
    conversation_history: List[Dict[str, Any]] = Field(default_factory=list)
    image_data: Optional[str] = None


class RenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=100)


class PromptUpdateRequest(BaseModel):
    prompt: str = Field(..., min_length=0, max_length=5000)


class ModelUpdateRequest(BaseModel):
    model: str = Field(..., min_length=1, max_length=120)
    base_url: str = Field(..., min_length=1, max_length=300)
    use_thinking: Optional[bool] = False


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="hybrid_rerank_cutoff")


class GraphQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    max_hops: int = Field(default=2, ge=1, le=3)


class ReviewDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(approve|reject)$")
    edited_content: Optional[str] = Field(default=None, max_length=1000)


class TodoCreateRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=500)
    priority: str = Field(default="medium")
    due_date: Optional[str] = None


class TodoUpdateRequest(BaseModel):
    done: bool


class MCPServerCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    transport: str = Field(default="streamable_http", pattern="^(streamable_http|stdio)$")
    endpoint: str = Field(..., min_length=1, max_length=300)
    enabled: bool = True
