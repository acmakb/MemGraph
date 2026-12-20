"""LLMOps observability for MemGraph: Trace persistence, Token/TTFT metrics, and LangSmith status."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.infra.database import DatabaseManager


@dataclass
class AgentTraceRecord:
    """Structured per-turn trace capturing node timings, retrieval stats, tools, and tokens."""

    trace_id: str = field(default_factory=lambda: f"tr_{uuid.uuid4().hex[:12]}")
    user_id: str = ""
    conversation_id: Optional[str] = None
    model: str = ""
    intent: str = "chat"
    total_ms: float = 0.0
    ttft_ms: float = 0.0
    intent_ms: float = 0.0
    retrieval_ms: float = 0.0
    tool_ms: float = 0.0
    generation_ms: float = 0.0
    retrieved_count: int = 0
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    status: str = "ok"
    error: str = ""
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "user_id": self.user_id,
            "conversation_id": self.conversation_id,
            "model": self.model,
            "intent": self.intent,
            "total_ms": round(self.total_ms, 1),
            "ttft_ms": round(self.ttft_ms, 1),
            "intent_ms": round(self.intent_ms, 1),
            "retrieval_ms": round(self.retrieval_ms, 1),
            "tool_ms": round(self.tool_ms, 1),
            "generation_ms": round(self.generation_ms, 1),
            "retrieved_count": self.retrieved_count,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "status": self.status,
            "error": self.error,
            "created_at": self.created_at,
        }


def extract_token_usage(message: Any) -> Tuple[int, int]:
    """Extract `(prompt_tokens, completion_tokens)` from a LangChain message/chunk."""
    if message is None:
        return 0, 0
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        if inp or out:
            return inp, out

    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tu = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(tu, dict):
            inp = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
            out = int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)
            return inp, out
    return 0, 0


def estimate_tokens(text: str) -> int:
    """Rough fallback token estimator when provider omits usage metadata in streams."""
    if not text:
        return 0
    return max(1, int(len(text) / 2.2))


def langsmith_status() -> Dict[str, Any]:
    tracing = os.environ.get("LANGSMITH_TRACING", "").lower() in ("true", "1", "yes") or (
        os.environ.get("LANGCHAIN_TRACING_V2", "").lower() in ("true", "1", "yes")
    )
    api_key_set = bool(
        (os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY") or "").strip()
    )
    return {
        "enabled": bool(tracing and api_key_set),
        "tracing_flag": tracing,
        "api_key_configured": api_key_set,
        "project": os.environ.get("LANGSMITH_PROJECT", os.environ.get("LANGCHAIN_PROJECT", "memgraph-agent")),
    }


class MetricsRegistry:
    """Thread-safe in-process metrics for HTTP endpoints and LLM calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.start_time = time.time()
        self.requests_total: Dict[str, int] = defaultdict(int)
        self.requests_errors: Dict[str, int] = defaultdict(int)
        self.requests_duration_sum: Dict[str, float] = defaultdict(float)

        self.llm_calls_total: int = 0
        self.llm_calls_errors: int = 0
        self.llm_calls_duration_sum: float = 0.0
        self.llm_prompt_tokens: int = 0
        self.llm_completion_tokens: int = 0
        self.ttft_samples: int = 0
        self.ttft_sum_ms: float = 0.0

    def record_http(self, path: str, duration_s: float, status_code: int) -> None:
        with self._lock:
            self.requests_total[path] += 1
            self.requests_duration_sum[path] += duration_s
            if status_code >= 400:
                self.requests_errors[path] += 1

    def record_llm_call(
        self,
        duration_s: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        ttft_ms: float = 0.0,
        error: bool = False,
    ) -> None:
        with self._lock:
            self.llm_calls_total += 1
            self.llm_calls_duration_sum += max(0.0, duration_s)
            self.llm_prompt_tokens += max(0, prompt_tokens)
            self.llm_completion_tokens += max(0, completion_tokens)
            if ttft_ms > 0:
                self.ttft_samples += 1
                self.ttft_sum_ms += ttft_ms
            if error:
                self.llm_calls_errors += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            uptime = max(0.0, time.time() - self.start_time)
            endpoints = []
            for path, count in sorted(self.requests_total.items()):
                errs = self.requests_errors.get(path, 0)
                dur = self.requests_duration_sum.get(path, 0.0)
                endpoints.append(
                    {
                        "path": path,
                        "requests_total": count,
                        "requests_errors": errs,
                        "error_rate": round(errs / count, 4) if count else 0.0,
                        "avg_duration_ms": round((dur / count) * 1000.0, 1) if count else 0.0,
                    }
                )
            avg_llm_ms = (
                round((self.llm_calls_duration_sum / self.llm_calls_total) * 1000.0, 1)
                if self.llm_calls_total
                else 0.0
            )
            avg_ttft_ms = (
                round(self.ttft_sum_ms / self.ttft_samples, 1) if self.ttft_samples else 0.0
            )
            return {
                "uptime_seconds": round(uptime, 0),
                "endpoints": endpoints,
                "llm": {
                    "calls_total": self.llm_calls_total,
                    "errors_total": self.llm_calls_errors,
                    "avg_duration_ms": avg_llm_ms,
                    "avg_ttft_ms": avg_ttft_ms,
                    "prompt_tokens": self.llm_prompt_tokens,
                    "completion_tokens": self.llm_completion_tokens,
                    "total_tokens": self.llm_prompt_tokens + self.llm_completion_tokens,
                },
                "langsmith": langsmith_status(),
            }


class ObservabilityStore:
    """PostgreSQL/SQLite persistence for per-turn Agent Traces."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def save_trace(self, trace: AgentTraceRecord) -> None:
        p = self.db.placeholder
        with self.db.connection() as conn:
            conn.execute(
                f"""INSERT INTO agent_traces (
                       trace_id, user_id, conversation_id, model, intent,
                       total_ms, ttft_ms, intent_ms, retrieval_ms, tool_ms, generation_ms,
                       retrieved_count, tool_calls_json, prompt_tokens, completion_tokens,
                       status, error, created_at
                   ) VALUES ({','.join([p] * 18)})""",
                (
                    trace.trace_id,
                    trace.user_id,
                    trace.conversation_id,
                    trace.model,
                    trace.intent,
                    float(trace.total_ms),
                    float(trace.ttft_ms),
                    float(trace.intent_ms),
                    float(trace.retrieval_ms),
                    float(trace.tool_ms),
                    float(trace.generation_ms),
                    int(trace.retrieved_count),
                    json.dumps(trace.tool_calls, ensure_ascii=False),
                    int(trace.prompt_tokens),
                    int(trace.completion_tokens),
                    trace.status,
                    trace.error[:500],
                    float(trace.created_at),
                ),
            )

    def list_traces(self, user_id: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        p = self.db.placeholder
        with self.db.connection() as conn:
            if user_id:
                rows = conn.execute(
                    f"""SELECT trace_id, user_id, conversation_id, model, intent,
                               total_ms, ttft_ms, intent_ms, retrieval_ms, tool_ms, generation_ms,
                               retrieved_count, tool_calls_json, prompt_tokens, completion_tokens,
                               status, error, created_at
                        FROM agent_traces WHERE user_id = {p}
                        ORDER BY created_at DESC LIMIT {p}""",
                    (user_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""SELECT trace_id, user_id, conversation_id, model, intent,
                               total_ms, ttft_ms, intent_ms, retrieval_ms, tool_ms, generation_ms,
                               retrieved_count, tool_calls_json, prompt_tokens, completion_tokens,
                               status, error, created_at
                        FROM agent_traces
                        ORDER BY created_at DESC LIMIT {p}""",
                    (int(limit),),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_trace(self, trace_id: str) -> Optional[Dict[str, Any]]:
        p = self.db.placeholder
        with self.db.connection() as conn:
            row = conn.execute(
                f"""SELECT trace_id, user_id, conversation_id, model, intent,
                           total_ms, ttft_ms, intent_ms, retrieval_ms, tool_ms, generation_ms,
                           retrieved_count, tool_calls_json, prompt_tokens, completion_tokens,
                           status, error, created_at
                    FROM agent_traces WHERE trace_id = {p}""",
                (trace_id,),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    @staticmethod
    def _row_to_dict(r) -> Dict[str, Any]:
        try:
            tool_calls = json.loads(r[12]) if r[12] else []
        except Exception:
            tool_calls = []
        prompt_t = int(r[13])
        comp_t = int(r[14])
        return {
            "trace_id": r[0],
            "user_id": r[1],
            "conversation_id": r[2],
            "model": r[3],
            "intent": r[4],
            "total_ms": round(float(r[5]), 1),
            "ttft_ms": round(float(r[6]), 1),
            "intent_ms": round(float(r[7]), 1),
            "retrieval_ms": round(float(r[8]), 1),
            "tool_ms": round(float(r[9]), 1),
            "generation_ms": round(float(r[10]), 1),
            "retrieved_count": int(r[11]),
            "tool_calls": tool_calls,
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "total_tokens": prompt_t + comp_t,
            "status": r[15],
            "error": r[16],
            "created_at": float(r[17]),
        }


metrics_registry = MetricsRegistry()
