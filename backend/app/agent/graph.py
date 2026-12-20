"""MemGraph v3.0 LangGraph Multi-Agent Orchestration, GraphRAG & Durable HITL Governance.

Architecture:
1. Conversational Workflow (`build_memgraph_workflow`):
             START
            /     \\
           v       v
    intent_emotion  memory_retrieval (3-Way Hybrid RAG: BM25 + Qdrant + 2-Hop Graph)
            \\     /
             v   v
          tool_planner <──────────┐   <-- Multi-step ReAct Loop (max_steps=4,
           /       \\              │       built-in + external MCP tools)
    (tools)         (done/direct) │
       v               \\          │
  tool_executor ────────┘         │
                       v
              response_generator      <-- TokenBudget + Streaming + Abort/Cancel
                       |
                       v
                      END

2. Memory Governance Subgraph (`MemoryGovernanceGraph`):
   Backed by durable PostgreSQL Checkpointer (`PostgresSaver`, with `MemorySaver` fallback).
   Uses LangGraph `interrupt()` + `Command(resume=...)` to pause sensitive/PII memory
   persistence until user approval (survives server restarts when using PostgreSQL).
"""

from __future__ import annotations

import asyncio
import json
import logging
import operator
import os
import re
import time
from collections.abc import AsyncGenerator
from typing import Annotated, Any, Dict, List, Optional, Tuple, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from app.agent.token_budget import TokenBudgetManager
from app.agent.tools import build_user_tools
from app.core.llm import get_llm_client
from app.core.model_config import get_active_model_config
from app.core.observability import (
    AgentTraceRecord,
    ObservabilityStore,
    estimate_tokens,
    extract_token_usage,
    metrics_registry,
)
from app.core.paths import PROMPT_CONFIG_PATH
from app.infra.database import DatabaseManager
from app.mcp.client import MCPClientManager
from app.memory.knowledge_graph import KnowledgeGraphStore, extract_triples_rule_based
from app.memory.manager import EmotionAnalyzer, EmotionType, MemoryCategory, MemoryManager
from app.memory.sensitivity import detect_sensitivity
from app.memory.temporal import TemporalExtractor
from app.memory.user_profile import ProfileManager, UserProfile, apply_dotted_patch, rule_based_profile_patch
from app.memory.working_memory import WorkingMemoryStore, update_working_memory_rule_based
from app.repositories.conversation import ConversationStore
from app.repositories.todo import TodoStore

logger = logging.getLogger(__name__)

MAX_TOOL_STEPS = 4
_token_budget = TokenBudgetManager()

# ================================================================
# Durable Checkpointer Factory (PostgresSaver -> MemorySaver)
# ================================================================


def create_durable_checkpointer(db: DatabaseManager) -> Tuple[Any, Optional[Any], str]:
    """Create PostgreSQL-backed sync+async checkpointer when connected to PG, else `MemorySaver`.

    `langgraph-checkpoint-postgres`'s `PostgresSaver` only implements synchronous methods,
    whereas `AsyncPostgresSaver` fails on Windows' default `ProactorEventLoop`. Wrapping a
    pooled `PostgresSaver` with `asyncio.to_thread` async delegates supports both FastAPI
    `ainvoke()` streaming and synchronous HITL / Time-Travel queries cross-platform.

    Returns `(checkpointer, resource_with_exit, backend_name)`.
    """
    if db.is_postgres and db.database_url:
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            class HybridPostgresSaver(PostgresSaver):
                """Cross-platform PostgresSaver supporting both sync and async LangGraph execution."""

                async def aget_tuple(self, config: RunnableConfig):
                    return await asyncio.to_thread(self.get_tuple, config)

                async def aput(self, config: RunnableConfig, checkpoint, metadata, new_versions):
                    return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

                async def aput_writes(self, config: RunnableConfig, writes, task_id: str, task_path: str = ""):
                    return await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

                async def alist(self, config: RunnableConfig | None, *, filter=None, before=None, limit=None):
                    rows = await asyncio.to_thread(
                        lambda: list(self.list(config, filter=filter, before=before, limit=limit))
                    )
                    for row in rows:
                        yield row

                async def adelete_thread(self, thread_id: str) -> None:
                    await asyncio.to_thread(self.delete_thread, thread_id)

                async def adelete_for_runs(self, run_ids) -> None:
                    await asyncio.to_thread(self.delete_for_runs, run_ids)

                async def acopy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
                    await asyncio.to_thread(self.copy_thread, source_thread_id, target_thread_id)

                async def aprune(self, thread_ids, *, strategy: str = "keep_latest") -> None:
                    await asyncio.to_thread(self.prune, thread_ids, strategy=strategy)

                async def aget_delta_channel_history(self, *, config: RunnableConfig, channels):
                    return await asyncio.to_thread(
                        self.get_delta_channel_history, config=config, channels=channels
                    )

            pool = ConnectionPool(
                conninfo=db.database_url,
                min_size=1,
                max_size=6,
                open=True,
                kwargs={
                    "autocommit": True,
                    "prepare_threshold": 0,
                    "row_factory": dict_row,
                    "connect_timeout": 5,
                },
            )
            saver = HybridPostgresSaver(pool)
            saver.setup()
            logger.info("[Checkpointer] Durable HybridPostgresSaver (sync+async pool) initialized")
            return saver, pool, "postgres"
        except Exception as exc:
            logger.warning("[Checkpointer] PostgresSaver unavailable, falling back to MemorySaver: %s", exc)
    return MemorySaver(), None, "memory"


# ================================================================
# Structured Output Schemas & Prompts
# ================================================================


class IntentAnalysisOutput(BaseModel):
    intent: str = Field(default="chat", description="chat | memory_query | tool_task")
    current_emotion: str = Field(default="neutral")
    emotion_intensity: float = Field(default=0.3, ge=0.0, le=1.0)
    emotion_summary: str = Field(default="")
    expanded_queries: List[str] = Field(default_factory=list)


DEFAULT_ASSISTANT_PROMPT = """你是 MemGraph，一个具备多层长期记忆、知识图谱推理与多步工具调用能力的智能个人助手。

核心工作准则：
1. **记忆忠实性**：仅引用检索上下文、知识图谱关系路径与用户档案中明确存在的事实，严禁编造或脑补未记录的细节。如果不确定，请坦诚说明。
2. **上下文连贯性**：自然结合用户的长期记忆、知识图谱多跳关系、跨会话工作记忆与结构化档案卡，给出清晰、结构化的高价值回答。
3. **工具协作**：当 ReAct 工具循环返回了真实结果（如查询/创建/完成待办、更新档案、多跳图检索、外部 MCP 工具），直接基于真实工具输出清晰告知用户。
4. **安全关怀**：如果用户表达自伤或轻生倾向，必须第一时间恳切建议其联系身边信任的人或拨打心理援助热线（如 400-161-9995 / 12356）。

回复风格：专业、清晰、自然、简洁高效，根据用户情绪适度共情。"""

INTENT_EMOTION_PROMPT = """你是多 Agent 系统的意图路由与情绪识别节点。分析用户消息并输出严格 JSON：

字段要求：
- intent: 必须是以下之一：
  - "tool_task": 用户要求创建/查看/完成待办、提醒、任务清单、修改个人档案、多跳关系查询、调用外部 MCP 工具，或总结历史对话
  - "memory_query": 用户在询问关于自己过去说过的事情、偏好、人际关系、经历、记忆
  - "chat": 日常问答、技术讨论、咨询或情绪倾诉
- current_emotion: 英文标签（happy/sad/anxious/angry/lonely/excited/fearful/grateful/hopeful/stressed/relieved/neutral）
- emotion_intensity: 0.0 到 1.0 浮点数
- emotion_summary: 30字以内简洁中文描述
- expanded_queries: 数组，包含 1-2 个适合检索长期记忆的改写查询

只输出 JSON：
{"intent":"chat","current_emotion":"neutral","emotion_intensity":0.3,"emotion_summary":"...","expanded_queries":["..."]}"""

TURN_EXTRACTION_PROMPT = """你是 MemGraph 的记忆治理与知识图谱抽取引擎。请从下面一轮对话中一次性提取：
1. facts：值得长期记住的客观事实、偏好、目标、事件、变更或情绪（仅提取用户明确说出的内容，禁止推测和寒暄；无新信息返回 []）。
   每条 fact 需标记 sensitive（是否包含手机号、证件号、家庭住址、银行卡、密码/密钥、薪资负债、医疗病史等敏感隐私）和 sensitivity_reason。
2. triples：知识图谱实体关系三元组（数组，最多 5 条），用于多跳推理。用户本人统一用 "用户" 表示，实体类型可选 user/person/organization/location/project/preference/skill/event/concept。
3. profile_patch：适合更新到结构化档案卡的字段（如 "identity.name", "identity.occupation", "identity.location", "preferences.hobbies", "preferences.goals", "emotional_profile.recent_mood_trend"；无更新返回 {{}}）。
4. working_memory：更新后的跨对话工作记忆摘要（<=150字）和最多 5 个 open_topics。

当前工作记忆：{current_wm}
最新对话：
用户：{user_msg}
助手：{assistant_reply}

严格输出 JSON：
{{
  "facts": [
    {{"content": "用户搬到了上海张江工作", "category": "fact", "importance": 0.85, "sensitive": false, "sensitivity_reason": ""}}
  ],
  "triples": [
    {{"source": "用户", "source_type": "user", "relation": "位于", "target": "上海张江", "target_type": "location"}}
  ],
  "profile_patch": {{"identity.location": "上海张江"}},
  "working_memory": {{"summary": "...", "open_topics": ["..."]}}
}}"""

_TOOL_HINT_PATTERN = re.compile(
    r"(待办|todo|任务|提醒|清单|记一下|完成了|划掉|档案|画像|改一下我的|更新我的|总结.*对话|回顾.*聊了|查一下.*记忆|知识图谱|图谱|MCP|外部工具)",
    re.IGNORECASE,
)

_custom_prompt: Optional[str] = None
_prompt_config_path = str(PROMPT_CONFIG_PATH)


def load_prompt_config() -> Optional[str]:
    global _custom_prompt
    if os.path.exists(_prompt_config_path):
        try:
            with open(_prompt_config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            _custom_prompt = data.get("dialogue_prompt") or None
        except Exception as exc:
            logger.warning("[PromptConfig] load failed: %s", exc)
    return _custom_prompt


def save_prompt_config(prompt: str) -> None:
    global _custom_prompt
    cleaned = prompt.strip() if prompt and prompt.strip() else None
    _custom_prompt = cleaned
    data = {"dialogue_prompt": cleaned} if cleaned else {}
    with open(_prompt_config_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_dialogue_prompt() -> str:
    return _custom_prompt if _custom_prompt else DEFAULT_ASSISTANT_PROMPT


def _strip_json_fences(raw: str) -> str:
    text = (raw or "").strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    return text


def _emit_event(config: Optional[RunnableConfig], event: Dict[str, Any]) -> None:
    if not config:
        return
    queue = config.get("configurable", {}).get("event_queue")
    if queue is not None:
        try:
            queue.put_nowait(event)
        except Exception:
            pass


def _is_cancelled(config: Optional[RunnableConfig]) -> bool:
    if not config:
        return False
    cancel_ev = config.get("configurable", {}).get("cancel_event")
    return bool(cancel_ev is not None and cancel_ev.is_set())


# ================================================================
# Graph 1: Conversational Multi-Agent State & Nodes
# ================================================================


class MemGraphState(TypedDict):
    user_id: str
    conversation_id: Optional[str]
    user_message: str
    conversation_history: List[Dict[str, Any]]
    image_data: Optional[str]
    trace_id: str

    # Intent & Emotion Agent
    intent: str
    emotion_analysis: Dict[str, Any]
    emotion_summary: str
    expanded_queries: List[str]
    intent_ms: float

    # 3-Way Hybrid GraphRAG Retrieval Agent
    retrieved_memories: List[Dict[str, Any]]
    memory_context: str
    graph_context: str
    graph_triples: List[Dict[str, Any]]
    working_memory_text: str
    profile_context: str
    retrieval_ms: float

    # Multi-step ReAct Tool Loop
    tool_step: int
    tool_history: List[Dict[str, Any]]
    pending_tool_calls: List[Dict[str, Any]]
    tool_calls_log: List[Dict[str, Any]]
    tool_context: str
    tool_ms: float

    # Response Generator
    assistant_reply: str
    generation_ms: float
    ttft_ms: float

    # Parallel reducers
    prompt_tokens: Annotated[int, operator.add]
    completion_tokens: Annotated[int, operator.add]
    workflow_log: Annotated[List[str], operator.add]


def build_memgraph_workflow(
    memory_manager: MemoryManager,
    working_memory_store: WorkingMemoryStore,
    profile_manager: ProfileManager,
    todo_store: TodoStore,
    knowledge_graph: KnowledgeGraphStore,
    conversation_store: Optional[ConversationStore] = None,
    mcp_client_manager: Optional[MCPClientManager] = None,
    checkpointer: Optional[Any] = None,
):
    """Build and compile the MemGraph v3.0 parallel LangGraph workflow."""

    async def intent_emotion_node(state: MemGraphState, config: RunnableConfig) -> Dict[str, Any]:
        _emit_event(config, {"type": "node_start", "node": "intent_emotion", "label": "意图路由与情绪识别"})
        t0 = time.perf_counter()
        user_msg = state["user_message"]
        prompt_t = 0
        comp_t = 0

        try:
            llm = get_llm_client(temperature=0.0, use_thinking=False, timeout=15.0)
            parsed_obj: Optional[IntentAnalysisOutput] = None
            try:
                structured = llm.with_structured_output(IntentAnalysisOutput, include_raw=True)
                res_dict = await structured.ainvoke(
                    [
                        SystemMessage(content=INTENT_EMOTION_PROMPT),
                        HumanMessage(content=f"用户消息：{user_msg}"),
                    ]
                )
                raw_msg = res_dict.get("raw") if isinstance(res_dict, dict) else None
                parsed_candidate = res_dict.get("parsed") if isinstance(res_dict, dict) else res_dict
                if isinstance(parsed_candidate, IntentAnalysisOutput):
                    parsed_obj = parsed_candidate
                prompt_t, comp_t = extract_token_usage(raw_msg)
            except Exception:
                # Fallback to standard JSON response for providers without structured output mode
                resp = await llm.ainvoke(
                    [
                        SystemMessage(content=INTENT_EMOTION_PROMPT),
                        HumanMessage(content=f"用户消息：{user_msg}"),
                    ]
                )
                prompt_t, comp_t = extract_token_usage(resp)
                raw_json = json.loads(_strip_json_fences(str(resp.content)))
                parsed_obj = IntentAnalysisOutput(**raw_json)

            metrics_registry.record_llm_call(
                time.perf_counter() - t0, prompt_tokens=prompt_t, completion_tokens=comp_t
            )
            assert parsed_obj is not None
            intent = parsed_obj.intent if parsed_obj.intent in ("chat", "tool_task", "memory_query") else "chat"
            emotion_label = EmotionType.from_string(parsed_obj.current_emotion).value
            intensity = float(parsed_obj.emotion_intensity)
            emotion_summary = parsed_obj.emotion_summary
            expanded = [
                q.strip() for q in parsed_obj.expanded_queries if q.strip() and q.strip() != user_msg.strip()
            ][:2]
        except Exception as exc:
            logger.warning("[IntentEmotionNode] fallback to deterministic rules: %s", exc)
            metrics_registry.record_llm_call(time.perf_counter() - t0, error=True)
            emo, intensity = EmotionAnalyzer.analyze(user_msg)
            emotion_label = emo.value
            emotion_summary = f"情绪：{emo.value}（强度 {intensity:.1f}）"
            intent = "tool_task" if _TOOL_HINT_PATTERN.search(user_msg) else "chat"
            expanded = []

        if intent == "chat" and _TOOL_HINT_PATTERN.search(user_msg):
            intent = "tool_task"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        _emit_event(
            config,
            {
                "type": "node_end",
                "node": "intent_emotion",
                "label": "意图路由与情绪识别",
                "duration_ms": elapsed_ms,
                "summary": f"{intent} · {emotion_label}",
            },
        )
        return {
            "intent": intent,
            "emotion_analysis": {
                "current_emotion": emotion_label,
                "emotion_intensity": intensity,
                "emotion_summary": emotion_summary,
            },
            "emotion_summary": emotion_summary,
            "expanded_queries": expanded,
            "intent_ms": elapsed_ms,
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "workflow_log": [f"[Intent/Emotion] intent={intent} emotion={emotion_label} ({elapsed_ms:.0f}ms)"],
        }

    async def memory_retrieval_node(state: MemGraphState, config: RunnableConfig) -> Dict[str, Any]:
        _emit_event(config, {"type": "node_start", "node": "memory_retrieval", "label": "3-Way GraphRAG 检索"})
        t0 = time.perf_counter()
        user_id = state["user_id"]
        user_msg = state["user_message"]

        def _fetch():
            wm_text = working_memory_store.format_for_prompt(user_id)
            profile = profile_manager.get_profile(user_id)
            prof_ctx = profile.to_prompt_context() if profile else ""
            graph_res = knowledge_graph.search_graph_context(user_id, user_msg, max_hops=2, limit=8)
            hits = memory_manager.search_memories_explained(
                user_id=user_id,
                query=user_msg,
                limit=6,
                mode="hybrid_rerank_cutoff",
                graph_memory_ids=graph_res.get("linked_memory_ids", []),
            )
            return wm_text, prof_ctx, graph_res, hits

        wm_text, prof_ctx, graph_res, hits = await asyncio.to_thread(_fetch)
        retrieved = [
            {
                "id": m.id,
                "content": m.content,
                "layer": m.layer,
                "emotion": m.emotion.value,
                "importance": m.importance,
                "scores": scores,
            }
            for m, scores in hits
        ]
        layer_tag = {1: "核心", 2: "重要", 3: "常规"}
        memory_context = "\n".join(
            f"- [{layer_tag.get(item['layer'], '常规')}|score={item['scores'].get('final', 0):.2f}] {item['content']}"
            for item in retrieved
        )
        graph_triples = graph_res.get("triples", [])
        graph_context = graph_res.get("graph_context", "")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        _emit_event(
            config,
            {
                "type": "node_end",
                "node": "memory_retrieval",
                "label": "3-Way GraphRAG 检索",
                "duration_ms": elapsed_ms,
                "summary": f"记忆 {len(retrieved)} 条 · 图谱 {len(graph_triples)} 条关系",
            },
        )
        return {
            "retrieved_memories": retrieved,
            "memory_context": memory_context,
            "graph_context": graph_context,
            "graph_triples": graph_triples,
            "working_memory_text": wm_text,
            "profile_context": prof_ctx,
            "retrieval_ms": elapsed_ms,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "workflow_log": [
                f"[GraphRAG] memories={len(retrieved)} triples={len(graph_triples)} ({elapsed_ms:.0f}ms)"
            ],
        }

    async def tool_planner_node(state: MemGraphState, config: RunnableConfig) -> Dict[str, Any]:
        """Multi-step ReAct Tool Planner (chains up to MAX_TOOL_STEPS iterations)."""
        t0 = time.perf_counter()
        user_id = state["user_id"]
        intent = state.get("intent", "chat")
        step = int(state.get("tool_step", 0))
        expanded = state.get("expanded_queries") or []
        retrieved = list(state.get("retrieved_memories") or [])
        memory_context = state.get("memory_context", "")
        graph_triples = list(state.get("graph_triples") or [])
        graph_context = state.get("graph_context", "")

        # On step 0, if initial recall was empty/sparse and query rewrite generated alternatives, run second pass
        if step == 0 and expanded and (intent == "memory_query" or len(retrieved) < 2):
            def _expanded_search():
                graph_ids = [t["source_memory_id"] for t in graph_triples if t.get("source_memory_id")]
                return memory_manager.search_memories_explained(
                    user_id=user_id,
                    query=state["user_message"],
                    queries=[state["user_message"], *expanded],
                    limit=6,
                    mode="hybrid_rerank_cutoff",
                    graph_memory_ids=graph_ids,
                )

            hits = await asyncio.to_thread(_expanded_search)
            if hits:
                retrieved = [
                    {
                        "id": m.id,
                        "content": m.content,
                        "layer": m.layer,
                        "emotion": m.emotion.value,
                        "importance": m.importance,
                        "scores": scores,
                    }
                    for m, scores in hits
                ]
                layer_tag = {1: "核心", 2: "重要", 3: "常规"}
                memory_context = "\n".join(
                    f"- [{layer_tag.get(item['layer'], '常规')}|score={item['scores'].get('final', 0):.2f}] {item['content']}"
                    for item in retrieved
                )

        if intent != "tool_task" or step >= MAX_TOOL_STEPS:
            return {
                "retrieved_memories": retrieved,
                "memory_context": memory_context,
                "pending_tool_calls": [],
                "tool_ms": float(state.get("tool_ms", 0.0)) + (time.perf_counter() - t0) * 1000.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "workflow_log": [f"[ToolPlanner] done at step {step}"],
            }

        if step == 0:
            _emit_event(config, {"type": "node_start", "node": "tool_loop", "label": "ReAct 多步工具规划"})
        _emit_event(config, {"type": "status", "text": f"Agent 正在进行第 {step + 1} 轮工具推理..."})

        tools = build_user_tools(
            user_id=user_id,
            memory_manager=memory_manager,
            profile_manager=profile_manager,
            todo_store=todo_store,
            conversation_store=conversation_store,
            knowledge_graph=knowledge_graph,
        )
        if mcp_client_manager is not None:
            ext_tools = await mcp_client_manager.build_external_langchain_tools()
            tools.extend(ext_tools)

        # Reconstruct multi-step ReAct message trajectory (serializable dicts -> LangChain messages)
        planner_messages: list = [
            SystemMessage(
                content=(
                    "你是 MemGraph 的多步 ReAct 工具规划 Agent。你可以连续调用多个工具来完成复杂任务"
                    "（例如先调用 list_todos 查找待办 ID，再在下一轮调用 complete_todo 完成它）。"
                    "当所需信息或操作全部完成、不再需要调用工具时，直接输出简短结论即可，不要重复调用同一工具。"
                )
            ),
            HumanMessage(content=state["user_message"]),
        ]
        for entry in state.get("tool_history") or []:
            if entry["kind"] == "ai":
                planner_messages.append(
                    AIMessage(content=entry.get("content", ""), tool_calls=entry.get("tool_calls", []))
                )
            elif entry["kind"] == "tool":
                planner_messages.append(
                    ToolMessage(content=entry.get("content", ""), tool_call_id=entry.get("tool_call_id", "call_0"))
                )

        prompt_t = 0
        comp_t = 0
        pending_calls: List[Dict[str, Any]] = []
        updated_history = list(state.get("tool_history") or [])

        try:
            llm = get_llm_client(temperature=0.0, use_thinking=False, timeout=20.0).bind_tools(tools)
            t_llm = time.perf_counter()
            resp = await llm.ainvoke(planner_messages)
            prompt_t, comp_t = extract_token_usage(resp)
            metrics_registry.record_llm_call(
                time.perf_counter() - t_llm, prompt_tokens=prompt_t, completion_tokens=comp_t
            )
            raw_calls = getattr(resp, "tool_calls", None) or []
            for idx, tc in enumerate(raw_calls):
                pending_calls.append(
                    {
                        "id": tc.get("id") or f"call_{step}_{idx}",
                        "name": tc.get("name", ""),
                        "args": tc.get("args") or {},
                    }
                )
            if pending_calls:
                updated_history.append(
                    {
                        "kind": "ai",
                        "content": str(resp.content or ""),
                        "tool_calls": pending_calls,
                    }
                )
        except Exception as exc:
            logger.warning("[ToolPlanner] step %d failed: %s", step, exc)
            metrics_registry.record_llm_call(time.perf_counter() - t0, error=True)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_tool_ms = float(state.get("tool_ms", 0.0)) + elapsed_ms
        if not pending_calls:
            _emit_event(
                config,
                {
                    "type": "node_end",
                    "node": "tool_loop",
                    "label": "ReAct 多步工具规划",
                    "duration_ms": round(total_tool_ms, 1),
                    "summary": f"执行 {len(state.get('tool_calls_log') or [])} 次工具调用",
                },
            )

        return {
            "retrieved_memories": retrieved,
            "memory_context": memory_context,
            "graph_context": graph_context,
            "tool_history": updated_history,
            "pending_tool_calls": pending_calls,
            "tool_ms": total_tool_ms,
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "workflow_log": [f"[ToolPlanner:step{step}] planned={len(pending_calls)}"],
        }

    def route_after_planner(state: MemGraphState) -> str:
        if state.get("pending_tool_calls") and int(state.get("tool_step", 0)) < MAX_TOOL_STEPS:
            return "tool_executor"
        return "response_generator"

    async def tool_executor_node(state: MemGraphState, config: RunnableConfig) -> Dict[str, Any]:
        t0 = time.perf_counter()
        user_id = state["user_id"]
        tools = build_user_tools(
            user_id=user_id,
            memory_manager=memory_manager,
            profile_manager=profile_manager,
            todo_store=todo_store,
            conversation_store=conversation_store,
            knowledge_graph=knowledge_graph,
        )
        if mcp_client_manager is not None:
            tools.extend(await mcp_client_manager.build_external_langchain_tools())
        tool_map = {t.name: t for t in tools}

        calls_log = list(state.get("tool_calls_log") or [])
        tool_history = list(state.get("tool_history") or [])
        result_lines = [line for line in (state.get("tool_context") or "").splitlines() if line]
        step = int(state.get("tool_step", 0))

        for tc in state.get("pending_tool_calls") or []:
            name = tc["name"]
            args = tc.get("args") or {}
            call_id = tc.get("id", f"call_{step}")
            _emit_event(config, {"type": "tool_call", "name": name, "args": args, "step": step + 1})
            t_call = time.perf_counter()
            tool_fn = tool_map.get(name)
            if tool_fn is None:
                output = f"未知工具: {name}"
                status = "error"
            else:
                try:
                    output = str(await asyncio.to_thread(tool_fn.invoke, args))
                    status = "ok"
                except Exception as exc:
                    output = f"工具执行失败: {exc}"
                    status = "error"
            dur_ms = round((time.perf_counter() - t_call) * 1000.0, 1)
            entry = {
                "name": name,
                "args": args,
                "result": output[:500],
                "status": status,
                "duration_ms": dur_ms,
                "step": step + 1,
            }
            calls_log.append(entry)
            tool_history.append({"kind": "tool", "tool_call_id": call_id, "content": output[:1500]})
            _emit_event(config, {"type": "tool_result", **entry})
            result_lines.append(f"- [Step {step + 1}] `{name}({json.dumps(args, ensure_ascii=False)})` → {output}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        next_step = step + 1
        total_tool_ms = float(state.get("tool_ms", 0.0)) + elapsed_ms
        if next_step >= MAX_TOOL_STEPS:
            _emit_event(
                config,
                {
                    "type": "node_end",
                    "node": "tool_loop",
                    "label": "ReAct 多步工具规划",
                    "duration_ms": round(total_tool_ms, 1),
                    "summary": f"完成 {len(calls_log)} 次工具调用",
                },
            )

        return {
            "tool_step": next_step,
            "pending_tool_calls": [],
            "tool_calls_log": calls_log,
            "tool_history": tool_history,
            "tool_context": "\n".join(result_lines),
            "tool_ms": total_tool_ms,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "workflow_log": [f"[ToolExecutor:step{next_step}] ran {len(state.get('pending_tool_calls') or [])} tool(s)"],
        }

    async def response_generator_node(state: MemGraphState, config: RunnableConfig) -> Dict[str, Any]:
        _emit_event(config, {"type": "node_start", "node": "response_generator", "label": "流式回复生成"})
        _emit_event(config, {"type": "status", "text": "正在综合记忆与图谱上下文生成回复..."})
        t0 = time.perf_counter()
        messages = _build_dialogue_messages(state)
        streaming = bool(config and config.get("configurable", {}).get("event_queue") is not None)

        llm = get_llm_client(temperature=0.7, top_p=0.9, streaming=streaming)
        full_reply = ""
        ttft_ms = 0.0
        prompt_t = 0
        comp_t = 0
        aborted = False

        if streaming:
            async for chunk in llm.astream(messages):
                if _is_cancelled(config):
                    aborted = True
                    break
                c_in, c_out = extract_token_usage(chunk)
                if c_in:
                    prompt_t = c_in
                if c_out:
                    comp_t = c_out
                token = chunk.content if isinstance(chunk.content, str) else ""
                if token:
                    if ttft_ms == 0.0:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    full_reply += token
                    _emit_event(config, {"type": "token", "text": token})
        else:
            resp = await llm.ainvoke(messages)
            full_reply = str(resp.content).strip()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            prompt_t, comp_t = extract_token_usage(resp)

        reply = full_reply.strip() or ("（已中止生成）" if aborted else "抱歉，我暂时无法生成回复。")
        gen_s = time.perf_counter() - t0
        gen_ms = round(gen_s * 1000.0, 1)

        if prompt_t == 0:
            prompt_t = estimate_tokens("".join(str(m.content) for m in messages))
        if comp_t == 0:
            comp_t = estimate_tokens(reply)

        metrics_registry.record_llm_call(
            gen_s,
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            ttft_ms=ttft_ms,
        )
        _emit_event(
            config,
            {
                "type": "node_end",
                "node": "response_generator",
                "label": "流式回复生成",
                "duration_ms": gen_ms,
                "summary": "已中止" if aborted else f"TTFT {round(ttft_ms)}ms · {comp_t} tok",
            },
        )
        return {
            "assistant_reply": reply,
            "generation_ms": gen_ms,
            "ttft_ms": ttft_ms,
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "workflow_log": [f"[Generator] chars={len(reply)} aborted={aborted} ({gen_ms:.0f}ms)"],
        }

    graph = StateGraph(MemGraphState)
    graph.add_node("intent_emotion", intent_emotion_node)
    graph.add_node("memory_retrieval", memory_retrieval_node)
    graph.add_node("tool_planner", tool_planner_node)
    graph.add_node("tool_executor", tool_executor_node)
    graph.add_node("response_generator", response_generator_node)

    # Parallel fan-out -> fan-in -> Multi-step ReAct Tool Loop -> Streaming Response
    graph.add_edge(START, "intent_emotion")
    graph.add_edge(START, "memory_retrieval")
    graph.add_edge("intent_emotion", "tool_planner")
    graph.add_edge("memory_retrieval", "tool_planner")
    graph.add_conditional_edges(
        "tool_planner",
        route_after_planner,
        {
            "tool_executor": "tool_executor",
            "response_generator": "response_generator",
        },
    )
    graph.add_edge("tool_executor", "tool_planner")
    graph.add_edge("response_generator", END)

    return graph.compile(checkpointer=checkpointer)


def _build_dialogue_messages(state: MemGraphState) -> list:
    """Assemble Token-Budget-managed SystemMessage + History + Current UserMessage."""
    sections, trimmed_history, _ = _token_budget.trim_sections(
        persona=get_dialogue_prompt(),
        profile_context=state.get("profile_context", ""),
        working_memory_text=state.get("working_memory_text", ""),
        graph_context=state.get("graph_context", ""),
        memory_context=state.get("memory_context", ""),
        tool_context=state.get("tool_context", ""),
        history=state.get("conversation_history") or [],
        current_user_message=state["user_message"],
    )

    context_parts: List[str] = []
    if sections["profile"]:
        context_parts.append(sections["profile"])
    if sections["working_memory"]:
        context_parts.append(f"跨会话工作记忆：\n{sections['working_memory']}")
    if state.get("emotion_summary"):
        context_parts.append(f"用户当前情绪：{state['emotion_summary']}")
    if sections["graph"]:
        context_parts.append(f"知识图谱多跳关系路径：\n{sections['graph']}")
    if sections["rag"]:
        context_parts.append(f"Hybrid RAG 召回的高置信长期记忆：\n{sections['rag']}")
    if sections["tools"]:
        context_parts.append(f"ReAct 工具循环真实返回结果：\n{sections['tools']}")

    system_text = sections["persona"]
    if context_parts:
        system_text += "\n\n---\n【系统上下文】\n" + "\n\n".join(context_parts)

    messages: list = [SystemMessage(content=system_text)]
    for msg in trimmed_history:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    image_data = state.get("image_data")
    if image_data:
        img_url = image_data if image_data.startswith("data:image") else f"data:image/png;base64,{image_data}"
        messages.append(
            HumanMessage(
                content=[
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": state["user_message"]},
                ]
            )
        )
    else:
        messages.append(HumanMessage(content=state["user_message"]))
    return messages


# ================================================================
# Graph 2: Durable LangGraph HITL Memory Governance (`interrupt`)
# ================================================================


class MemoryReviewState(TypedDict):
    review_id: str
    user_id: str
    candidate_content: str
    reason: str
    sensitivity_type: str
    category: str
    emotion: str
    emotion_intensity: float
    importance: float
    temporal_data: Dict[str, Any]
    decision: Optional[str]
    edited_content: Optional[str]
    stored_memory_id: Optional[str]


class MemoryGovernanceGraph:
    """LangGraph `interrupt()` + Durable `PostgresSaver`/`MemorySaver` + `Command(resume=...)`."""

    def __init__(
        self,
        memory_manager: MemoryManager,
        knowledge_graph: Optional[KnowledgeGraphStore] = None,
        checkpointer: Optional[Any] = None,
        checkpointer_backend: str = "memory",
    ) -> None:
        self.memory_manager = memory_manager
        self.knowledge_graph = knowledge_graph
        self.checkpointer = checkpointer if checkpointer is not None else MemorySaver()
        self.checkpointer_backend = checkpointer_backend
        self.graph = self._build()

    def _build(self):
        mm = self.memory_manager
        kg = self.knowledge_graph

        def request_approval_node(state: MemoryReviewState) -> Dict[str, Any]:
            human_response = interrupt(
                {
                    "review_id": state["review_id"],
                    "user_id": state["user_id"],
                    "candidate_content": state["candidate_content"],
                    "sensitivity_type": state["sensitivity_type"],
                    "reason": state["reason"],
                }
            )
            decision = str((human_response or {}).get("decision", "reject")).lower()
            edited = (human_response or {}).get("edited_content")
            return {"decision": decision, "edited_content": edited}

        def commit_or_discard_node(state: MemoryReviewState) -> Dict[str, Any]:
            decision = state.get("decision", "reject")
            final_content = (state.get("edited_content") or state["candidate_content"]).strip()
            if decision == "approve" and final_content:
                stored, _, _ = mm.reconcile_and_store_memory(
                    user_id=state["user_id"],
                    content=final_content,
                    category=MemoryCategory.from_string(state["category"]),
                    emotion=EmotionType.from_string(state["emotion"]),
                    emotion_intensity=float(state["emotion_intensity"]),
                    importance=float(state["importance"]),
                    temporal_data=state.get("temporal_data") or {},
                    knowledge_graph=kg,
                )
                if kg is not None:
                    triples = extract_triples_rule_based(final_content)
                    if triples:
                        kg.upsert_triples(state["user_id"], triples, source_memory_id=stored.id)
                mm.mark_review_resolved(state["review_id"], "approved", final_content=final_content)
                return {"stored_memory_id": stored.id}
            mm.mark_review_resolved(state["review_id"], "rejected")
            return {"stored_memory_id": None}

        builder = StateGraph(MemoryReviewState)
        builder.add_node("request_approval", request_approval_node)
        builder.add_node("commit_or_discard", commit_or_discard_node)
        builder.add_edge(START, "request_approval")
        builder.add_edge("request_approval", "commit_or_discard")
        builder.add_edge("commit_or_discard", END)
        return builder.compile(checkpointer=self.checkpointer)

    def submit_sensitive_candidate(
        self,
        user_id: str,
        candidate_content: str,
        reason: str,
        sensitivity_type: str,
        category: MemoryCategory,
        emotion: EmotionType,
        emotion_intensity: float,
        importance: float,
        temporal_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        review = self.memory_manager.create_pending_review(
            user_id=user_id,
            thread_id="pending",
            candidate_content=candidate_content,
            reason=reason,
            sensitivity_type=sensitivity_type,
            category=category,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            importance=importance,
            temporal_data=temporal_data,
        )
        review_id = review["id"]
        init_state: MemoryReviewState = {
            "review_id": review_id,
            "user_id": user_id,
            "candidate_content": candidate_content,
            "reason": reason,
            "sensitivity_type": sensitivity_type,
            "category": category.value,
            "emotion": emotion.value,
            "emotion_intensity": emotion_intensity,
            "importance": importance,
            "temporal_data": temporal_data,
            "decision": None,
            "edited_content": None,
            "stored_memory_id": None,
        }
        config = {"configurable": {"thread_id": review_id}}
        self.graph.invoke(init_state, config=config)
        return review

    def resolve_review(
        self,
        review_id: str,
        decision: str,
        edited_content: Optional[str] = None,
    ) -> Dict[str, Any]:
        decision_norm = decision.strip().lower()
        if decision_norm not in ("approve", "reject"):
            raise ValueError("decision 必须是 approve 或 reject")

        review = self.memory_manager.get_review(review_id)
        if not review:
            raise KeyError(f"Review '{review_id}' not found")
        if review["status"] != "pending":
            return {"ok": True, "status": review["status"], "stored_memory_id": None, "resumed_checkpoint": False}

        config = {"configurable": {"thread_id": review_id}}
        snapshot = self.graph.get_state(config)

        if snapshot and snapshot.next:
            result = self.graph.invoke(
                Command(resume={"decision": decision_norm, "edited_content": edited_content}),
                config=config,
            )
            return {
                "ok": True,
                "status": "approved" if decision_norm == "approve" else "rejected",
                "stored_memory_id": result.get("stored_memory_id"),
                "resumed_checkpoint": True,
                "checkpointer": self.checkpointer_backend,
            }

        final_content = (edited_content or review["candidate_content"]).strip()
        stored_id = None
        if decision_norm == "approve" and final_content:
            stored, _, _ = self.memory_manager.reconcile_and_store_memory(
                user_id=review["user_id"],
                content=final_content,
                category=MemoryCategory.from_string(review["category"]),
                emotion=EmotionType.from_string(review["emotion"]),
                emotion_intensity=float(review["emotion_intensity"]),
                importance=float(review["importance"]),
                temporal_data=review.get("temporal_data") or {},
                knowledge_graph=self.knowledge_graph,
            )
            stored_id = stored.id
            self.memory_manager.mark_review_resolved(review_id, "approved", final_content=final_content)
        else:
            self.memory_manager.mark_review_resolved(review_id, "rejected")

        return {
            "ok": True,
            "status": "approved" if decision_norm == "approve" else "rejected",
            "stored_memory_id": stored_id,
            "resumed_checkpoint": False,
            "checkpointer": self.checkpointer_backend,
        }


# ================================================================
# Consolidated Post-Turn Memory + GraphRAG + Contradiction Evolution
# ================================================================


async def process_post_turn_memory(
    user_id: str,
    user_message: str,
    assistant_reply: str,
    emotion_analysis: Dict[str, Any],
    memory_manager: MemoryManager,
    working_memory_store: WorkingMemoryStore,
    profile_manager: ProfileManager,
    knowledge_graph: KnowledgeGraphStore,
    governance: MemoryGovernanceGraph,
) -> Dict[str, Any]:
    """Single LLM extraction -> Working Memory + Profile + Contradiction Evolution + GraphRAG + HITL."""
    temporal = TemporalExtractor.extract_from_text(user_message)
    temporal_dict = (
        temporal.to_dict() if (temporal.event_time or temporal.time_context or temporal.recurrence) else {}
    )
    emotion_enum = EmotionType.from_string(str(emotion_analysis.get("current_emotion", "neutral")))
    emotion_intensity = float(emotion_analysis.get("emotion_intensity", 0.4))

    current_wm = working_memory_store.load(user_id)
    current_wm_text = current_wm["summary"] or "（空）"

    extracted: Dict[str, Any] = {}
    llm_for_judge = None
    t0 = time.perf_counter()
    try:
        llm = get_llm_client(temperature=0.0, use_thinking=False, timeout=20.0)
        llm_for_judge = llm
        prompt = TURN_EXTRACTION_PROMPT.format(
            current_wm=current_wm_text[:400],
            user_msg=user_message[:1200],
            assistant_reply=assistant_reply[:1000],
        )
        resp = await llm.ainvoke([HumanMessage(content=prompt)])
        p_t, c_t = extract_token_usage(resp)
        metrics_registry.record_llm_call(time.perf_counter() - t0, prompt_tokens=p_t, completion_tokens=c_t)
        extracted = json.loads(_strip_json_fences(str(resp.content)))
    except Exception as exc:
        logger.warning("[MemoryConsolidation] LLM extraction fallback: %s", exc)
        metrics_registry.record_llm_call(time.perf_counter() - t0, error=True)
        extracted = {}

    # 1. Working memory update
    wm_data = extracted.get("working_memory")
    if isinstance(wm_data, dict) and (wm_data.get("summary") or wm_data.get("open_topics")):
        await asyncio.to_thread(
            working_memory_store.save,
            user_id,
            str(wm_data.get("summary") or current_wm["summary"]),
            list(wm_data.get("open_topics") or current_wm["open_topics"]),
            emotion_enum.value,
        )
    else:
        await asyncio.to_thread(
            update_working_memory_rule_based, working_memory_store, user_id, user_message, emotion_enum.value
        )

    # 2. User profile update
    profile_patch = extracted.get("profile_patch")
    if not isinstance(profile_patch, dict) or not profile_patch:
        profile_patch = rule_based_profile_patch(user_message)
    if profile_patch:
        def _apply_profile():
            prof = profile_manager.get_profile(user_id) or UserProfile(user_id=user_id)
            changed = apply_dotted_patch(prof, profile_patch)
            if changed:
                prof.version += 1
                profile_manager.save_profile(prof)

        await asyncio.to_thread(_apply_profile)

    # 3. Long-term facts + Contradiction Evolution + HITL Sensitivity Gate
    raw_facts = extracted.get("facts")
    candidates: List[Dict[str, Any]] = []
    if isinstance(raw_facts, list):
        for item in raw_facts[:5]:
            if isinstance(item, dict) and str(item.get("content", "")).strip():
                candidates.append(item)
            elif isinstance(item, str) and len(item.strip()) >= 4:
                candidates.append({"content": item.strip(), "category": "fact"})

    if not candidates:
        sens_raw = detect_sensitivity(user_message)
        if sens_raw.is_sensitive:
            candidates.append(
                {
                    "content": user_message.strip()[:200],
                    "category": "fact",
                    "importance": 0.8,
                    "sensitive": True,
                    "sensitivity_reason": sens_raw.reason,
                }
            )

    stored_ids: List[str] = []
    pending_reviews: List[Dict[str, Any]] = []
    evolutions: List[Dict[str, Any]] = []

    for fact in candidates:
        content = str(fact.get("content", "")).strip()
        if len(content) < 4:
            continue
        category = MemoryCategory.from_string(str(fact.get("category", "fact")))
        imp = float(fact["importance"]) if fact.get("importance") is not None else None
        sens = detect_sensitivity(
            content,
            llm_flagged=bool(fact.get("sensitive", False)),
            llm_reason=str(fact.get("sensitivity_reason", "")),
        )
        if sens.is_sensitive:
            review = await asyncio.to_thread(
                governance.submit_sensitive_candidate,
                user_id,
                content,
                sens.reason,
                sens.sensitivity_type,
                category,
                emotion_enum,
                emotion_intensity,
                imp if imp is not None else 0.78,
                temporal_dict,
            )
            pending_reviews.append(review)
        else:
            mem, action, superseded_id = await asyncio.to_thread(
                memory_manager.reconcile_and_store_memory,
                user_id,
                content,
                category,
                emotion_enum,
                emotion_intensity,
                imp,
                temporal_dict,
                llm_for_judge,
                knowledge_graph,
            )
            stored_ids.append(mem.id)
            if action in ("SUPERSEDE", "UPDATE"):
                evolutions.append(
                    {
                        "action": action,
                        "memory_id": mem.id,
                        "superseded_id": superseded_id,
                        "content": mem.content,
                    }
                )

    # 4. GraphRAG Triples Persistence (skip sensitive user messages until approved!)
    triples_added = 0
    if not pending_reviews:
        raw_triples = extracted.get("triples")
        triples_to_store = (
            [t for t in raw_triples if isinstance(t, dict)]
            if isinstance(raw_triples, list) and raw_triples
            else extract_triples_rule_based(user_message)
        )
        if triples_to_store:
            primary_mid = stored_ids[0] if stored_ids else None
            triples_added = await asyncio.to_thread(
                knowledge_graph.upsert_triples, user_id, triples_to_store, primary_mid
            )

    return {
        "stored_memory_ids": stored_ids,
        "pending_reviews": pending_reviews,
        "evolutions": evolutions,
        "triples_added": triples_added,
    }


# ================================================================
# Streaming Workflow Runner
# ================================================================


async def run_memgraph_streaming(
    workflow,
    governance: MemoryGovernanceGraph,
    memory_manager: MemoryManager,
    working_memory_store: WorkingMemoryStore,
    profile_manager: ProfileManager,
    knowledge_graph: KnowledgeGraphStore,
    observability_store: ObservabilityStore,
    user_id: str,
    user_message: str,
    conversation_id: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    image_data: Optional[str] = None,
    cancel_event: Optional[asyncio.Event] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Execute the compiled LangGraph workflow and stream live DAG + Token + HITL SSE events."""
    t_start = time.perf_counter()
    trace = AgentTraceRecord(
        user_id=user_id,
        conversation_id=conversation_id,
        model=str(get_active_model_config()["model"]),
    )
    event_queue: asyncio.Queue = asyncio.Queue()
    yield {"type": "status", "text": "并行执行意图分析与 3-Way GraphRAG 检索..."}

    initial_state: MemGraphState = {
        "user_id": user_id,
        "conversation_id": conversation_id,
        "user_message": user_message,
        "conversation_history": conversation_history or [],
        "image_data": image_data,
        "trace_id": trace.trace_id,
        "intent": "chat",
        "emotion_analysis": {},
        "emotion_summary": "",
        "expanded_queries": [],
        "intent_ms": 0.0,
        "retrieved_memories": [],
        "memory_context": "",
        "graph_context": "",
        "graph_triples": [],
        "working_memory_text": "",
        "profile_context": "",
        "retrieval_ms": 0.0,
        "tool_step": 0,
        "tool_history": [],
        "pending_tool_calls": [],
        "tool_calls_log": [],
        "tool_context": "",
        "tool_ms": 0.0,
        "assistant_reply": "",
        "generation_ms": 0.0,
        "ttft_ms": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "workflow_log": [],
    }

    graph_error: List[Optional[Exception]] = [None]
    final_state_holder: List[Optional[Dict[str, Any]]] = [None]
    thread_id = conversation_id or f"turn_{trace.trace_id}"

    async def _run_graph():
        try:
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "event_queue": event_queue,
                    "cancel_event": cancel_event,
                },
                "run_name": "memgraph_v3_multi_agent_turn",
                "metadata": {"user_id": user_id, "trace_id": trace.trace_id},
            }
            final_state_holder[0] = await workflow.ainvoke(initial_state, config=config)
        except Exception as exc:
            graph_error[0] = exc
        finally:
            await event_queue.put(None)

    graph_task = asyncio.create_task(_run_graph())

    try:
        while True:
            ev = await asyncio.wait_for(event_queue.get(), timeout=120.0)
            if ev is None:
                break
            yield ev

        await graph_task
        if graph_error[0] is not None:
            raise graph_error[0]

        result = final_state_holder[0] or {}
        reply = str(result.get("assistant_reply", "")).strip() or "抱歉，我暂时无法回复。"
        was_cancelled = bool(cancel_event is not None and cancel_event.is_set())

        trace.intent = str(result.get("intent", "chat"))
        trace.intent_ms = float(result.get("intent_ms", 0.0))
        trace.retrieval_ms = float(result.get("retrieval_ms", 0.0))
        trace.tool_ms = float(result.get("tool_ms", 0.0))
        trace.generation_ms = float(result.get("generation_ms", 0.0))
        trace.ttft_ms = float(result.get("ttft_ms", 0.0))
        trace.retrieved_count = len(result.get("retrieved_memories") or [])
        trace.tool_calls = list(result.get("tool_calls_log") or [])
        trace.prompt_tokens = int(result.get("prompt_tokens", 0))
        trace.completion_tokens = int(result.get("completion_tokens", 0))
        trace.total_ms = (time.perf_counter() - t_start) * 1000.0
        trace.status = "cancelled" if was_cancelled else "ok"

        yield {"type": "reply", "text": reply}
        yield {"type": "trace", "trace": trace.to_dict()}

        if not was_cancelled:
            try:
                mem_outcome = await asyncio.wait_for(
                    process_post_turn_memory(
                        user_id=user_id,
                        user_message=user_message,
                        assistant_reply=reply,
                        emotion_analysis=result.get("emotion_analysis") or {},
                        memory_manager=memory_manager,
                        working_memory_store=working_memory_store,
                        profile_manager=profile_manager,
                        knowledge_graph=knowledge_graph,
                        governance=governance,
                    ),
                    timeout=25.0,
                )
                if mem_outcome["pending_reviews"]:
                    yield {"type": "memory_review", "reviews": mem_outcome["pending_reviews"]}
                if mem_outcome["evolutions"] or mem_outcome["triples_added"]:
                    yield {
                        "type": "memory_evolution",
                        "evolutions": mem_outcome["evolutions"],
                        "triples_added": mem_outcome["triples_added"],
                    }
            except Exception as exc:
                logger.warning("[PostTurnMemory] skipped/failed: %s", exc)

        await asyncio.to_thread(observability_store.save_trace, trace)
    except asyncio.TimeoutError:
        trace.status = "timeout"
        trace.error = "Workflow execution timed out"
        trace.total_ms = (time.perf_counter() - t_start) * 1000.0
        await asyncio.to_thread(observability_store.save_trace, trace)
        yield {"type": "error", "text": "回复生成超时，请稍后重试"}
    except Exception as exc:
        logger.error("[MemGraphWorkflow] failed: %s", exc, exc_info=True)
        trace.status = "error"
        trace.error = str(exc)
        trace.total_ms = (time.perf_counter() - t_start) * 1000.0
        await asyncio.to_thread(observability_store.save_trace, trace)
        yield {"type": "error", "text": str(exc)}
