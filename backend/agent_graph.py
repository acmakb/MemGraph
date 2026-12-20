"""MemGraph LangGraph Multi-Agent Orchestration & HITL Memory Governance.

Architecture:
1. Conversational Workflow (`build_memgraph_workflow`):
             START
            /     \\
           v       v
    intent_emotion  memory_retrieval     <-- True parallel LangGraph superstep
            \\     /
             v   v
          tool_planner                   <-- Agentic RAG & Tool Calling (bind_tools)
           /       \\
    (tools)         (direct)
       v               \\
  tool_executor         |
       \\               /
        v             v
       response_generator                <-- Streaming tokens + TTFT/token metrics
               |
               v
              END

2. Memory Governance Subgraph (`MemoryGovernanceGraph`):
   Uses LangGraph `interrupt()` + `MemorySaver` Checkpointer + `Command(resume=...)`
   to pause persistence of sensitive/PII candidate memories until user approval.
"""

from __future__ import annotations

import asyncio
import json
import logging
import operator
import os
import re
import time
from typing import Annotated, Any, AsyncGenerator, Dict, List, Optional, TypedDict

from agent_tools import build_user_tools
from conversation_store import ConversationStore
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from llm_config import get_llm_client
from memory_manager import EmotionAnalyzer, EmotionType, MemoryCategory, MemoryManager
from model_config import get_active_model_config
from observability import (
    AgentTraceRecord,
    ObservabilityStore,
    estimate_tokens,
    extract_token_usage,
    metrics_registry,
)
from sensitivity_guard import detect_sensitivity
from temporal_metadata import TemporalExtractor
from todo_store import TodoStore
from user_profile import ProfileManager, UserProfile, apply_dotted_patch, rule_based_profile_patch
from working_memory import WorkingMemoryStore, update_working_memory_rule_based

logger = logging.getLogger(__name__)

# ================================================================
# System Prompts & Custom Prompt Persistence
# ================================================================

DEFAULT_ASSISTANT_PROMPT = """你是 MemGraph，一个具备多层长期记忆与工具调用能力的智能个人助手。

核心工作准则：
1. **记忆忠实性**：仅引用检索上下文与用户档案中明确存在的事实，严禁编造或脑补未记录的细节。如果不确定，请坦诚说明。
2. **上下文连贯性**：自然结合用户的长期记忆、跨会话工作记忆、结构化档案卡与近期情绪状态，给出有针对性、结构清晰的回答。
3. **工具协作**：当工具执行返回了结果（如创建/查询待办、更新档案、检索记忆），请直接基于真实工具输出清晰告知用户。
4. **安全关怀**：如果用户表达自伤或轻生倾向，必须第一时间恳切建议其联系身边信任的人或拨打心理援助热线（如 400-161-9995 / 12356）。

回复风格：专业、清晰、自然、简洁高效，根据用户情绪适度共情，避免冗长空洞的套话。"""

INTENT_EMOTION_PROMPT = """你是多 Agent 系统的意图路由与情绪识别节点。分析用户消息并输出严格 JSON：

字段要求：
- intent: 必须是以下之一：
  - "tool_task": 用户要求创建/查看/完成待办、提醒、任务清单、修改个人档案，或明确要求查询/总结历史对话
  - "memory_query": 用户在询问关于自己过去说过的事情、偏好、经历、记忆
  - "chat": 日常问答、讨论、咨询或情绪倾诉
- current_emotion: 英文标签（happy/sad/anxious/angry/lonely/excited/fearful/grateful/hopeful/stressed/relieved/neutral）
- emotion_intensity: 0.0 到 1.0 浮点数
- emotion_summary: 30字以内简洁中文描述
- expanded_queries: 数组，包含 1-2 个适合检索长期记忆的改写查询（尽量简洁、去除口语废话）

只输出 JSON，不要解释：
{"intent":"chat","current_emotion":"neutral","emotion_intensity":0.3,"emotion_summary":"...","expanded_queries":["..."]}"""

TURN_EXTRACTION_PROMPT = """你是 MemGraph 的记忆治理与结构化抽取引擎。请从下面一轮对话中一次性提取：
1. facts：值得长期记住的客观事实、偏好、目标、事件或情绪（仅提取用户明确说出的内容，禁止推测和提取寒暄；无新信息返回 []）。
   每条 fact 需标记 sensitive（是否包含手机号、证件号、家庭住址、银行卡、密码/密钥、具体薪资负债、疾病诊断等敏感隐私）和 sensitivity_reason。
2. profile_patch：适合更新到用户结构化档案卡的字段（键为路径如 "identity.name", "identity.age", "identity.occupation", "identity.location", "identity.education", "preferences.hobbies", "preferences.goals", "emotional_profile.recent_mood_trend"；无更新返回 {}）。
3. working_memory：更新后的跨对话短期工作记忆摘要（<=150字）和最多 5 个待跟进 open_topics。

当前工作记忆：{current_wm}
最新对话：
用户：{user_msg}
助手：{assistant_reply}

严格输出 JSON：
{{
  "facts": [
    {{"content": "用户在南京读计算机研究生", "category": "fact", "importance": 0.85, "sensitive": false, "sensitivity_reason": ""}}
  ],
  "profile_patch": {{"identity.location": "南京"}},
  "working_memory": {{"summary": "...", "open_topics": ["..."]}}
}}"""

_TOOL_HINT_PATTERN = re.compile(
    r"(待办|todo|任务|提醒|清单|记一下|完成了|划掉|档案|画像|改一下我的|更新我的|总结.*对话|回顾.*聊了|查一下.*记忆)",
    re.IGNORECASE,
)

_custom_prompt: Optional[str] = None
_prompt_config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_config.json")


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

    # Intent & Emotion Agent output
    intent: str
    emotion_analysis: Dict[str, Any]
    emotion_summary: str
    expanded_queries: List[str]
    intent_ms: float

    # Memory Retrieval Agent output
    retrieved_memories: List[Dict[str, Any]]
    memory_context: str
    working_memory_text: str
    profile_context: str
    retrieval_ms: float

    # Tool Planner / Executor output
    pending_tool_calls: List[Dict[str, Any]]
    tool_calls_log: List[Dict[str, Any]]
    tool_context: str
    tool_ms: float

    # Response Generator output
    assistant_reply: str
    generation_ms: float
    ttft_ms: float

    # Accumulated token counters & logs (reducers for parallel branches!)
    prompt_tokens: Annotated[int, operator.add]
    completion_tokens: Annotated[int, operator.add]
    workflow_log: Annotated[List[str], operator.add]


def build_memgraph_workflow(
    memory_manager: MemoryManager,
    working_memory_store: WorkingMemoryStore,
    profile_manager: ProfileManager,
    todo_store: TodoStore,
    conversation_store: Optional[ConversationStore] = None,
):
    """Build and compile the true parallel LangGraph multi-agent workflow."""

    async def intent_emotion_node(state: MemGraphState, config: RunnableConfig) -> Dict[str, Any]:
        t0 = time.perf_counter()
        user_msg = state["user_message"]
        prompt_t = 0
        comp_t = 0

        try:
            llm = get_llm_client(temperature=0.0, use_thinking=False, timeout=15.0)
            resp = await llm.ainvoke(
                [
                    SystemMessage(content=INTENT_EMOTION_PROMPT),
                    HumanMessage(content=f"用户消息：{user_msg}"),
                ]
            )
            prompt_t, comp_t = extract_token_usage(resp)
            metrics_registry.record_llm_call(
                time.perf_counter() - t0, prompt_tokens=prompt_t, completion_tokens=comp_t
            )
            parsed = json.loads(_strip_json_fences(str(resp.content)))
            intent = str(parsed.get("intent", "chat"))
            if intent not in ("chat", "tool_task", "memory_query"):
                intent = "chat"
            emotion_label = EmotionType.from_string(str(parsed.get("current_emotion", "neutral"))).value
            intensity = float(parsed.get("emotion_intensity", 0.3))
            emotion_summary = str(parsed.get("emotion_summary", ""))
            expanded = [
                str(q).strip()
                for q in (parsed.get("expanded_queries") or [])
                if str(q).strip() and str(q).strip() != user_msg.strip()
            ][:2]
        except Exception as exc:
            logger.warning("[IntentEmotionNode] LLM fallback to rule analyzer: %s", exc)
            metrics_registry.record_llm_call(time.perf_counter() - t0, error=True)
            emo, intensity = EmotionAnalyzer.analyze(user_msg)
            emotion_label = emo.value
            emotion_summary = f"情绪：{emo.value}（强度 {intensity:.1f}）"
            intent = "tool_task" if _TOOL_HINT_PATTERN.search(user_msg) else "chat"
            expanded = []

        # Ensure obvious tool intents are caught even if LLM under-classified
        if intent == "chat" and _TOOL_HINT_PATTERN.search(user_msg):
            intent = "tool_task"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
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
        t0 = time.perf_counter()
        user_id = state["user_id"]
        user_msg = state["user_message"]

        def _fetch():
            wm_text = working_memory_store.format_for_prompt(user_id)
            profile = profile_manager.get_profile(user_id)
            prof_ctx = profile.to_prompt_context() if profile else ""
            hits = memory_manager.search_memories_explained(
                user_id=user_id,
                query=user_msg,
                limit=8,
                mode="hybrid_rerank",
            )
            return wm_text, prof_ctx, hits

        wm_text, prof_ctx, hits = await asyncio.to_thread(_fetch)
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
        if retrieved:
            lines = []
            layer_tag = {1: "核心", 2: "重要", 3: "常规"}
            for item in retrieved:
                ltag = layer_tag.get(item["layer"], "常规")
                lines.append(f"- [{ltag}|score={item['scores'].get('final', 0):.2f}] {item['content']}")
            memory_context = "\n".join(lines)
        else:
            memory_context = ""

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "retrieved_memories": retrieved,
            "memory_context": memory_context,
            "working_memory_text": wm_text,
            "profile_context": prof_ctx,
            "retrieval_ms": elapsed_ms,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "workflow_log": [f"[HybridRAG] recalled={len(retrieved)} profile={'Y' if prof_ctx else 'N'} ({elapsed_ms:.0f}ms)"],
        }

    async def tool_planner_node(state: MemGraphState, config: RunnableConfig) -> Dict[str, Any]:
        """Agentic RAG + Tool Router node: runs second-pass query expansion or binds tools."""
        t0 = time.perf_counter()
        user_id = state["user_id"]
        intent = state.get("intent", "chat")
        expanded = state.get("expanded_queries") or []
        retrieved = list(state.get("retrieved_memories") or [])
        memory_context = state.get("memory_context", "")

        # If intent node produced query rewrites and initial recall was sparse, run expanded Hybrid RAG!
        if expanded and (intent == "memory_query" or len(retrieved) < 3):
            def _expanded_search():
                return memory_manager.search_memories_explained(
                    user_id=user_id,
                    query=state["user_message"],
                    queries=[state["user_message"], *expanded],
                    limit=8,
                    mode="hybrid_rerank",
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

        if intent != "tool_task":
            return {
                "retrieved_memories": retrieved,
                "memory_context": memory_context,
                "pending_tool_calls": [],
                "tool_calls_log": [],
                "tool_context": "",
                "tool_ms": (time.perf_counter() - t0) * 1000.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "workflow_log": ["[ToolPlanner] direct response path"],
            }

        _emit_event(config, {"type": "status", "text": "Agent 正在规划并调用工具..."})
        tools = build_user_tools(
            user_id=user_id,
            memory_manager=memory_manager,
            profile_manager=profile_manager,
            todo_store=todo_store,
            conversation_store=conversation_store,
        )
        prompt_t = 0
        comp_t = 0
        pending_calls: List[Dict[str, Any]] = []
        try:
            llm = get_llm_client(temperature=0.0, use_thinking=False, timeout=20.0).bind_tools(tools)
            planner_messages = [
                SystemMessage(
                    content=(
                        "你是 MemGraph 的工具规划 Agent。如果用户请求涉及待办事项管理、档案更新/查询、"
                        "长期记忆深度检索或对话回顾，请调用最合适的工具；如果无需调用工具则直接回复无需调用。"
                    )
                ),
                HumanMessage(content=state["user_message"]),
            ]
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
                        "id": tc.get("id") or f"call_{idx}",
                        "name": tc.get("name", ""),
                        "args": tc.get("args") or {},
                    }
                )
        except Exception as exc:
            logger.warning("[ToolPlanner] bind_tools failed, skipping tools: %s", exc)
            metrics_registry.record_llm_call(time.perf_counter() - t0, error=True)

        return {
            "retrieved_memories": retrieved,
            "memory_context": memory_context,
            "pending_tool_calls": pending_calls,
            "tool_calls_log": [],
            "tool_context": "",
            "tool_ms": (time.perf_counter() - t0) * 1000.0,
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "workflow_log": [f"[ToolPlanner] planned={len(pending_calls)} tool(s)"],
        }

    def route_after_planner(state: MemGraphState) -> str:
        return "tool_executor" if state.get("pending_tool_calls") else "response_generator"

    async def tool_executor_node(state: MemGraphState, config: RunnableConfig) -> Dict[str, Any]:
        t0 = time.perf_counter()
        user_id = state["user_id"]
        tools = build_user_tools(
            user_id=user_id,
            memory_manager=memory_manager,
            profile_manager=profile_manager,
            todo_store=todo_store,
            conversation_store=conversation_store,
        )
        tool_map = {t.name: t for t in tools}

        calls_log: List[Dict[str, Any]] = []
        result_lines: List[str] = []

        for tc in state.get("pending_tool_calls") or []:
            name = tc["name"]
            args = tc.get("args") or {}
            _emit_event(config, {"type": "tool_call", "name": name, "args": args})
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
                "result": output[:400],
                "status": status,
                "duration_ms": dur_ms,
            }
            calls_log.append(entry)
            _emit_event(config, {"type": "tool_result", **entry})
            result_lines.append(f"- 工具 `{name}({json.dumps(args, ensure_ascii=False)})` 返回：{output}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prev_tool_ms = float(state.get("tool_ms", 0.0))
        return {
            "tool_calls_log": calls_log,
            "tool_context": "\n".join(result_lines),
            "tool_ms": prev_tool_ms + elapsed_ms,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "workflow_log": [f"[ToolExecutor] executed {len(calls_log)} tool(s) ({elapsed_ms:.0f}ms)"],
        }

    async def response_generator_node(state: MemGraphState, config: RunnableConfig) -> Dict[str, Any]:
        _emit_event(config, {"type": "status", "text": "正在综合记忆与上下文生成回复..."})
        t0 = time.perf_counter()
        messages = _build_dialogue_messages(state)
        streaming = bool(config and config.get("configurable", {}).get("event_queue") is not None)

        llm = get_llm_client(temperature=0.7, top_p=0.9, streaming=streaming)
        full_reply = ""
        ttft_ms = 0.0
        prompt_t = 0
        comp_t = 0

        if streaming:
            async for chunk in llm.astream(messages):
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

        reply = full_reply.strip() or "抱歉，我暂时无法生成回复，请稍后重试。"
        gen_s = time.perf_counter() - t0
        gen_ms = gen_s * 1000.0

        # Fallback token estimate if provider didn't return streaming usage metadata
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

        return {
            "assistant_reply": reply,
            "generation_ms": gen_ms,
            "ttft_ms": ttft_ms,
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "workflow_log": [f"[Generator] chars={len(reply)} ttft={ttft_ms:.0f}ms total={gen_ms:.0f}ms"],
        }

    graph = StateGraph(MemGraphState)
    graph.add_node("intent_emotion", intent_emotion_node)
    graph.add_node("memory_retrieval", memory_retrieval_node)
    graph.add_node("tool_planner", tool_planner_node)
    graph.add_node("tool_executor", tool_executor_node)
    graph.add_node("response_generator", response_generator_node)

    # True parallel fan-out from START -> fan-in at tool_planner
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
    graph.add_edge("tool_executor", "response_generator")
    graph.add_edge("response_generator", END)

    return graph.compile()


def _build_dialogue_messages(state: MemGraphState) -> list:
    """Assemble SystemMessage (persona + profile + working memory + Hybrid RAG + tools) + history."""
    context_parts: List[str] = []

    if state.get("profile_context"):
        context_parts.append(state["profile_context"])
    if state.get("working_memory_text"):
        context_parts.append(f"跨会话工作记忆：\n{state['working_memory_text']}")
    if state.get("emotion_summary"):
        context_parts.append(f"用户当前情绪识别：{state['emotion_summary']}")
    if state.get("memory_context"):
        context_parts.append(f"Hybrid RAG 召回的长期记忆：\n{state['memory_context']}")
    if state.get("tool_context"):
        context_parts.append(f"本轮工具调用真实返回结果（请据此回答）：\n{state['tool_context']}")

    system_text = get_dialogue_prompt()
    if context_parts:
        system_text += "\n\n---\n【系统上下文】\n" + "\n\n".join(context_parts)

    messages: list = [SystemMessage(content=system_text)]
    history = state.get("conversation_history") or []
    for msg in history[-30:]:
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
# Graph 2: LangGraph HITL Sensitive Memory Governance (`interrupt`)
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
    """LangGraph `interrupt()` + `MemorySaver` + `Command(resume=...)` HITL gate."""

    def __init__(self, memory_manager: MemoryManager) -> None:
        self.memory_manager = memory_manager
        self.checkpointer = MemorySaver()
        self.graph = self._build()

    def _build(self):
        mm = self.memory_manager

        def request_approval_node(state: MemoryReviewState) -> Dict[str, Any]:
            # Pause execution here and surface the payload to the human user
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
            return {
                "decision": decision,
                "edited_content": edited,
            }

        def commit_or_discard_node(state: MemoryReviewState) -> Dict[str, Any]:
            decision = state.get("decision", "reject")
            final_content = (state.get("edited_content") or state["candidate_content"]).strip()
            if decision == "approve" and final_content:
                stored = mm.add_memory(
                    user_id=state["user_id"],
                    content=final_content,
                    category=MemoryCategory.from_string(state["category"]),
                    emotion=EmotionType.from_string(state["emotion"]),
                    emotion_intensity=float(state["emotion_intensity"]),
                    importance=float(state["importance"]),
                    temporal_data=state.get("temporal_data") or {},
                )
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
        """Persist review record and pause the LangGraph HITL checkpoint at `interrupt()`."""
        # Create durable DB review record first (its ID is the LangGraph thread_id)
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
        # Invoke LangGraph workflow -> pauses at `interrupt(...)`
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
        """Resume the paused LangGraph checkpoint via `Command(resume=...)`."""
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
            # Genuine LangGraph checkpoint resume!
            result = self.graph.invoke(
                Command(resume={"decision": decision_norm, "edited_content": edited_content}),
                config=config,
            )
            return {
                "ok": True,
                "status": "approved" if decision_norm == "approve" else "rejected",
                "stored_memory_id": result.get("stored_memory_id"),
                "resumed_checkpoint": True,
            }

        # Fallback if server restarted after checkpoint was paused (still durable via PostgreSQL!)
        final_content = (edited_content or review["candidate_content"]).strip()
        stored_id = None
        if decision_norm == "approve" and final_content:
            stored = self.memory_manager.add_memory(
                user_id=review["user_id"],
                content=final_content,
                category=MemoryCategory.from_string(review["category"]),
                emotion=EmotionType.from_string(review["emotion"]),
                emotion_intensity=float(review["emotion_intensity"]),
                importance=float(review["importance"]),
                temporal_data=review.get("temporal_data") or {},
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
        }


# ================================================================
# Consolidated Post-Turn Memory Consolidation (1 LLM call)
# ================================================================


async def process_post_turn_memory(
    user_id: str,
    user_message: str,
    assistant_reply: str,
    emotion_analysis: Dict[str, Any],
    memory_manager: MemoryManager,
    working_memory_store: WorkingMemoryStore,
    profile_manager: ProfileManager,
    governance: MemoryGovernanceGraph,
) -> Dict[str, Any]:
    """Run one consolidated extraction LLM call, apply profile & working memory, and gate sensitive facts."""
    temporal = TemporalExtractor.extract_from_text(user_message)
    temporal_dict = (
        temporal.to_dict() if (temporal.event_time or temporal.time_context or temporal.recurrence) else {}
    )
    emotion_enum = EmotionType.from_string(str(emotion_analysis.get("current_emotion", "neutral")))
    emotion_intensity = float(emotion_analysis.get("emotion_intensity", 0.4))

    current_wm = working_memory_store.load(user_id)
    current_wm_text = current_wm["summary"] or "（空）"

    extracted: Dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        llm = get_llm_client(temperature=0.0, use_thinking=False, timeout=20.0)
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
        logger.warning("[MemoryConsolidation] LLM extraction fallback to rules: %s", exc)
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
            return changed

        await asyncio.to_thread(_apply_profile)

    # 3. Long-term facts + HITL Sensitivity Gate
    raw_facts = extracted.get("facts")
    candidates: List[Dict[str, Any]] = []
    if isinstance(raw_facts, list):
        for item in raw_facts[:5]:
            if isinstance(item, dict) and str(item.get("content", "")).strip():
                candidates.append(item)
            elif isinstance(item, str) and len(item.strip()) >= 4:
                candidates.append({"content": item.strip(), "category": "fact"})

    # Also check raw user message for regex-detected sensitive statements if LLM missed them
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
            mem = await asyncio.to_thread(
                memory_manager.add_memory,
                user_id,
                content,
                category,
                emotion_enum,
                emotion_intensity,
                imp,
                temporal_dict,
            )
            stored_ids.append(mem.id)

    return {
        "stored_memory_ids": stored_ids,
        "pending_reviews": pending_reviews,
    }


# ================================================================
# Streaming Workflow Runner (Single Unified LangGraph Entrypoint)
# ================================================================


async def run_memgraph_streaming(
    workflow,
    governance: MemoryGovernanceGraph,
    memory_manager: MemoryManager,
    working_memory_store: WorkingMemoryStore,
    profile_manager: ProfileManager,
    observability_store: ObservabilityStore,
    user_id: str,
    user_message: str,
    conversation_id: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    image_data: Optional[str] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Execute the compiled LangGraph workflow and stream SSE events + Trace + HITL reviews."""
    t_start = time.perf_counter()
    trace = AgentTraceRecord(
        user_id=user_id,
        conversation_id=conversation_id,
        model=str(get_active_model_config()["model"]),
    )
    event_queue: asyncio.Queue = asyncio.Queue()
    yield {"type": "status", "text": "并行执行意图分析与 Hybrid RAG 记忆检索..."}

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
        "working_memory_text": "",
        "profile_context": "",
        "retrieval_ms": 0.0,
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

    async def _run_graph():
        try:
            config = {
                "configurable": {"event_queue": event_queue},
                "run_name": "memgraph_multi_agent_turn",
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
        trace.status = "ok"

        yield {"type": "reply", "text": reply}
        yield {"type": "trace", "trace": trace.to_dict()}

        # Run post-turn memory governance so sensitive HITL reviews surface right away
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
                    governance=governance,
                ),
                timeout=25.0,
            )
            if mem_outcome["pending_reviews"]:
                yield {"type": "memory_review", "reviews": mem_outcome["pending_reviews"]}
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
