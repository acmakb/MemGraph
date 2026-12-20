"""Scoped LangChain Tools for the MemGraph Multi-Step ReAct Agent.

Each tool is bound to the authenticated `user_id` via closure so the LLM can
never access or mutate another user's records, and shares the exact same
PostgreSQL + Redis + Qdrant + GraphRAG service layer as the MCP Server.
"""

from __future__ import annotations

import json
from typing import Any, List, Optional

from langchain_core.tools import tool

from app.memory.knowledge_graph import KnowledgeGraphStore
from app.memory.manager import MemoryManager
from app.memory.user_profile import ProfileManager, UserProfile
from app.repositories.conversation import ConversationStore
from app.repositories.todo import TodoStore


def build_user_tools(
    user_id: str,
    memory_manager: MemoryManager,
    profile_manager: ProfileManager,
    todo_store: TodoStore,
    conversation_store: Optional[ConversationStore] = None,
    knowledge_graph: Optional[KnowledgeGraphStore] = None,
) -> List[Any]:
    """Create user-scoped LangChain tools for multi-step Agent Tool Calling."""

    @tool
    def search_long_term_memory(query: str, limit: int = 5) -> str:
        """检索用户的长期记忆（BM25 + Qdrant 向量 + 知识图谱 3-Way Hybrid RAG）。"""
        graph_ids: List[str] = []
        if knowledge_graph is not None:
            g = knowledge_graph.search_graph_context(user_id, query, max_hops=2, limit=6)
            graph_ids = g.get("linked_memory_ids", [])
        items = memory_manager.search_memories_explained(
            user_id=user_id,
            query=query,
            limit=max(1, min(limit, 10)),
            mode="hybrid_rerank_cutoff",
            graph_memory_ids=graph_ids,
        )
        if not items:
            return "未检索到相关长期记忆。"
        payload = [
            {
                "id": m.id,
                "content": m.content,
                "layer": m.layer,
                "emotion": m.emotion.value,
                "importance": m.importance,
                "score": scores.get("final", 0),
            }
            for m, scores in items
        ]
        return json.dumps(payload, ensure_ascii=False)

    @tool
    def query_knowledge_graph(query: str, max_hops: int = 2) -> str:
        """执行 2-Hop 记忆知识图谱多跳查询，查找人物关系、组织、地点、偏好之间的关联路径。"""
        if knowledge_graph is None:
            return "知识图谱模块未启用。"
        res = knowledge_graph.search_graph_context(
            user_id=user_id, query=query, max_hops=max(1, min(max_hops, 3)), limit=10
        )
        if not res["triples"]:
            return "图谱中暂无匹配的关系路径。"
        return json.dumps(
            {
                "seed_entities": res["seed_entities"],
                "triples": res["triples"],
            },
            ensure_ascii=False,
        )

    @tool
    def get_user_profile() -> str:
        """获取用户结构化档案卡（身份信息、偏好、人际关系、情绪模式）。"""
        profile = profile_manager.get_profile(user_id) or UserProfile(user_id=user_id)
        return json.dumps(
            {
                "profile": profile.to_dict(),
                "summary": profile.to_prompt_context(),
                "version": profile.version,
            },
            ensure_ascii=False,
        )

    @tool
    def update_user_profile(field_path: str, value: str) -> str:
        """更新用户档案卡字段。field_path 示例: identity.name, identity.occupation, identity.location, preferences.hobbies。"""
        parsed_val: Any = value
        if field_path.startswith("preferences.") and ("," in value or "、" in value):
            parsed_val = [v.strip() for v in value.replace("、", ",").split(",") if v.strip()]
        elif field_path == "preferences.hobbies":
            parsed_val = [value.strip()]
        profile, updated = profile_manager.update_sections(user_id, {field_path: parsed_val})
        return json.dumps(
            {"ok": True, "updated": updated, "version": profile.version},
            ensure_ascii=False,
        )

    @tool
    def create_todo(content: str, priority: str = "medium", due_date: str = "") -> str:
        """为用户创建持久化待办事项。priority 可选 low/medium/high，due_date 可选日期描述。"""
        item = todo_store.create_todo(
            user_id=user_id,
            content=content,
            priority=priority,
            due_date=due_date or None,
        )
        return json.dumps(item, ensure_ascii=False)

    @tool
    def list_todos(status: str = "open") -> str:
        """查询用户的待办事项列表。status 可选 open（未完成）、done（已完成）或 all（全部）。"""
        filter_status = None if status == "all" else status
        items = todo_store.list_todos(user_id=user_id, status=filter_status)
        return json.dumps(items, ensure_ascii=False)

    @tool
    def complete_todo(todo_id: str) -> str:
        """将指定 ID 的待办事项标记为已完成（如果不确定 ID，请先调用 list_todos 查找）。"""
        item = todo_store.update_status(user_id=user_id, todo_id=todo_id, done=True)
        if not item:
            return json.dumps({"ok": False, "error": f"未找到待办 {todo_id}"}, ensure_ascii=False)
        return json.dumps({"ok": True, "todo": item}, ensure_ascii=False)

    @tool
    def summarize_recent_conversation(limit: int = 8) -> str:
        """获取当前用户最近对话记录的摘要，用于跨任务上下文回顾。"""
        if conversation_store is None:
            return "对话存储未启用。"
        msgs = conversation_store.get_recent_messages(user_id, limit=max(2, min(limit, 20)))
        if not msgs:
            return "暂无历史对话记录。"
        lines = [f"{m['role']}: {m['content'][:120]}" for m in msgs]
        return "\n".join(lines)

    return [
        search_long_term_memory,
        query_knowledge_graph,
        get_user_profile,
        update_user_profile,
        create_todo,
        list_todos,
        complete_todo,
        summarize_recent_conversation,
    ]
