"""Token Budget Manager using `tiktoken` for deterministic context-window allocation."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        try:
            return len(_ENC.encode(text))
        except Exception:
            pass
    return max(1, int(len(text) / 2.2))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if count_tokens(text) <= max_tokens:
        return text
    if _ENC is not None:
        try:
            ids = _ENC.encode(text)
            return _ENC.decode(ids[:max_tokens]) + "..."
        except Exception:
            pass
    approx_chars = max(10, int(max_tokens * 2.0))
    return text[:approx_chars] + "..."


class TokenBudgetManager:
    """Priority-ordered context budget allocator for System + Memory + Graph + History."""

    def __init__(
        self,
        total_input_budget: int = 6000,
        system_budget: int = 800,
        profile_budget: int = 350,
        working_memory_budget: int = 350,
        graph_budget: int = 450,
        rag_budget: int = 1200,
        tool_budget: int = 900,
    ) -> None:
        self.total_input_budget = total_input_budget
        self.system_budget = system_budget
        self.profile_budget = profile_budget
        self.working_memory_budget = working_memory_budget
        self.graph_budget = graph_budget
        self.rag_budget = rag_budget
        self.tool_budget = tool_budget

    def trim_sections(
        self,
        persona: str,
        profile_context: str,
        working_memory_text: str,
        graph_context: str,
        memory_context: str,
        tool_context: str,
        history: List[Dict[str, Any]],
        current_user_message: str,
    ) -> Tuple[Dict[str, str], List[Dict[str, Any]], Dict[str, int]]:
        """Allocate token budgets and trim oldest conversation history first."""
        sections = {
            "persona": truncate_to_tokens(persona, self.system_budget),
            "profile": truncate_to_tokens(profile_context, self.profile_budget),
            "working_memory": truncate_to_tokens(working_memory_text, self.working_memory_budget),
            "graph": truncate_to_tokens(graph_context, self.graph_budget),
            "rag": truncate_to_tokens(memory_context, self.rag_budget),
            "tools": truncate_to_tokens(tool_context, self.tool_budget),
        }

        used_system = sum(count_tokens(v) for v in sections.values())
        user_tokens = count_tokens(current_user_message)
        remaining_for_history = max(256, self.total_input_budget - used_system - user_tokens)

        trimmed_history: List[Dict[str, Any]] = []
        hist_tokens = 0
        # Walk newest -> oldest so recent turns are always preserved
        for msg in reversed(history[-40:]):
            msg_tok = count_tokens(str(msg.get("content", ""))) + 6
            if hist_tokens + msg_tok > remaining_for_history:
                break
            trimmed_history.append(msg)
            hist_tokens += msg_tok
        trimmed_history.reverse()

        usage = {
            "system_tokens": used_system,
            "history_tokens": hist_tokens,
            "user_tokens": user_tokens,
            "total_budget": self.total_input_budget,
            "total_estimated": used_system + hist_tokens + user_tokens,
        }
        return sections, trimmed_history, usage
