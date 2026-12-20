"""MemGraph model & provider configuration center.

Supports environment overrides, runtime model switching (persisted to
`runtime_model_config.json`), provider detection, and per-provider API key lookup.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ================================================================
# Default Chat & Embedding Configuration
# ================================================================

DEFAULT_CHAT_MODEL = os.environ.get("MEMGRAPH_CHAT_MODEL", "deepseek-v4-flash")
DEFAULT_CHAT_BASE_URL = os.environ.get("MEMGRAPH_CHAT_BASE_URL", "https://api.deepseek.com/v1")

CHAT_MODEL = DEFAULT_CHAT_MODEL
CHAT_BASE_URL = DEFAULT_CHAT_BASE_URL

EMBED_MODEL = os.environ.get("MEMGRAPH_EMBED_MODEL", "embedding-3")
EMBED_BASE_URL = os.environ.get(
    "MEMGRAPH_EMBED_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/embeddings"
)
EMBED_PROVIDER = os.environ.get("MEMGRAPH_EMBED_PROVIDER", "zhipu")

_RUNTIME_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "runtime_model_config.json"
)

# ================================================================
# Model Capability Profiles
# ================================================================

MODEL_PROFILES: Dict[str, Dict] = {
    "glm-4.6v": {"thinking": {"type": "enabled"}},
    "glm-4.6v-flash": {"thinking": {"type": "enabled"}},
    "glm-4.6": {"thinking": {"type": "enabled"}},
    "glm-5.1": {"thinking": {"type": "enabled"}},
    "deepseek-reasoner": {"extra_body": {"thinking": {"type": "enabled"}}},
    "deepseek": {
        "extra_body": {"thinking": {"type": "enabled"}},
        "reasoning_effort": "high",
    },
    "gpt-4o": {},
    "gpt-4.1": {},
    "gpt-5": {},
    "qwen": {
        "extra_body": {"enable_thinking": True, "return_reasoning": True},
    },
}

PROVIDER_KEY_MAP: Dict[str, str] = {
    "deepseek": "DEEPSEEK_API_KEY",
    "openai": "OPENAI_API_KEY",
    "zhipu": "ZHIPU_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
    "siliconflow": "SILICONFLOW_API_KEY",
}

_PROVIDER_KEY_ALIASES: Dict[str, str] = {
    "DEEPSEEK_API_KEY": "Deepseek_API_KEY",
    "ZHIPU_API_KEY": "ZhipuAI_API_KEY",
}

_runtime_state: Dict[str, object] = {
    "model": CHAT_MODEL,
    "base_url": CHAT_BASE_URL,
    "use_thinking": False,
}


def load_runtime_model_config() -> Dict[str, object]:
    """Load persisted runtime model override if present."""
    global CHAT_MODEL, CHAT_BASE_URL
    if os.path.exists(_RUNTIME_CONFIG_PATH):
        try:
            with open(_RUNTIME_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("model"):
                _runtime_state["model"] = str(data["model"]).strip()
                CHAT_MODEL = str(_runtime_state["model"])
            if data.get("base_url"):
                _runtime_state["base_url"] = str(data["base_url"]).strip()
                CHAT_BASE_URL = str(_runtime_state["base_url"])
            if "use_thinking" in data:
                _runtime_state["use_thinking"] = bool(data["use_thinking"])
        except Exception as exc:
            logger.warning("[ModelConfig] Failed to load runtime config: %s", exc)
    return dict(_runtime_state)


def update_runtime_model_config(
    model: str,
    base_url: str,
    use_thinking: Optional[bool] = None,
) -> Dict[str, object]:
    """Persist and apply a runtime chat model switch without restart."""
    global CHAT_MODEL, CHAT_BASE_URL
    model = model.strip()
    base_url = base_url.strip()
    if not model or not base_url:
        raise ValueError("model 和 base_url 不能为空")

    provider = detect_provider(model=model, base_url=base_url)
    if provider in PROVIDER_KEY_MAP:
        # Ensure API key exists before switching
        resolve_api_key(provider)

    _runtime_state["model"] = model
    _runtime_state["base_url"] = base_url
    if use_thinking is not None:
        _runtime_state["use_thinking"] = bool(use_thinking)
    CHAT_MODEL = model
    CHAT_BASE_URL = base_url

    with open(_RUNTIME_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(_runtime_state, f, ensure_ascii=False, indent=2)
    return dict(_runtime_state)


def get_active_model_config() -> Dict[str, object]:
    """Return active chat model, base_url, provider, and thinking flag."""
    model = str(_runtime_state.get("model") or CHAT_MODEL)
    base_url = str(_runtime_state.get("base_url") or CHAT_BASE_URL)
    return {
        "model": model,
        "base_url": base_url,
        "provider": detect_provider(model=model, base_url=base_url),
        "use_thinking": bool(_runtime_state.get("use_thinking", False)),
    }


def get_model_profile(model_name: str) -> Dict:
    """Resolve model capability profile by exact or longest prefix match."""
    model_lower = model_name.lower()
    if model_lower in MODEL_PROFILES:
        return MODEL_PROFILES[model_lower]
    for key in sorted(MODEL_PROFILES.keys(), key=len, reverse=True):
        if model_lower.startswith(key.lower()):
            return MODEL_PROFILES[key]
    return {}


def detect_provider(model: Optional[str] = None, base_url: Optional[str] = None) -> str:
    """Detect LLM provider from model name or OpenAI-compatible base URL."""
    m = (model if model is not None else str(_runtime_state["model"])).lower()
    u = (base_url if base_url is not None else str(_runtime_state["base_url"])).lower()

    if "deepseek" in m or "deepseek" in u:
        return "deepseek"
    if "openai.com" in u or m.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if "bigmodel.cn" in u or "zhipu" in m or "glm" in m:
        return "zhipu"
    if "qwen" in m or "dashscope" in u:
        return "qwen"
    if "siliconflow" in u or "silicon" in m:
        return "siliconflow"
    return "other"


def resolve_api_key(provider: str) -> str:
    """Resolve API key from environment for a given provider."""
    if provider == "other":
        fallback = os.environ.get("OPENAI_API_KEY", "") or os.environ.get("CUSTOM_API_KEY", "")
        if fallback:
            return fallback
        raise ValueError("自定义提供商请配置 OPENAI_API_KEY 或 CUSTOM_API_KEY")

    if provider not in PROVIDER_KEY_MAP:
        raise ValueError(f"未找到 provider '{provider}' 对应的 API key 映射")

    key_name = PROVIDER_KEY_MAP[provider]
    api_key = os.environ.get(key_name, "").strip()
    if not api_key and key_name in _PROVIDER_KEY_ALIASES:
        api_key = os.environ.get(_PROVIDER_KEY_ALIASES[key_name], "").strip()
    if not api_key or api_key.startswith("your_"):
        raise ValueError(f"未找到有效 API key '{key_name}'，请在 .env 中配置")
    return api_key


def resolve_embedding_api_key() -> str:
    """Resolve Embedding API key, supporting EMBEDDING_API_KEY or provider key."""
    explicit = os.environ.get("EMBEDDING_API_KEY", "").strip()
    if explicit and not explicit.startswith("your_"):
        return explicit
    return resolve_api_key(EMBED_PROVIDER)


def get_chat_api_key(model: Optional[str] = None, base_url: Optional[str] = None) -> str:
    provider = detect_provider(model=model, base_url=base_url)
    return resolve_api_key(provider)


def list_configured_providers() -> Dict[str, bool]:
    """Return which LLM providers have a non-placeholder API key configured."""
    status: Dict[str, bool] = {}
    for provider in PROVIDER_KEY_MAP:
        try:
            resolve_api_key(provider)
            status[provider] = True
        except ValueError:
            status[provider] = False
    return status


load_runtime_model_config()
