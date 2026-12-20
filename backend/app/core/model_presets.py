"""Preset OpenAI-compatible LLM provider configurations for MemGraph."""

PRESET_MODELS = {
    "DeepSeek": {
        "model": "deepseek-v4-flash",
        "base_url": "https://api.deepseek.com/v1",
        "provider": "deepseek",
        "support_url": "https://platform.deepseek.com/api_keys",
        "support_text": "DeepSeek Platform API Keys",
        "use_thinking": False,
    },
    "DeepSeek Chat": {
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "provider": "deepseek",
        "support_url": "https://platform.deepseek.com/api_keys",
        "support_text": "DeepSeek Platform API Keys",
        "use_thinking": False,
    },
    "OpenAI GPT-4o": {
        "model": "gpt-4o",
        "base_url": "https://api.openai.com/v1",
        "provider": "openai",
        "support_url": "https://platform.openai.com/api-keys",
        "support_text": "OpenAI Platform API Keys",
        "use_thinking": False,
    },
    "Zhipu GLM": {
        "model": "glm-4-plus",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "provider": "zhipu",
        "support_url": "https://open.bigmodel.cn/usercenter/apikeys",
        "support_text": "Zhipu AI API Keys",
        "use_thinking": False,
    },
    "Qwen (DashScope)": {
        "model": "qwen-plus",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "provider": "qwen",
        "support_url": "https://bailian.console.aliyun.com/",
        "support_text": "Aliyun Bailian API Keys",
        "use_thinking": False,
    },
    "SiliconFlow": {
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "base_url": "https://api.siliconflow.cn/v1",
        "provider": "siliconflow",
        "support_url": "https://cloud.siliconflow.cn/account/ak",
        "support_text": "SiliconFlow API Keys",
        "use_thinking": False,
    },
}
