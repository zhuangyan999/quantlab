"""大模型供应商预设：任何 OpenAI 兼容的端点都能接，谁用谁配。"""
from __future__ import annotations

import os

# name -> (默认 base_url, 默认 model, 环境变量名)
PROVIDERS: dict[str, tuple[str, str, str]] = {
    "deepseek": ("https://api.deepseek.com", "deepseek-chat", "DEEPSEEK_API_KEY"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY"),
    "moonshot": ("https://api.moonshot.cn/v1", "moonshot-v1-8k", "MOONSHOT_API_KEY"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-flash", "ZHIPU_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus", "DASHSCOPE_API_KEY"),
    "siliconflow": ("https://api.siliconflow.cn/v1", "deepseek-ai/DeepSeek-V3", "SILICONFLOW_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "openai/gpt-4o-mini", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", "GROQ_API_KEY"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5", "OLLAMA_API_KEY"),
}


def resolve(conf: dict[str, str]) -> tuple[str, str, str, str]:
    """返回 (provider, api_key, base_url, model)。

    顺序：显式环境变量 QUANTLAB_PROVIDER → key.json 的 provider → 扫描各供应商环境变量。
    """
    name = (os.environ.get("QUANTLAB_PROVIDER") or conf.get("provider") or "").strip().lower()

    def pick(n: str) -> tuple[str, str, str, str] | None:
        if n not in PROVIDERS:
            return None
        base, model, env_name = PROVIDERS[n]
        key = (os.environ.get(env_name) or os.environ.get("QUANTLAB_API_KEY") or conf.get("api_key") or "").strip()
        if not key and n == "ollama":
            key = "ollama"
        if not key and n != "ollama":
            return None
        return (n, key, os.environ.get("QUANTLAB_BASE_URL") or conf.get("base_url") or base,
                os.environ.get("QUANTLAB_MODEL") or conf.get("model") or model)

    if name:
        hit = pick(name)
        if hit:
            return hit
    for n in PROVIDERS:
        if n == "ollama":
            continue
        hit = pick(n)
        if hit:
            return hit
    # 通用：任意 key + base_url
    key = (os.environ.get("QUANTLAB_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or conf.get("api_key") or "").strip()
    base = os.environ.get("QUANTLAB_BASE_URL") or conf.get("base_url") or ""
    model = os.environ.get("QUANTLAB_MODEL") or conf.get("model") or ""
    return ("custom" if (key and base) else "", key, base, model)
