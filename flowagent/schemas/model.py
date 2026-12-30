import os
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")

class LLMConfig(BaseModel):
    """大模型生成配置"""
    # 优先使用传入值，否则自动读取环境变量
    api_key: str = Field(default_factory=lambda: os.getenv("LLM_API_KEY"), description="API Key")
    base_url: str = Field(default_factory=lambda: os.getenv("LLM_BASE_URL"), description="Base URL")
    model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"), description="模型名称")
    temperature: float = Field(0.0, description="温度")
    enable_thinking: bool = Field(
        default_factory=lambda: _env_bool("LLM_ENABLE_THINKING", False),
        description="是否开启模型推理模式",
    )

class EmbeddingConfig(BaseModel):
    """嵌入模型配置"""
    # 如果 Embedding 环境变量未设置，回退尝试读取 LLM 的配置（兼容同一服务商场景）
    api_key: str = Field(default_factory=lambda: os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY"), description="API Key")
    base_url: str = Field(default_factory=lambda: os.getenv("EMBEDDING_BASE_URL") or os.getenv("LLM_BASE_URL"), description="Base URL")
    model: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"), description="模型名称")
