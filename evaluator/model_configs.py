from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    name: str
    provider: str
    base_model: str
    renderer: str | None
    prompt_builder: str
    temperature: float
    top_p: float | None
    top_k: int | None
    max_tokens: int | None
    base_seed: int
    api_base_url: str | None = None
    api_key_env: str | None = None
    extra_body: dict[str, Any] | None = None


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "qwen3_6": ModelConfig(
        name="qwen3_6",
        provider="tinker",
        base_model="Qwen/Qwen3.6-27B",
        renderer="qwen3_5",
        prompt_builder="default",
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        max_tokens=16384,
        base_seed=20260430,
    ),
    "deepseek_v4_flash": ModelConfig(
        name="deepseek_v4_flash",
        provider="openai_chat",
        base_model="deepseek-v4-flash",
        renderer=None,
        prompt_builder="default",
        temperature=0.0,
        top_p=None,
        top_k=None,
        max_tokens=2048,
        base_seed=20260430,
        api_base_url="https://api.deepseek.com",
        api_key_env="DEEPSEEK_API_KEY",
        extra_body={"thinking": {"type": "disabled"}},
    ),
    "qwen3_5_4b": ModelConfig(
        name="qwen3_5_4b",
        provider="tinker",
        base_model="Qwen/Qwen3.5-4B",
        renderer="qwen3_5",
        prompt_builder="default",
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        max_tokens=None,
        base_seed=20260430,
    ),
}

DEFAULT_MODEL_CONFIG = "qwen3_6"


def get_model_config(name: str) -> ModelConfig:
    try:
        return MODEL_CONFIGS[name]
    except KeyError as exc:
        available = ", ".join(sorted(MODEL_CONFIGS))
        raise ValueError(f"Unknown model config {name!r}. Available configs: {available}") from exc


def override_model_config(config: ModelConfig, **overrides: Any) -> ModelConfig:
    cleaned = {key: value for key, value in overrides.items() if value is not None}
    if not cleaned:
        return config
    return replace(config, **cleaned)
