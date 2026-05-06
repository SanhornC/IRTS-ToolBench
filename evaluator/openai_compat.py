from __future__ import annotations

import os

from .model_configs import ModelConfig


def resolve_openai_compatible_api_key(config: ModelConfig) -> str:
    candidate_env_vars = [
        config.api_key_env,
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "LLM_API_KEY",
    ]
    for env_var in candidate_env_vars:
        if not env_var:
            continue
        api_key = os.getenv(env_var)
        if api_key:
            return api_key
    names = ", ".join(env_var for env_var in candidate_env_vars if env_var)
    raise ValueError(f"Missing API key. Set one of these environment variables: {names}.")


def openai_compatible_base_url(config: ModelConfig) -> str | None:
    return config.api_base_url or os.getenv("OPENAI_BASE_URL")
