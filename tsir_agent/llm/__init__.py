from .base import LLMClient

__all__ = ["LLMClient", "AnthropicClient"]


def __getattr__(name: str):
    if name == "AnthropicClient":
        from .anthropic import AnthropicClient

        return AnthropicClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
