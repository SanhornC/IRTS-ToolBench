"""Convert the repository's canonical Claude-style schemas for each provider."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal

from tools import tools as _tool_schemas  # type: ignore

ProviderToolFormat = Literal[
    "canonical",
    "claude",
    "openai_responses",
    "openai_chat",
    "tinker",
]


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return canonical schemas as defensive copies.

    The canonical shape in this repository is Anthropic/Claude style:
    ``{"name", "description", "input_schema"}``.
    """
    return [deepcopy(schema) for schema in _tool_schemas]


def to_claude_tools() -> list[dict[str, Any]]:
    """Return tools in Anthropic Messages API format."""
    return get_tool_schemas()


def _to_function_spec(schema: dict[str, Any]) -> dict[str, Any]:
    parameters = schema["input_schema"] if "input_schema" in schema else {"type": "object"}
    return {
        "name": schema["name"],
        "description": schema.get("description", ""),
        "parameters": parameters,
    }


def _reject_strict_mode(strict: bool | None) -> None:
    if strict is True:
        raise ValueError(
            "strict=True is not supported yet because the canonical tool schemas "
            "have not been transformed to OpenAI strict-compatible schemas."
        )


def to_openai_responses_tools(*, strict: bool | None = None) -> list[dict[str, Any]]:
    """Return tools in OpenAI Responses API function-tool format."""
    _reject_strict_mode(strict)
    converted: list[dict[str, Any]] = []
    for schema in get_tool_schemas():
        tool = {"type": "function", **_to_function_spec(schema)}
        if strict is not None:
            tool["strict"] = strict
        converted.append(tool)
    return converted


def to_openai_chat_tools(*, strict: bool | None = None) -> list[dict[str, Any]]:
    """Return tools in OpenAI Chat Completions function-tool format."""
    _reject_strict_mode(strict)
    converted: list[dict[str, Any]] = []
    for schema in get_tool_schemas():
        function = _to_function_spec(schema)
        if strict is not None:
            function["strict"] = strict
        converted.append({"type": "function", "function": function})
    return converted


def to_tinker_tools() -> list[dict[str, Any]]:
    """Return tools in tinker_cookbook renderer ToolSpec format.

    Tinker sampling itself is token-prompt based, but several cookbook renderers
    can render OpenAI-style tool specs into model-specific chat templates.
    """
    return [_to_function_spec(schema) for schema in get_tool_schemas()]


def get_tools_for_provider(
    provider_format: ProviderToolFormat,
    *,
    strict: bool | None = None,
) -> list[dict[str, Any]]:
    if provider_format in {"canonical", "claude"}:
        return to_claude_tools()
    if provider_format == "openai_responses":
        return to_openai_responses_tools(strict=strict)
    if provider_format == "openai_chat":
        return to_openai_chat_tools(strict=strict)
    if provider_format == "tinker":
        return to_tinker_tools()
    raise ValueError(f"Unsupported provider tool format: {provider_format!r}")
