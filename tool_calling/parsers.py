"""Parse provider-specific LLM responses into internal ToolCall objects."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from .schemas import Provider, ToolCall


def parse_tool_calls(provider: Provider, response: Any) -> list[ToolCall]:
    if provider == "claude":
        return parse_claude_tool_calls(response)
    if provider == "openai_responses":
        return parse_openai_responses_tool_calls(response)
    if provider == "openai_chat":
        return parse_openai_chat_tool_calls(response)
    if provider == "tinker":
        return parse_tinker_tool_calls(response)
    return _parse_generic_tool_calls(response, provider=provider)


def parse_claude_tool_calls(response: Any) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for block in _iter_claude_content_blocks(response):
        if _get(block, "type") != "tool_use":
            continue
        arguments = _get(block, "input") or {}
        if not isinstance(arguments, dict):
            arguments = _loads_json_object(arguments)
        calls.append(
            ToolCall(
                id=_get(block, "id"),
                name=str(_get(block, "name")),
                arguments=arguments,
                provider="claude",
                raw=block,
            )
        )
    return calls


def parse_openai_responses_tool_calls(response: Any) -> list[ToolCall]:
    output = _get(response, "output")
    items = output if isinstance(output, list) else response
    calls: list[ToolCall] = []
    for item in _as_list(items):
        if _get(item, "type") not in {"function_call", "tool_call"}:
            continue
        name = _get(item, "name")
        arguments = _loads_json_object(_get(item, "arguments") or {})
        calls.append(
            ToolCall(
                id=_get(item, "call_id") or _get(item, "id"),
                name=str(name),
                arguments=arguments,
                provider="openai_responses",
                raw=item,
            )
        )
    return calls


def parse_openai_chat_tool_calls(response: Any) -> list[ToolCall]:
    message = response
    choices = _get(response, "choices")
    if isinstance(choices, list) and choices:
        message = _get(choices[0], "message") or choices[0]

    raw_calls = _get(message, "tool_calls") or []
    calls: list[ToolCall] = []
    for raw_call in raw_calls:
        function = _get(raw_call, "function") or {}
        calls.append(
            ToolCall(
                id=_get(raw_call, "id"),
                name=str(_get(function, "name")),
                arguments=_loads_json_object(_get(function, "arguments") or {}),
                provider="openai_chat",
                raw=raw_call,
            )
        )
    return calls


def parse_tinker_tool_calls(response: Any) -> list[ToolCall]:
    if isinstance(response, str):
        return parse_tinker_text_tool_calls(response)

    raw_calls = _get(response, "tool_calls")
    if raw_calls:
        calls: list[ToolCall] = []
        for raw_call in raw_calls:
            function = _get(raw_call, "function") or {}
            name = _get(function, "name") or _get(raw_call, "name")
            arguments = _get(function, "arguments")
            if arguments is None:
                arguments = _get(raw_call, "arguments") or {}
            calls.append(
                ToolCall(
                    id=_get(raw_call, "id"),
                    name=str(name),
                    arguments=_loads_json_object(arguments),
                    provider="tinker",
                    raw=raw_call,
                )
            )
        return calls

    content = _get(response, "content")
    if isinstance(content, list):
        text = "\n".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )
    else:
        text = "" if content is None else str(content)
    return parse_tinker_text_tool_calls(text)


def parse_tinker_text_tool_calls(text: str) -> list[ToolCall]:
    stripped = _strip_code_fence(text.strip())
    if not stripped:
        return []

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        pass
    else:
        calls = _tool_calls_from_json_payload(payload)
        if calls:
            return calls

    xml_calls: list[ToolCall] = []
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", stripped, re.DOTALL):
        candidate = match.group(1).strip()
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        calls = _tool_calls_from_json_payload(payload)
        if calls:
            xml_calls.extend(calls)
    return xml_calls


def _parse_generic_tool_calls(response: Any, provider: Provider) -> list[ToolCall]:
    if isinstance(response, str):
        return parse_tinker_text_tool_calls(response)

    choices = _get(response, "choices")
    if isinstance(choices, list):
        return parse_openai_chat_tool_calls(response)

    output = _get(response, "output")
    if isinstance(output, list):
        return parse_openai_responses_tool_calls(response)

    content = _get(response, "content")
    if isinstance(content, list) and any(_get(block, "type") == "tool_use" for block in content):
        return parse_claude_tool_calls(response)

    if _get(response, "tool_calls"):
        return parse_tinker_tool_calls(response)

    return []


def _tool_calls_from_json_payload(payload: Any) -> list[ToolCall]:
    if isinstance(payload, dict) and "tool_calls" in payload:
        payload = payload["tool_calls"]
    if isinstance(payload, dict) and "name" in payload:
        payload = [payload]
    if not isinstance(payload, list):
        return []

    calls: list[ToolCall] = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict) or "name" not in item:
            continue
        calls.append(
            ToolCall(
                id=item.get("id") or f"tinker_call_{idx}",
                name=str(item["name"]),
                arguments=_loads_json_object(item.get("arguments") or item.get("input") or {}),
                provider="tinker",
                raw=item,
            )
        )
    return calls


def _iter_claude_content_blocks(response: Any) -> Iterable[Any]:
    if isinstance(response, list):
        return response
    content = _get(response, "content")
    if isinstance(content, list):
        return content
    return []


def _loads_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("tool call arguments must decode to a JSON object")
        return parsed
    raise ValueError(f"tool call arguments must be a dict or JSON string, got {type(value).__name__}")


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _strip_code_fence(text: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return match.group(1).strip() if match else text
