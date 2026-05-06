from __future__ import annotations

import asyncio
import json
from typing import Any

from openai import AsyncOpenAI

from tool_calling import (
    parse_tool_calls,
    results_to_openai_chat_messages,
    to_openai_chat_tools,
)

from ..model_configs import ModelConfig
from ..openai_compat import openai_compatible_base_url, resolve_openai_compatible_api_key
from ..prompts import Message, build_tool_system_instruction
from .base import ApiResponse


def _message_to_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return message
    if hasattr(message, "model_dump"):
        dumped = message.model_dump(mode="json", exclude_none=True)
        allowed_keys = {"role", "content", "tool_calls", "name", "tool_call_id"}
        return {key: value for key, value in dumped.items() if key in allowed_keys}
    if hasattr(message, "to_dict"):
        dumped = message.to_dict()
        allowed_keys = {"role", "content", "tool_calls", "name", "tool_call_id"}
        return {key: value for key, value in dumped.items() if key in allowed_keys}
    raise TypeError(f"Unsupported message type: {type(message).__name__}")


class OpenAIChatApiClient:
    def __init__(
        self,
        *,
        config: ModelConfig,
        client: AsyncOpenAI,
    ) -> None:
        self.config = config
        self.client = client

    @classmethod
    async def create(cls, config: ModelConfig) -> "OpenAIChatApiClient":
        client = AsyncOpenAI(
            api_key=resolve_openai_compatible_api_key(config),
            base_url=openai_compatible_base_url(config),
        )
        return cls(config=config, client=client)

    async def sample_messages(
        self,
        messages: list[Message],
        *,
        seed: int,
        semaphore: asyncio.Semaphore,
        tools_enabled: bool = False,
    ) -> ApiResponse:
        request_kwargs: dict[str, Any] = {
            "model": self.config.base_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "seed": seed,
            "stream": False,
        }
        if self.config.top_p is not None:
            request_kwargs["top_p"] = self.config.top_p
        if self.config.max_tokens is not None:
            request_kwargs["max_tokens"] = self.config.max_tokens
        if self.config.extra_body is not None:
            request_kwargs["extra_body"] = self.config.extra_body
        if tools_enabled:
            request_kwargs["tools"] = to_openai_chat_tools()
            request_kwargs["tool_choice"] = "auto"

        async with semaphore:
            completion = await self.client.chat.completions.create(**request_kwargs)

        choice = completion.choices[0]
        message = choice.message
        parsed_message = _message_to_dict(message)
        content = parsed_message.get("content")
        if isinstance(content, str) and content:
            raw_text = content
            parsed_text = content
        else:
            raw_text = json.dumps(parsed_message, ensure_ascii=False)
            parsed_text = "" if content is None else str(content)
        return ApiResponse(
            parsed_message=parsed_message,
            raw_text=raw_text,
            parsed_text=parsed_text,
            metadata={
                "id": getattr(completion, "id", None),
                "model": getattr(completion, "model", None),
                "finish_reason": getattr(choice, "finish_reason", None),
                "usage": (
                    completion.usage.model_dump(mode="json", exclude_none=True)
                    if getattr(completion, "usage", None) is not None
                    and hasattr(completion.usage, "model_dump")
                    else None
                ),
            },
        )

    def build_tool_prefix_messages(self, answer_format: str) -> list[Message]:
        return [{"role": "system", "content": build_tool_system_instruction(answer_format)}]

    def parse_tool_calls(self, response: Any) -> list[Any]:
        return parse_tool_calls("openai_chat", response)

    def format_tool_results(self, tool_results: list[Any]) -> list[Message]:
        return results_to_openai_chat_messages(tool_results)
