from __future__ import annotations

import asyncio
import json
from typing import Any

import tinker
from tinker import types
from tinker_cookbook import renderers

from tool_calling import (
    parse_tool_calls,
    results_to_tinker_tool_messages,
    to_tinker_tools,
)

from ..model_configs import ModelConfig
from ..prompts import Message, build_tool_system_instruction
from .base import ApiResponse


def _message_to_text(message: Any) -> str:
    try:
        return renderers.get_text_content(message)
    except Exception:
        if isinstance(message, dict):
            content = message.get("content", "")
            return content if isinstance(content, str) else str(content)
        return str(message)


class TinkerApiClient:
    def __init__(
        self,
        *,
        config: ModelConfig,
        sampling_client: tinker.SamplingClient,
        renderer: renderers.Renderer,
    ) -> None:
        self.config = config
        self.sampling_client = sampling_client
        self.renderer = renderer
        self.tokenizer = sampling_client.get_tokenizer()

    @classmethod
    async def create(cls, config: ModelConfig) -> "TinkerApiClient":
        service_client = tinker.ServiceClient()
        sampling_client = await service_client.create_sampling_client_async(
            base_model=config.base_model
        )
        tokenizer = sampling_client.get_tokenizer()
        if config.renderer is None:
            raise ValueError("Tinker model configs must specify a renderer.")
        renderer = renderers.get_renderer(
            config.renderer,
            tokenizer,
            model_name=config.base_model,
        )
        return cls(config=config, sampling_client=sampling_client, renderer=renderer)

    async def sample_messages(
        self,
        messages: list[Message],
        *,
        seed: int,
        semaphore: asyncio.Semaphore,
        tools_enabled: bool = False,
    ) -> ApiResponse:
        prompt = self.renderer.build_generation_prompt(messages)
        sampling_params_kwargs: dict[str, Any] = {
            "temperature": self.config.temperature,
            "seed": seed,
            "stop": self.renderer.get_stop_sequences(),
        }
        if self.config.top_p is not None:
            sampling_params_kwargs["top_p"] = self.config.top_p
        if self.config.top_k is not None:
            sampling_params_kwargs["top_k"] = self.config.top_k
        if self.config.max_tokens is not None and self.config.max_tokens > 0:
            sampling_params_kwargs["max_tokens"] = self.config.max_tokens

        sampling_params = types.SamplingParams(**sampling_params_kwargs)
        async with semaphore:
            result = await self.sampling_client.sample_async(
                prompt=prompt,
                sampling_params=sampling_params,
                num_samples=1,
            )

        completion_tokens = result.sequences[0].tokens
        raw_text = self.tokenizer.decode(completion_tokens)
        try:
            parsed_message, _ = self.renderer.parse_response(completion_tokens)
            parsed_text = _message_to_text(parsed_message)
        except Exception:
            parsed_message = {"role": "assistant", "content": raw_text}
            parsed_text = raw_text
        return ApiResponse(
            parsed_message=parsed_message,
            raw_text=raw_text,
            parsed_text=parsed_text,
        )

    def build_tool_prefix_messages(self, answer_format: str) -> list[Message]:
        system_prompt = build_tool_system_instruction(answer_format)
        try:
            return self.renderer.create_conversation_prefix_with_tools(
                to_tinker_tools(),
                system_prompt=system_prompt,
            )
        except NotImplementedError:
            tool_catalog = json.dumps(to_tinker_tools(), ensure_ascii=False)
            return [
                {
                    "role": "system",
                    "content": (
                        system_prompt
                        + "\n\nWhen you need a tool, output only JSON in this shape: "
                        '{"tool_calls":[{"name":"TOOL_NAME","arguments":{...}}]}. '
                        "Available tools: "
                        + tool_catalog
                    ),
                }
            ]

    def parse_tool_calls(self, response: Any) -> list[Any]:
        return parse_tool_calls("tinker", response)

    def format_tool_results(self, tool_results: list[Any]) -> list[Message]:
        return results_to_tinker_tool_messages(tool_results)

