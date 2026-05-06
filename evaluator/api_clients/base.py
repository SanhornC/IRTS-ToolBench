from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

from ..model_configs import ModelConfig
from ..prompts import Message


@dataclass(frozen=True)
class ApiResponse:
    parsed_message: Any
    raw_text: str
    parsed_text: str
    metadata: dict[str, Any] | None = None


class ApiClient(Protocol):
    config: ModelConfig

    async def sample_messages(
        self,
        messages: list[Message],
        *,
        seed: int,
        semaphore: asyncio.Semaphore,
        tools_enabled: bool = False,
    ) -> ApiResponse:
        ...

    def build_tool_prefix_messages(self, answer_format: str) -> list[Message]:
        ...

    def parse_tool_calls(self, response: Any) -> list[Any]:
        ...

    def format_tool_results(self, tool_results: list[Any]) -> list[Message]:
        ...

