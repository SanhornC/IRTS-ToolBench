"""Anthropic/Claude backend.

Mirrors the invocation pattern used in `Irregular Transformation/graph.py`
(langchain_anthropic.ChatAnthropic) and adds structured output via
`with_structured_output`.
"""

from __future__ import annotations

from typing import Type, TypeVar

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "claude-sonnet-4-5-20250929"


class AnthropicClient:
    provider = "anthropic"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 2048,
        temperature: float = 0.5,
    ) -> None:
        self._llm = ChatAnthropic(
            model=model, max_tokens=max_tokens, temperature=temperature
        )

    def structured(self, system: str, user: str, schema: Type[T]) -> T:
        llm = self._llm.with_structured_output(schema)
        return llm.invoke([
            SystemMessage(content=system),
            HumanMessage(content=user),
        ])

    def chat(self, system: str, user: str) -> str:
        resp = self._llm.invoke([
            SystemMessage(content=system),
            HumanMessage(content=user),
        ])
        return resp.content if isinstance(resp.content, str) else str(resp.content)
