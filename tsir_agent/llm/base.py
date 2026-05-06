"""LLM client protocol used by Observer / Planner / Verifier."""

from __future__ import annotations

from typing import Protocol, Type, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@runtime_checkable
class LLMClient(Protocol):
    """Minimal surface every provider adapter must implement."""

    provider: str

    def structured(self, system: str, user: str, schema: Type[T]) -> T:
        """Return a validated instance of `schema` from the model."""
        ...

    def chat(self, system: str, user: str) -> str:
        """Free-form text completion (used for prompts without structured output)."""
        ...
