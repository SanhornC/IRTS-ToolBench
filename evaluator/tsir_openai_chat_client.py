from __future__ import annotations

import json
from typing import Any, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .model_configs import ModelConfig
from .openai_compat import openai_compatible_base_url, resolve_openai_compatible_api_key
from .seeded import SeededMixin
from .tsir_tinker_client import _parse_structured_payload

T = TypeVar("T", bound=BaseModel)


def _message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return "" if content is None else str(content)


class OpenAIChatStructuredClient(SeededMixin):
    provider = "openai_chat"

    def __init__(
        self,
        *,
        config: ModelConfig,
        client: OpenAI,
        max_structured_retries: int = 1,
    ) -> None:
        self.config = config
        self.client = client
        self.max_structured_retries = max_structured_retries
        self._init_seed_state()

    @classmethod
    async def create(cls, config: ModelConfig) -> "OpenAIChatStructuredClient":
        client = OpenAI(
            api_key=resolve_openai_compatible_api_key(config),
            base_url=openai_compatible_base_url(config),
        )
        return cls(config=config, client=client)

    def structured(self, system: str, user: str, schema: Type[T]) -> T:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        messages = [
            {
                "role": "system",
                "content": (
                    system
                    + "\n\nReturn only one JSON object that validates against this JSON schema. "
                    "Do not include markdown, code fences, or explanatory text.\n"
                    + schema_json
                ),
            },
            {"role": "user", "content": user},
        ]

        text = self._sample(messages)
        last_error: Exception | None = None
        for attempt in range(self.max_structured_retries + 1):
            try:
                payload = _parse_structured_payload(text)
                return schema.model_validate(payload)
            except (ValueError, ValidationError) as exc:
                last_error = exc
                if attempt >= self.max_structured_retries:
                    break
                text = self._sample(
                    [
                        {
                            "role": "system",
                            "content": (
                                "Repair the previous response. Return only one JSON object "
                                "that validates against the provided JSON schema. Do not include "
                                "markdown, code fences, or explanatory text.\n"
                                + schema_json
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                "The previous response did not validate.\n\n"
                                f"Validation error:\n{type(exc).__name__}: {exc}\n\n"
                                f"Previous response:\n{text}"
                            ),
                        },
                    ]
                )

        preview = text.strip().replace("\n", "\\n")[:500]
        raise ValueError(
            "OpenAI-compatible TSIR structured response did not validate. "
            f"Last error: {last_error}. Raw output preview: {preview!r}"
        ) from last_error

    def chat(self, system: str, user: str) -> str:
        return self._sample(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )

    def _sample(self, messages: list[dict[str, Any]]) -> str:
        request_kwargs: dict[str, Any] = {
            "model": self.config.base_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "seed": self.current_seed(self.config.base_seed),
            "stream": False,
        }
        if self.config.top_p is not None:
            request_kwargs["top_p"] = self.config.top_p
        if self.config.max_tokens is not None:
            request_kwargs["max_tokens"] = self.config.max_tokens
        if self.config.extra_body is not None:
            request_kwargs["extra_body"] = self.config.extra_body

        completion = self.client.chat.completions.create(**request_kwargs)
        choice = completion.choices[0]
        text = _message_text(choice.message)
        if not text:
            finish_reason = getattr(choice, "finish_reason", None)
            raise ValueError(f"OpenAI-compatible TSIR call returned empty content. finish_reason={finish_reason!r}")
        return text
