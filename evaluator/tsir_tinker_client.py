from __future__ import annotations

import ast
import json
import re
import threading
from typing import Any, Type, TypeVar

import tinker
from pydantic import BaseModel
from tinker import types
from tinker_cookbook import renderers

from .model_configs import ModelConfig
from .seeded import SeededMixin

T = TypeVar("T", bound=BaseModel)


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_REASONING_TAG_RE = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)


def _strip_reasoning(text: str) -> str:
    stripped = text.strip()
    stripped = _REASONING_TAG_RE.sub("", stripped).strip()
    for tag in ("</think>", "</thinking>", "</reasoning>"):
        if tag in stripped.lower():
            idx = stripped.lower().rfind(tag)
            stripped = stripped[idx + len(tag) :].strip()
    return stripped


def _json_object_candidates(text: str) -> list[str]:
    stripped = _strip_reasoning(text)
    fenced = [match.group(1).strip() for match in _JSON_FENCE_RE.finditer(stripped)]
    sources = fenced or [stripped]
    candidates: list[str] = []

    for source in sources:
        depth = 0
        start: int | None = None
        quote: str | None = None
        escaped = False

        for idx, ch in enumerate(source):
            if quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
                continue

            if ch in {"'", '"'}:
                quote = ch
            elif ch == "{":
                if depth == 0:
                    start = idx
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    candidates.append(source[start : idx + 1].strip())
                    start = None

        if not candidates and source.startswith("{") and source.endswith("}"):
            candidates.append(source)

    return candidates or [stripped]


def _parse_structured_payload(text: str) -> dict[str, Any]:
    last_error: Exception | None = None

    for candidate in reversed(_json_object_candidates(text)):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
        else:
            if isinstance(payload, dict):
                return payload
            last_error = TypeError(f"Expected a JSON object, got {type(payload).__name__}")
            continue

        try:
            payload = ast.literal_eval(candidate)
        except (SyntaxError, ValueError) as exc:
            last_error = exc
            continue
        if isinstance(payload, dict):
            return payload
        last_error = TypeError(f"Expected a JSON object, got {type(payload).__name__}")

    preview = text.strip().replace("\n", "\\n")[:500]
    raise ValueError(
        "Model did not return a parseable JSON object. "
        f"Last parser error: {last_error}. Raw output preview: {preview!r}"
    ) from last_error


class TinkerStructuredClient(SeededMixin):
    provider = "tinker"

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
        self._init_seed_state()
        self._lock = threading.Lock()

    @classmethod
    async def create(cls, config: ModelConfig) -> "TinkerStructuredClient":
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

    def structured(self, system: str, user: str, schema: Type[T]) -> T:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        messages = [
            {
                "role": "system",
                "content": (
                    system
                    + "\n\nReturn only one JSON object that validates against this JSON schema. "
                    "Do not include markdown or explanatory text.\n"
                    + schema_json
                ),
            },
            {"role": "user", "content": user},
        ]
        text = self._sample(messages)
        payload = _parse_structured_payload(text)
        return schema.model_validate(payload)

    def chat(self, system: str, user: str) -> str:
        return self._sample(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )

    def _sample(self, messages: list[dict[str, Any]]) -> str:
        prompt = self.renderer.build_generation_prompt(messages)
        sampling_params_kwargs = {
            "temperature": self.config.temperature,
            "seed": self.current_seed(self.config.base_seed),
            "stop": self.renderer.get_stop_sequences(),
        }
        if self.config.top_p is not None:
            sampling_params_kwargs["top_p"] = self.config.top_p
        if self.config.top_k is not None:
            sampling_params_kwargs["top_k"] = self.config.top_k
        if self.config.max_tokens is not None and self.config.max_tokens > 0:
            sampling_params_kwargs["max_tokens"] = self.config.max_tokens

        sampling_params = types.SamplingParams(**sampling_params_kwargs)
        with self._lock:
            result = self.sampling_client.sample(
                prompt=prompt,
                sampling_params=sampling_params,
                num_samples=1,
            )
        if hasattr(result, "result"):
            result = result.result()
        return self.tokenizer.decode(result.sequences[0].tokens)

