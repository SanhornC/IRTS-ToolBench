"""Internal tool-call models and JSON helpers."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Literal


Provider = Literal["claude", "openai_responses", "openai_chat", "tinker", "unknown"]


@dataclass(slots=True)
class ToolCall:
    id: str | None
    name: str
    arguments: dict[str, Any]
    provider: Provider = "unknown"
    raw: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "arguments": json_safe(self.arguments),
            "provider": self.provider,
            "raw": json_safe(self.raw),
        }


@dataclass(slots=True)
class ToolExecutionResult:
    call_id: str | None
    tool_name: str
    arguments: dict[str, Any]
    success: bool
    output: Any = None
    error_type: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))

    def output_text(self) -> str:
        payload: dict[str, Any]
        if self.success:
            payload = {"success": True, "output": self.output}
        else:
            payload = {
                "success": False,
                "error_type": self.error_type,
                "error_message": self.error_message,
            }
        return json.dumps(json_safe(payload), ensure_ascii=False, sort_keys=True)


def json_safe(value: Any, _seen: set[int] | None = None) -> Any:
    """Convert common scientific Python values to JSON-friendly structures."""
    if _seen is None:
        _seen = set()

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None

    value_id = id(value)
    is_container_like = (
        isinstance(value, (dict, list, tuple))
        or hasattr(value, "model_dump")
        or hasattr(value, "to_dict")
        or hasattr(value, "tolist")
    )
    if is_container_like:
        if value_id in _seen:
            return "<circular-reference>"
        _seen.add(value_id)

    if isinstance(value, dict):
        try:
            return {str(key): json_safe(item, _seen) for key, item in value.items()}
        finally:
            _seen.discard(value_id)
    if isinstance(value, (list, tuple)):
        try:
            return [json_safe(item, _seen) for item in value]
        finally:
            _seen.discard(value_id)
    if hasattr(value, "model_dump"):
        try:
            return json_safe(value.model_dump(mode="json"), _seen)
        finally:
            _seen.discard(value_id)
    if hasattr(value, "to_dict"):
        try:
            return json_safe(value.to_dict(), _seen)
        finally:
            _seen.discard(value_id)
    if hasattr(value, "tolist"):
        try:
            return json_safe(value.tolist(), _seen)
        finally:
            _seen.discard(value_id)
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return json_safe(value.item(), _seen)
        if isinstance(value, np.ndarray):
            return json_safe(value.tolist(), _seen)
    except ImportError:
        pass
    return str(value)
