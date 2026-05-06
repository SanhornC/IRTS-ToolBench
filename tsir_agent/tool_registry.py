"""Wrap the existing `tools` registry for the planner/executor.

The canonical registry lives in `tools/__init__.py`, which already exposes:
  - `tools`: list of Claude-style tool schemas (name, description, input_schema)
  - `get_tool(name)` -> callable
  - `get_tool_schema(name)` -> schema dict
  - `tool_executor(name, arguments=...)` -> dict

This module re-exports those and adds helpers to render tool specs into the
planner prompt.
"""

from __future__ import annotations

from typing import Any

from tools import (  # type: ignore
    get_tool,
    get_tool_schema,
    tool_executor,
    tools as _schemas,
)


def available_tools() -> list[dict[str, Any]]:
    """Return every registered tool schema."""
    return list(_schemas)


def tool_names() -> list[str]:
    return [s["name"] for s in _schemas]


def render_tool_catalog() -> str:
    """Compact multi-line catalog for inclusion in planner prompts."""
    lines: list[str] = []
    for schema in _schemas:
        name = schema["name"]
        desc = schema.get("description", "").strip()
        props = schema.get("input_schema", {}).get("properties", {}) or {}
        required = schema.get("input_schema", {}).get("required", []) or []
        params = []
        for pname, pspec in props.items():
            req = "required" if pname in required else "optional"
            ptype = pspec.get("type", "any")
            if isinstance(ptype, list):
                ptype = "|".join(str(t) for t in ptype)
            params.append(f"    - {pname} ({ptype}, {req}): {pspec.get('description', '').strip()}")
        param_block = "\n".join(params) if params else "    (no parameters)"
        lines.append(f"- {name}: {desc}\n{param_block}")
    return "\n".join(lines)


__all__ = [
    "available_tools",
    "tool_names",
    "render_tool_catalog",
    "get_tool",
    "get_tool_schema",
    "tool_executor",
]
