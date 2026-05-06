"""Sequentially execute normalized tool calls."""

from __future__ import annotations

from typing import Iterable

from tools import UnknownToolError, tool_executor  # type: ignore

from .schemas import ToolCall, ToolExecutionResult, json_safe


def execute_tool_call(call: ToolCall) -> ToolExecutionResult:
    try:
        output = tool_executor(call.name, arguments=call.arguments)
    except UnknownToolError as exc:
        return ToolExecutionResult(
            call_id=call.id,
            tool_name=call.name,
            arguments=call.arguments,
            success=False,
            error_type="UnknownToolError",
            error_message=str(exc),
        )
    except ValueError as exc:
        return ToolExecutionResult(
            call_id=call.id,
            tool_name=call.name,
            arguments=call.arguments,
            success=False,
            error_type="InvalidArgumentsError",
            error_message=str(exc),
        )
    except TypeError as exc:
        return ToolExecutionResult(
            call_id=call.id,
            tool_name=call.name,
            arguments=call.arguments,
            success=False,
            error_type="InvalidArgumentsError",
            error_message=str(exc),
        )
    except Exception as exc:
        return ToolExecutionResult(
            call_id=call.id,
            tool_name=call.name,
            arguments=call.arguments,
            success=False,
            error_type="ToolRuntimeError",
            error_message=f"{type(exc).__name__}: {exc}",
        )

    return ToolExecutionResult(
        call_id=call.id,
        tool_name=call.name,
        arguments=call.arguments,
        success=True,
        output=json_safe(output),
    )


def execute_tool_calls(calls: Iterable[ToolCall]) -> list[ToolExecutionResult]:
    """Execute calls in the exact order returned by the model."""
    return [execute_tool_call(call) for call in calls]
