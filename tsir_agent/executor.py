"""Tool Executor: dispatches CallTool actions to the shared tool registry."""

from __future__ import annotations

from .schemas import CallTool, ToolResult
from .tool_registry import tool_executor


class ToolExecutor:
    def execute(self, call: CallTool) -> ToolResult:
        try:
            ret = tool_executor(call.tool_name, arguments=call.params)
            return ToolResult(
                tool_name=call.tool_name,
                params=call.params,
                return_value=ret,
                success=True,
            )
        except Exception as exc:  # registry raises for unknown names / bad args
            return ToolResult(
                tool_name=call.tool_name,
                params=call.params,
                return_value=None,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
            )
