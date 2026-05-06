"""Provider-neutral tool calling helpers for the IRTS tools package."""

from .adapters import (
    get_tools_for_provider,
    get_tool_schemas,
    to_claude_tools,
    to_openai_chat_tools,
    to_openai_responses_tools,
    to_tinker_tools,
)
from .executor import execute_tool_call, execute_tool_calls
from .formatters import (
    results_to_claude_tool_result_blocks,
    results_to_openai_chat_messages,
    results_to_openai_responses_items,
    results_to_tinker_tool_messages,
)
from .parsers import parse_tool_calls
from .schemas import ToolCall, ToolExecutionResult

__all__ = [
    "ToolCall",
    "ToolExecutionResult",
    "execute_tool_call",
    "execute_tool_calls",
    "get_tool_schemas",
    "get_tools_for_provider",
    "parse_tool_calls",
    "results_to_claude_tool_result_blocks",
    "results_to_openai_chat_messages",
    "results_to_openai_responses_items",
    "results_to_tinker_tool_messages",
    "to_claude_tools",
    "to_openai_chat_tools",
    "to_openai_responses_tools",
    "to_tinker_tools",
]
