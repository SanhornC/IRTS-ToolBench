"""Format tool execution results for provider follow-up messages."""

from __future__ import annotations

from .schemas import ToolExecutionResult


def results_to_claude_tool_result_blocks(
    results: list[ToolExecutionResult],
) -> list[dict[str, object]]:
    blocks: list[dict[str, object]] = []
    for result in results:
        if not result.call_id:
            raise ValueError("Claude tool_result blocks require call_id/tool_use_id")
        block: dict[str, object] = {
            "type": "tool_result",
            "tool_use_id": result.call_id,
            "content": result.output_text(),
        }
        if not result.success:
            block["is_error"] = True
        blocks.append(block)
    return blocks


def results_to_openai_responses_items(
    results: list[ToolExecutionResult],
) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for result in results:
        if not result.call_id:
            raise ValueError("OpenAI Responses function_call_output items require call_id")
        items.append(
            {
                "type": "function_call_output",
                "call_id": result.call_id,
                "output": result.output_text(),
            }
        )
    return items


def results_to_openai_chat_messages(
    results: list[ToolExecutionResult],
) -> list[dict[str, object]]:
    messages: list[dict[str, object]] = []
    for result in results:
        if not result.call_id:
            raise ValueError("OpenAI Chat tool messages require tool_call_id")
        messages.append(
            {
                "role": "tool",
                "tool_call_id": result.call_id,
                "content": result.output_text(),
            }
        )
    return messages


def results_to_tinker_tool_messages(
    results: list[ToolExecutionResult],
) -> list[dict[str, object]]:
    messages: list[dict[str, object]] = []
    for result in results:
        message: dict[str, object] = {
            "role": "tool",
            "content": result.output_text(),
            "name": result.tool_name,
        }
        if result.call_id:
            message["tool_call_id"] = result.call_id
        messages.append(message)
    return messages
