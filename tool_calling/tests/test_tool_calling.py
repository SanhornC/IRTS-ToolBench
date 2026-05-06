from __future__ import annotations

import json
import unittest

from tool_calling import (
    ToolCall,
    ToolExecutionResult,
    execute_tool_call,
    execute_tool_calls,
    get_tool_schemas,
    get_tools_for_provider,
    parse_tool_calls,
    results_to_claude_tool_result_blocks,
    results_to_openai_chat_messages,
    results_to_openai_responses_items,
    to_claude_tools,
    to_openai_chat_tools,
    to_openai_responses_tools,
    to_tinker_tools,
)
from tool_calling.schemas import json_safe


class ToolCallingTests(unittest.TestCase):
    def test_schema_adapters(self) -> None:
        claude = to_claude_tools()
        responses = to_openai_responses_tools()
        chat = to_openai_chat_tools()
        tinker = to_tinker_tools()

        self.assertEqual(claude[0]["input_schema"], responses[0]["parameters"])
        self.assertEqual(chat[0]["function"]["parameters"], claude[0]["input_schema"])
        self.assertEqual(tinker[0]["parameters"], claude[0]["input_schema"])
        with self.assertRaises(ValueError):
            to_openai_responses_tools(strict=True)
        with self.assertRaises(ValueError):
            to_openai_chat_tools(strict=True)
        with self.assertRaises(ValueError):
            get_tools_for_provider("invalid")  # type: ignore[arg-type]

    def test_schema_adapter_copies_are_independent(self) -> None:
        first = get_tool_schemas()
        first[0]["input_schema"]["type"] = "mutated"
        second = get_tool_schemas()
        self.assertEqual(second[0]["input_schema"]["type"], "object")

    def test_parse_provider_tool_calls(self) -> None:
        claude = [{"type": "tool_use", "id": "c1", "name": "SERIES_INFO", "input": {"values": [1, None]}}]
        responses = {
            "output": [
                {
                    "type": "function_call",
                    "call_id": "r1",
                    "name": "SERIES_INFO",
                    "arguments": '{"values":[1,null]}',
                }
            ]
        }
        chat = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "o1",
                                "type": "function",
                                "function": {
                                    "name": "SERIES_INFO",
                                    "arguments": '{"values":[1,null]}',
                                },
                            }
                        ]
                    }
                }
            ]
        }
        tinker = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "t1",
                    "function": {
                        "name": "SERIES_INFO",
                        "arguments": '{"values":[1,null]}',
                    },
                }
            ],
        }

        self.assertEqual(parse_tool_calls("claude", claude)[0].arguments["values"], [1, None])
        self.assertEqual(parse_tool_calls("openai_responses", responses)[0].id, "r1")
        self.assertEqual(parse_tool_calls("openai_chat", chat)[0].id, "o1")
        self.assertEqual(parse_tool_calls("tinker", tinker)[0].id, "t1")

    def test_tinker_text_json_fallback_and_execution(self) -> None:
        text = json.dumps(
            {
                "tool_calls": [
                    {
                        "id": "t1",
                        "name": "SERIES_INFO",
                        "arguments": {"values": [1.0, None, 3.0]},
                    }
                ]
            }
        )
        calls = parse_tool_calls("tinker", text)
        results = execute_tool_calls(calls)

        self.assertEqual(results[0].tool_name, "SERIES_INFO")
        self.assertTrue(results[0].success)
        self.assertEqual(results[0].output["sequence_length"], 3)

    def test_tinker_text_code_fence_and_multiple_xml_blocks(self) -> None:
        fenced = 'preface\n```json\n{"name":"SERIES_INFO","arguments":{"values":[1,2]}}\n```\ntrailing'
        fenced_calls = parse_tool_calls("tinker", fenced)
        self.assertEqual(len(fenced_calls), 1)
        self.assertEqual(fenced_calls[0].name, "SERIES_INFO")

        xml = """
<tool_call>
{"name":"SERIES_INFO","arguments":{"values":[1,2]}}
</tool_call>
text between
<tool_call>
{"name":"DATAPOINT_VALUE","arguments":{"values":[1,2],"index_or_timestamp":1}}
</tool_call>
"""
        xml_calls = parse_tool_calls("tinker", xml)
        self.assertEqual([call.name for call in xml_calls], ["SERIES_INFO", "DATAPOINT_VALUE"])

    def test_generic_parser_uses_top_level_shape(self) -> None:
        response = {
            "output": [
                {
                    "type": "function_call",
                    "call_id": "r1",
                    "name": "SERIES_INFO",
                    "arguments": '{"values":[1,2]}',
                }
            ]
        }
        self.assertEqual(parse_tool_calls("unknown", response)[0].provider, "openai_responses")
        self.assertEqual(parse_tool_calls("unknown", {"content": "no tools"}), [])

    def test_execution_error_paths(self) -> None:
        unknown = execute_tool_call(ToolCall(id="bad", name="NO_SUCH_TOOL", arguments={}))
        self.assertFalse(unknown.success)
        self.assertEqual(unknown.error_type, "UnknownToolError")

        invalid = execute_tool_call(ToolCall(id="badargs", name="SERIES_INFO", arguments={}))
        self.assertFalse(invalid.success)
        self.assertEqual(invalid.error_type, "InvalidArgumentsError")

    def test_json_safe_edges(self) -> None:
        loop: dict[str, object] = {}
        loop["self"] = loop
        self.assertEqual(json_safe(loop), {"self": "<circular-reference>"})

        class BadToList:
            def tolist(self):
                raise RuntimeError("broken tolist")

        with self.assertRaises(RuntimeError):
            json_safe(BadToList())

        try:
            import numpy as np
        except ImportError:
            return
        self.assertEqual(json_safe(np.float64(1.5)), 1.5)
        self.assertEqual(json_safe(np.array([1.0, float("nan")])).count(None), 1)

    def test_failure_output_text_is_json(self) -> None:
        result = ToolExecutionResult(
            call_id="x1",
            tool_name="NO_SUCH_TOOL",
            arguments={},
            success=False,
            error_type="UnknownToolError",
            error_message="missing",
        )
        payload = json.loads(result.output_text())
        self.assertFalse(payload["success"])
        self.assertEqual(payload["error_type"], "UnknownToolError")

    def test_result_formatters(self) -> None:
        calls = parse_tool_calls(
            "tinker",
            '{"tool_calls":[{"id":"x1","name":"SERIES_INFO","arguments":{"values":[1,2]}}]}',
        )
        result = execute_tool_calls(calls)[0]
        self.assertEqual(results_to_claude_tool_result_blocks([result])[0]["tool_use_id"], "x1")
        self.assertEqual(results_to_openai_responses_items([result])[0]["call_id"], "x1")
        self.assertEqual(results_to_openai_chat_messages([result])[0]["tool_call_id"], "x1")


if __name__ == "__main__":
    unittest.main()
