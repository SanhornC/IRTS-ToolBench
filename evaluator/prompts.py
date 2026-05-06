from __future__ import annotations

from collections.abc import Callable
from typing import Any


Message = dict[str, Any]
PromptBuilder = Callable[[dict[str, Any], bool], list[Message]]


ANSWER_FORMAT_CHOICES: dict[str, tuple[str, ...]] = {
    "multiple_choice_abcd": ("A", "B", "C", "D"),
    "multiple_choice_abc": ("A", "B", "C"),
    "multiple_choice_ab": ("A", "B"),
    "true_false": ("T", "F"),
}

ANSWER_FORMAT_LABELS: dict[str, str] = {
    "multiple_choice_abcd": "one of A, B, C, or D",
    "multiple_choice_abc": "one of A, B, or C",
    "multiple_choice_ab": "one of A or B",
    "true_false": "T for true or F for false",
}

NO_TOOL_TASK_INSTRUCTION = (
    "Task: Answer the following irregular time-series benchmark question."
)

TOOL_USE_USER_INSTRUCTION = (
    "You may call tools first when they can directly inspect values, timestamps, "
    "missingness, anomalies, or summary statistics. If you call tools, wait for "
    "the tool results before giving the final answer."
)

TOOL_USE_SYSTEM_INSTRUCTION = (
    "You are answering irregular time-series benchmark questions. Use the available "
    "tools only when they help compute or verify the answer. Execute only the needed "
    "tool calls, then provide the final answer in the requested format."
)


def get_answer_choices(answer_format: str) -> tuple[str, ...]:
    try:
        return ANSWER_FORMAT_CHOICES[answer_format]
    except KeyError as exc:
        available = ", ".join(sorted(ANSWER_FORMAT_CHOICES))
        raise ValueError(f"Unknown answer_format {answer_format!r}. Available formats: {available}") from exc


def build_answer_instruction(answer_format: str) -> str:
    choices = get_answer_choices(answer_format)
    label = ANSWER_FORMAT_LABELS[answer_format]
    if answer_format == "true_false":
        example = "T"
    else:
        example = choices[0]
    return (
        f"Final-answer format: output exactly one character, {label}. "
        f"For example, output `{example}` by itself. Do not restate the question, "
        "show analysis, include explanation, punctuation, markdown, or any other text."
    )


def build_tool_system_instruction(answer_format: str) -> str:
    return TOOL_USE_SYSTEM_INSTRUCTION + " " + build_answer_instruction(answer_format)


def default_prompt_builder(row: dict[str, Any], use_tools: bool) -> list[Message]:
    answer_format = str(row["answer_format"])
    parts = [
        NO_TOOL_TASK_INSTRUCTION,
        build_answer_instruction(answer_format),
    ]
    if use_tools:
        parts.append(TOOL_USE_USER_INSTRUCTION)
    parts.extend(
        [
            "",
            "Question:",
            str(row["question"]),
            "",
            "Final answer:",
        ]
    )
    return [{"role": "user", "content": "\n".join(parts)}]


PROMPT_BUILDERS: dict[str, PromptBuilder] = {
    "default": default_prompt_builder,
}


def get_prompt_builder(name: str) -> PromptBuilder:
    try:
        return PROMPT_BUILDERS[name]
    except KeyError as exc:
        available = ", ".join(sorted(PROMPT_BUILDERS))
        raise ValueError(f"Unknown prompt builder {name!r}. Available builders: {available}") from exc
