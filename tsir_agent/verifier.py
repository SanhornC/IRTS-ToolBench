"""Verifier: rubric-based LLM gate on the Planner's proposed answer."""

from __future__ import annotations

import json
from typing import Any

from .llm.base import LLMClient
from .prompts.verifier import VERIFIER_SYSTEM, build_verifier_user
from .schemas import Answer, Observation, TaskInput, ToolResult, VerifierVerdict


def _truncate(s: str, n: int = 1200) -> str:
    return s if len(s) <= n else s[:n] + "...[truncated]"


def _evidence_log(events: list[Any]) -> str:
    lines = []
    for e in events:
        if isinstance(e, ToolResult):
            status = "ok" if e.success else f"ERROR {e.error}"
            payload = _truncate(json.dumps(e.return_value, default=str))
            lines.append(
                f"- tool {e.tool_name}({json.dumps(e.params, default=str)}) -> {status}: {payload}"
            )
    return "\n".join(lines)


class Verifier:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def verify(
        self,
        task: TaskInput,
        observation: Observation,
        events: list[Any],
        proposed: Answer,
    ) -> VerifierVerdict:
        user = build_verifier_user(
            question=task.question,
            options=task.options,
            qtype=task.qtype,
            observation_json=observation.model_dump_json(indent=2),
            evidence_log=_evidence_log(events),
            proposed_answer=proposed.label,
        )
        return self.llm.structured(VERIFIER_SYSTEM, user, VerifierVerdict)
