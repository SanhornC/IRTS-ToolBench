"""Planner: turns observation + evidence into the next PlannerAction."""

from __future__ import annotations

import json
from typing import Any

from .llm.base import LLMClient
from .prompts.planner import PLANNER_SYSTEM, build_planner_user
from .schemas import (
    Observation,
    PlannerAction,
    PlannerDecision,
    TaskInput,
    ToolResult,
    VerifierVerdict,
)
from .tool_registry import render_tool_catalog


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
        elif isinstance(e, VerifierVerdict):
            lines.append(f"- verifier verdict: sufficient={e.sufficient}, feedback={e.feedback}")
    return "\n".join(lines)


class Planner:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def plan(
        self,
        task: TaskInput,
        observation: Observation,
        events: list[Any],
        last_verifier_feedback: str | None = None,
    ) -> PlannerAction:
        user = build_planner_user(
            question=task.question,
            options=task.options,
            qtype=task.qtype,
            observation_json=observation.model_dump_json(indent=2),
            tool_catalog=render_tool_catalog(),
            evidence_log=_evidence_log(events),
            last_verifier_feedback=last_verifier_feedback,
        )
        decision = self.llm.structured(PLANNER_SYSTEM, user, PlannerDecision)
        return decision.action
