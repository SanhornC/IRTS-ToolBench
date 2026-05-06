"""Smoke tests for TSIR-Agent with stubbed LLM clients.

These tests exercise the orchestration loop without any network calls. A live
Anthropic smoke test lives separately behind an env-var gate.
"""

from __future__ import annotations

import os
from typing import Any, Type

import pytest
from pydantic import BaseModel

from tsir_agent import TSIRAgent
from tsir_agent.schemas import (
    Abstain,
    Answer,
    CallTool,
    NeedMoreEvidence,
    Observation,
    PlannerDecision,
    TaskInput,
    VerifierVerdict,
)


class StubLLM:
    provider = "stub"

    def __init__(self, responses: dict[Type[BaseModel], list[BaseModel]]) -> None:
        self._queues = {k: list(v) for k, v in responses.items()}

    def structured(self, system: str, user: str, schema: Type[BaseModel]) -> BaseModel:
        queue = self._queues.get(schema)
        if not queue:
            raise AssertionError(f"No stub response queued for {schema.__name__}")
        return queue.pop(0)

    def chat(self, system: str, user: str) -> str:  # pragma: no cover - unused
        return ""


def _task() -> TaskInput:
    return TaskInput(
        values=[1.0, 2.0, 3.0, 4.0],
        timestamps=[0.0, 1.0, 3.0, 7.0],
        context="unit test",
        question="Is the series irregular?",
        options=["True", "False"],
        qtype="true_false",
    )


def _observation() -> Observation:
    return Observation(
        density=0.5,
        gap_mean=2.33,
        gap_median=2.0,
        gap_max=4.0,
        gap_p95=3.8,
        local_burstiness=0.2,
        last_observed_time=7.0,
        timestamp_jitter=0.3,
        missingness_structure="unknown",
        irregularity_type_guess="non-uniform sampling",
        notes="",
    )


def test_answer_accepted_after_one_tool_call():
    llm = StubLLM({
        Observation: [_observation()],
        PlannerDecision: [
            PlannerDecision(action=CallTool(tool_name="GAP_DETECT", params={
                "timestamps": [0.0, 1.0, 3.0, 7.0],
                "gap_threshold": None,
                "min_gap_length": None,
            })),
            PlannerDecision(action=Answer(label="True")),
        ],
        VerifierVerdict: [VerifierVerdict(sufficient=True)],
    })
    agent = TSIRAgent(llm)
    trace = agent.run(_task())

    assert trace.final_answer == "True"
    assert not trace.incomplete
    assert any(e.__class__.__name__ == "ToolResult" for e in trace.events)


def test_verifier_rejection_forces_followup_tool_call():
    llm = StubLLM({
        Observation: [_observation()],
        PlannerDecision: [
            PlannerDecision(action=Answer(label="True")),
            PlannerDecision(action=CallTool(tool_name="GAP_DETECT", params={
                "timestamps": [0.0, 1.0, 3.0, 7.0],
                "gap_threshold": None,
                "min_gap_length": None,
            })),
            PlannerDecision(action=Answer(label="True")),
        ],
        VerifierVerdict: [
            VerifierVerdict(sufficient=False, feedback="need gap stats"),
            VerifierVerdict(sufficient=True),
        ],
    })
    agent = TSIRAgent(llm)
    trace = agent.run(_task())

    assert trace.final_answer == "True"
    verdicts = [e for e in trace.events if isinstance(e, VerifierVerdict)]
    assert len(verdicts) == 2


def test_abstain_terminates_loop():
    llm = StubLLM({
        Observation: [_observation()],
        PlannerDecision: [PlannerDecision(action=Abstain(reason="no evidence"))],
    })
    agent = TSIRAgent(llm)
    trace = agent.run(_task())
    assert trace.final_answer is None
    assert not trace.incomplete


def test_turn_limit_marks_incomplete():
    loops = [PlannerDecision(action=NeedMoreEvidence(what="anything"))] * 20
    llm = StubLLM({
        Observation: [_observation()],
        PlannerDecision: loops,
    })
    agent = TSIRAgent(llm, max_turns=3)
    trace = agent.run(_task())
    assert trace.incomplete
    assert trace.final_answer is None


@pytest.mark.skipif(
    not os.environ.get("TSIR_LIVE_ANTHROPIC"),
    reason="Set TSIR_LIVE_ANTHROPIC=1 to hit the real Claude API.",
)
def test_live_anthropic_end_to_end():
    from tsir_agent.llm import AnthropicClient
    agent = TSIRAgent(AnthropicClient())
    trace = agent.run(_task())
    assert trace.observation is not None
