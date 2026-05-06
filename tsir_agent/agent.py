"""Main TSIR-Agent orchestration loop.

Stages per turn:
    Observer (once) -> Planner -> {ToolExecutor | Verifier}
"""

from __future__ import annotations

import time

from .executor import ToolExecutor
from .llm.base import LLMClient
from .observer import Observer
from .planner import Planner
from .schemas import (
    Abstain,
    Answer,
    CallTool,
    NeedMoreEvidence,
    ReviseHypothesis,
    TaskInput,
    Trace,
)
from .verifier import Verifier


MAX_TURNS = 10  # matches the evaluation plan's budget


class TSIRAgent:
    def __init__(
        self,
        llm: LLMClient,
        *,
        observer_llm: LLMClient | None = None,
        planner_llm: LLMClient | None = None,
        verifier_llm: LLMClient | None = None,
        max_turns: int = MAX_TURNS,
    ) -> None:
        self.observer = Observer(observer_llm or llm)
        self.planner = Planner(planner_llm or llm)
        self.verifier = Verifier(verifier_llm or llm)
        self.executor = ToolExecutor()
        self.max_turns = max_turns

    def run(self, task: TaskInput) -> Trace:
        start = time.time()
        trace = Trace()

        observation = self.observer.observe(task)
        trace.observation = observation
        trace.n_api_calls += 1

        last_verifier_feedback: str | None = None

        for _turn in range(self.max_turns):
            action = self.planner.plan(
                task, observation, trace.events, last_verifier_feedback
            )
            trace.append(action)
            trace.n_api_calls += 1

            if isinstance(action, CallTool):
                result = self.executor.execute(action)
                trace.append(result)
                last_verifier_feedback = None
                continue

            if isinstance(action, Answer):
                verdict = self.verifier.verify(
                    task, observation, trace.events, action
                )
                trace.append(verdict)
                trace.n_api_calls += 1
                if verdict.sufficient:
                    trace.final_answer = action.label
                    break
                last_verifier_feedback = verdict.feedback or "; ".join(
                    verdict.missing_evidence
                )
                continue

            if isinstance(action, Abstain):
                trace.final_answer = None
                break

            if isinstance(action, (ReviseHypothesis, NeedMoreEvidence)):
                last_verifier_feedback = None
                continue
        else:
            trace.incomplete = True

        trace.wall_clock_seconds = time.time() - start
        return trace
