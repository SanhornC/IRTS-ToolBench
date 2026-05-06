"""Pydantic schemas shared across TSIR-Agent components."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field


QType = Literal["multiple_choice", "true_false"]


class TaskInput(BaseModel):
    """A single benchmark task handed to the agent.

    `values` is the irregular series payload; `timestamps` is the parallel time
    axis. For multivariate inputs pass a list-of-lists for `values` with one
    channel per inner list.
    """

    values: list[float] | list[list[float]]
    timestamps: list[float]
    context: str = ""
    question: str
    options: list[str] | None = None
    qtype: QType = "multiple_choice"

    model_config = {"arbitrary_types_allowed": True}


class Observation(BaseModel):
    """LLM-produced structured characterization of the input series."""

    density: float = Field(description="Observed points per unit time.")
    gap_mean: float
    gap_median: float
    gap_max: float
    gap_p95: float
    local_burstiness: float = Field(
        description="Ratio of short-interval clusters to uniform spacing (0=uniform, >1 bursty)."
    )
    last_observed_time: float
    timestamp_jitter: float = Field(
        description="Estimated jitter magnitude relative to a nominal grid."
    )
    missingness_structure: Literal[
        "MCAR", "MNAR-x", "MNAR-t", "block", "jitter", "mixed", "unknown"
    ] = "unknown"
    irregularity_type_guess: str = ""
    notes: str = ""


# --- Planner action union ---------------------------------------------------


class CallTool(BaseModel):
    kind: Literal["call_tool"] = "call_tool"
    tool_name: str
    params: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class Answer(BaseModel):
    kind: Literal["answer"] = "answer"
    label: str
    rationale: str = ""


class ReviseHypothesis(BaseModel):
    kind: Literal["revise_hypothesis"] = "revise_hypothesis"
    new_hypothesis: str


class Abstain(BaseModel):
    kind: Literal["abstain"] = "abstain"
    reason: str = ""


class NeedMoreEvidence(BaseModel):
    kind: Literal["need_more_evidence"] = "need_more_evidence"
    what: str = ""


PlannerAction = Annotated[
    Union[CallTool, Answer, ReviseHypothesis, Abstain, NeedMoreEvidence],
    Field(discriminator="kind"),
]


class PlannerDecision(BaseModel):
    """Wrapper so LLMs that need a top-level object can return the union."""

    action: PlannerAction


# --- Executor / verifier ----------------------------------------------------


class ToolResult(BaseModel):
    tool_name: str
    params: dict[str, Any]
    return_value: Any = None
    success: bool
    error: str | None = None


class VerifierVerdict(BaseModel):
    sufficient: bool
    missing_evidence: list[str] = Field(default_factory=list)
    feedback: str = ""


# --- Trace ------------------------------------------------------------------


TraceEvent = Union[Observation, CallTool, Answer, ReviseHypothesis, Abstain,
                   NeedMoreEvidence, ToolResult, VerifierVerdict]


class Trace(BaseModel):
    observation: Observation | None = None
    events: list[Any] = Field(default_factory=list)
    final_answer: str | None = None
    incomplete: bool = False
    n_api_calls: int = 0
    n_tokens_total: int = 0
    wall_clock_seconds: float = 0.0

    def append(self, event: Any) -> None:
        self.events.append(event)

    def tool_results(self) -> list[ToolResult]:
        return [e for e in self.events if isinstance(e, ToolResult)]
