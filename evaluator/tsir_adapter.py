from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tool_calling.schemas import json_safe
from tsir_agent.schemas import (
    Answer,
    CallTool,
    TaskInput,
    ToolResult,
    Trace,
)

from .model_configs import ModelConfig


TASK_FILES = {
    "anomaly_detection": "anomaly_detection_questions.parquet",
    "characterization": "characterization_questions.parquet",
    "classification": "classification_questions.parquet",
    "forecasting": "forecasting_questions.parquet",
    "irregularity_cause_attribution": "irregularity_cause_attribution_questions.parquet",
    "irregularity_severity_estimation": "irregularity_severity_estimation_questions.parquet",
    "missingness_reason": "missingness_reason_questions.parquet",
    "regular_vs_irregular_discrimination": "regular_vs_irregular_discrimination_questions.parquet",
    "regularity_recovery": "regularity_recovery_questions.parquet",
    "temporal_relationship": "temporal_relationship_questions.parquet",
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    return json_safe(value)


def _as_series_values(value: Any) -> list[float] | list[list[float]]:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        raise ValueError("time-series values must contain at least one timestep")
    if arr.ndim == 1:
        return arr.tolist()
    if arr.ndim == 2:
        return arr.tolist()
    raise ValueError(f"time-series values must be 1D or 2D, got shape {arr.shape}")


def _as_timestamps(value: Any, expected_length: int) -> list[float]:
    if value is None:
        return [float(idx) for idx in range(expected_length)]
    try:
        if pd.isna(value):
            return [float(idx) for idx in range(expected_length)]
    except (TypeError, ValueError):
        pass

    arr = np.asarray(value, dtype=float).ravel()
    if len(arr) != expected_length:
        raise ValueError(
            f"timestamps length {len(arr)} does not match values length {expected_length}"
        )
    return arr.tolist()


def _sequence_length(values: list[float] | list[list[float]]) -> int:
    return len(values)


def _format_options(value: Any, answer_format: str) -> list[str] | None:
    if answer_format == "true_false":
        return ["T", "F"]

    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, dict):
        return [f"{key}: {item}" for key, item in value.items()]

    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        labels = ["A", "B", "C", "D", "E"]
        options: list[str] = []
        for idx, item in enumerate(value):
            text = str(item)
            if idx < len(labels) and not text.strip().upper().startswith(f"{labels[idx]}:"):
                text = f"{labels[idx]}: {text}"
            options.append(text)
        return options

    return [str(value)]


def _normalize_question_type(answer_format: str) -> str:
    return "true_false" if answer_format == "true_false" else "multiple_choice"


def _context_from_task_row(task_type: str, task_row: pd.Series) -> str:
    context: dict[str, Any] = {"task_type": task_type}
    for key in (
        "category",
        "sub_task",
        "question_type",
        "question_subtype",
        "domain",
        "task",
        "meta_info",
    ):
        if key in task_row:
            value = task_row[key]
            try:
                if pd.isna(value):
                    continue
            except (TypeError, ValueError):
                pass
            context[key] = _jsonable(value)
    return json.dumps(context, ensure_ascii=False, sort_keys=True)


def _values_and_timestamps(task_type: str, task_row: pd.Series) -> tuple[Any, Any]:
    if task_type == "temporal_relationship":
        return task_row["prefix_ts"], task_row.get("prefix_timestamps")
    if task_type == "regular_vs_irregular_discrimination" and "input_ts" in task_row:
        return task_row["input_ts"], None
    return task_row["irregular_ts"], task_row.get("timestamps")


@dataclass(frozen=True)
class TsirBenchmarkExample:
    question_id: int
    cleaned_row: pd.Series
    task_row: pd.Series


class TsirBenchmarkAdapter:
    def __init__(self, benchmark_dir: Path) -> None:
        self.benchmark_dir = benchmark_dir
        self._examples = self._build_examples()

    @classmethod
    def from_benchmark_path(cls, benchmark_path: Path) -> "TsirBenchmarkAdapter":
        return cls(benchmark_path.resolve().parent)

    def _build_examples(self) -> dict[int, TsirBenchmarkExample]:
        gtool = pd.read_parquet(self.benchmark_dir / "irts_gtool.parquet")
        cleaned = pd.read_parquet(self.benchmark_dir / "irts_cleaned_benchmark.parquet")
        task_frames = {
            task_type: pd.read_parquet(self.benchmark_dir / filename).reset_index(drop=True)
            for task_type, filename in TASK_FILES.items()
        }
        offsets = {task_type: 0 for task_type in TASK_FILES}
        examples: dict[int, TsirBenchmarkExample] = {}

        for question_id, gtool_row in gtool.iterrows():
            task_type = str(gtool_row["task_type"])
            if task_type not in task_frames:
                raise ValueError(f"Unknown task_type in irts_gtool.parquet: {task_type!r}")
            offset = offsets[task_type]
            task_frame = task_frames[task_type]
            if offset >= len(task_frame):
                raise ValueError(f"Too many gtool rows for task_type={task_type!r}")
            offsets[task_type] += 1
            examples[int(question_id)] = TsirBenchmarkExample(
                question_id=int(question_id),
                cleaned_row=cleaned.iloc[int(question_id)],
                task_row=task_frame.iloc[offset],
            )

        return examples

    def to_task_input(self, row: pd.Series) -> TaskInput:
        question_id = int(row["question_id"])
        example = self._examples.get(question_id)
        if example is None:
            raise ValueError(f"question_id {question_id} is not present in irts_gtool.parquet")

        task_type = str(row["task_type"])
        raw_values, raw_timestamps = _values_and_timestamps(task_type, example.task_row)
        values = _as_series_values(raw_values)
        timestamps = _as_timestamps(raw_timestamps, _sequence_length(values))
        answer_format = str(row["answer_format"])

        return TaskInput(
            values=values,
            timestamps=timestamps,
            context=_context_from_task_row(task_type, example.task_row),
            question=str(row["question"]),
            options=_format_options(example.task_row.get("choices"), answer_format),
            qtype=_normalize_question_type(answer_format),
        )


def trace_tool_calls(trace: Trace) -> list[dict[str, Any]]:
    calls = []
    for event in trace.events:
        if isinstance(event, CallTool):
            calls.append(
                {
                    "id": None,
                    "name": event.tool_name,
                    "arguments": _jsonable(event.params),
                    "provider": "tsir",
                    "raw": _jsonable(event.model_dump(mode="json")),
                }
            )
    return calls


def trace_tool_results(trace: Trace) -> list[dict[str, Any]]:
    results = []
    for event in trace.events:
        if isinstance(event, ToolResult):
            results.append(
                {
                    "call_id": None,
                    "tool_name": event.tool_name,
                    "arguments": _jsonable(event.params),
                    "success": event.success,
                    "output": _jsonable(event.return_value),
                    "error_type": None if event.success else "ToolRuntimeError",
                    "error_message": event.error,
                }
            )
    return results


def _pretty_json(value: Any) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False, indent=2)


def _format_trace_event(index: int, event: Any) -> str:
    title = event.__class__.__name__
    if isinstance(event, Answer):
        return (
            f"## Step {index}: Answer\n"
            f"label: {event.label}\n"
            f"rationale: {event.rationale or '(none)'}"
        )
    if isinstance(event, CallTool):
        return (
            f"## Step {index}: Call Tool - {event.tool_name}\n"
            f"rationale: {event.rationale or '(none)'}\n"
            f"params:\n{_pretty_json(event.params)}"
        )
    if isinstance(event, ToolResult):
        status = "success" if event.success else "error"
        body = _pretty_json(event.return_value if event.success else event.error)
        return (
            f"## Step {index}: Tool Result - {event.tool_name}\n"
            f"status: {status}\n"
            f"params:\n{_pretty_json(event.params)}\n"
            f"output:\n{body}"
        )
    if hasattr(event, "model_dump"):
        return f"## Step {index}: {title}\n{_pretty_json(event.model_dump(mode='json'))}"
    return f"## Step {index}: {title}\n{event}"


def trace_to_text(trace: Trace) -> str:
    sections = ["# TSIR Trace"]
    sections.append(
        "## Summary\n"
        f"final_answer: {trace.final_answer if trace.final_answer is not None else '(none)'}\n"
        f"incomplete: {trace.incomplete}\n"
        f"api_calls: {trace.n_api_calls}\n"
        f"wall_clock_seconds: {trace.wall_clock_seconds:.3f}"
    )

    if trace.observation is not None:
        sections.append(f"## Observation\n{_pretty_json(trace.observation.model_dump(mode='json'))}")

    if trace.events:
        sections.extend(_format_trace_event(index, event) for index, event in enumerate(trace.events, 1))
    else:
        sections.append("## Events\n(none)")

    return "\n\n".join(sections)


def tsir_base_result(
    row: pd.Series,
    config: ModelConfig,
    *,
    use_tools: bool,
) -> dict[str, Any]:
    question_id = int(row["question_id"])
    seed = config.base_seed + question_id
    return {
        "question_id": question_id,
        "task_type": row["task_type"],
        "question": row["question"],
        "answer_format": row["answer_format"],
        "answer": row["answer"],
        "golden_tool_set": json.dumps(_jsonable(row["golden_tool_set"]), ensure_ascii=False),
        "agent_answer": "",
        "score": 0,
        "raw_response": "",
        "parsed_response": "",
        "response_metadata": "",
        "error_type": "",
        "error_message": "",
        "provider": config.provider,
        "model_config": config.name,
        "model": config.base_model,
        "renderer": config.renderer or "",
        "prompt_builder": config.prompt_builder,
        "use_tools": use_tools,
        "temperature": config.temperature,
        "top_p": config.top_p if config.top_p is not None else "",
        "top_k": config.top_k if config.top_k is not None else "",
        "max_tokens": config.max_tokens if config.max_tokens is not None else -1,
        "seed": seed,
        "raw_tool_calls": "",
        "tool_trace": "",
        "num_tool_calls": 0,
    }

