"""Create a self-contained benchmark parquet from the task-specific files."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BENCHMARK_DIR = Path(__file__).resolve().parent
OUTPUT_FILENAME = "irts_cleaned_benchmark.parquet"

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

REQUIRED_INPUT_FILES = {"irts_gtool.parquet", *TASK_FILES.values()}
VALID_ANSWERS = {"A", "B", "C", "D", "T", "F"}
ANSWER_FORMAT_CHOICES = {
    "multiple_choice_abcd": {"A", "B", "C", "D"},
    "multiple_choice_abc": {"A", "B", "C"},
    "multiple_choice_ab": {"A", "B"},
    "true_false": {"T", "F"},
}

RESPOND_LETTER_LINE = "Respond ONLY with the letter of the correct choice (A, B, C, D)."


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _to_jsonable(value.item())
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def format_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(_to_jsonable(value), ensure_ascii=False)


def normalize_answer(value: Any) -> str:
    text = str(value).strip()
    lower = text.lower()
    if lower == "true":
        text = "T"
    elif lower == "false":
        text = "F"
    text = text.upper()
    if len(text) != 1 or text not in VALID_ANSWERS:
        raise ValueError(f"Invalid answer value after normalization: {value!r}")
    return text


def check_input_files() -> None:
    existing_parquets = {path.name for path in BENCHMARK_DIR.glob("*.parquet")}
    existing_inputs = existing_parquets - {OUTPUT_FILENAME}
    missing = sorted(REQUIRED_INPUT_FILES - existing_inputs)
    unexpected_inputs = sorted(existing_inputs - REQUIRED_INPUT_FILES)
    if missing:
        raise FileNotFoundError(f"Missing required benchmark parquet file(s): {missing}")
    if unexpected_inputs:
        raise ValueError(
            "Unexpected parquet file(s) in benchmark directory. "
            f"Only input files plus {OUTPUT_FILENAME!r} are expected: {unexpected_inputs}"
        )


def strip_answer_instruction(task_type: str, question: str, question_type: str | None) -> str:
    question = question.strip()

    if task_type == "characterization":
        return _strip_exact_final_line(
            question,
            {
                "Respond ONLY with True or False.",
                "Respond ONLY with A, B, C, or D.",
            },
        )

    if task_type == "classification":
        if question_type == "multiple_choices":
            return _strip_exact_final_line(question, {"Please only output A, B, C, or D."})
        return _strip_suffix(question, " Please only output T or F.")

    if task_type == "forecasting":
        return _strip_exact_final_line(question, {RESPOND_LETTER_LINE})

    if task_type == "regular_vs_irregular_discrimination":
        return _strip_exact_final_line(
            question,
            {
                "Respond ONLY with T or F.",
                "Respond ONLY with A or B.",
            },
        )

    if task_type in {"regularity_recovery", "temporal_relationship"}:
        return _remove_exact_line(question, RESPOND_LETTER_LINE)

    return question


def _strip_exact_final_line(text: str, final_lines: set[str]) -> str:
    lines = text.rstrip().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[-1].strip() in final_lines:
        lines.pop()
    return "\n".join(lines).strip()


def _remove_exact_line(text: str, line_to_remove: str) -> str:
    lines = [line for line in text.splitlines() if line.strip() != line_to_remove]
    return "\n".join(lines).strip()


def _strip_suffix(text: str, suffix: str) -> str:
    stripped = text.rstrip()
    if stripped.endswith(suffix):
        return stripped[: -len(suffix)].rstrip()
    return stripped


def build_clean_question(task_type: str, row: pd.Series) -> str:
    question_type = str(row.get("question_type", "")) if "question_type" in row else None
    question = strip_answer_instruction(task_type, str(row["question"]), question_type)
    prefix_lines = context_prefix_lines(task_type, row)
    if prefix_lines:
        return "\n".join(prefix_lines).strip() + "\n\n" + question
    return question


def infer_answer_format(task_type: str, row: pd.Series, answer: str) -> str:
    if answer in {"T", "F"}:
        return "true_false"
    if task_type == "regular_vs_irregular_discrimination":
        if str(row.get("question_type", "")) == "multiple_choices":
            return "multiple_choice_ab"
    if task_type == "irregularity_cause_attribution":
        return "multiple_choice_abc"
    return "multiple_choice_abcd"


def context_prefix_lines(task_type: str, row: pd.Series) -> list[str]:
    if task_type == "classification":
        return [
            f"Irregular time series: {format_value(row['irregular_ts'])}",
            f"Meta description: {format_value(row['meta_info'])}",
        ]

    if task_type == "regular_vs_irregular_discrimination":
        if str(row.get("question_type", "")) == "multiple_choices":
            return [f"Choices: {format_choices(row['choices'])}"]
        return []

    if task_type == "regularity_recovery":
        return [
            f"Meta description: {format_value(row['meta_info'])}",
            f"Irregular time series: {format_value(row['irregular_ts'])}",
            f"Timestamps: {format_value(row['timestamps'])}",
        ]

    if task_type == "temporal_relationship":
        return [
            f"Meta description: {format_value(row['meta_info'])}",
            f"Prefix time series: {format_value(row['prefix_ts'])}",
            f"Prefix timestamps: {format_value(row['prefix_timestamps'])}",
            f"Full timestamps: {format_value(row['timestamps'])}",
        ]

    return []


def format_choices(value: Any) -> str:
    value = _to_jsonable(value)
    if isinstance(value, dict):
        return "; ".join(f"{key}: {item}" for key, item in value.items())
    if isinstance(value, list):
        return "; ".join(str(item) for item in value)
    return str(value)


def load_task_frames() -> dict[str, pd.DataFrame]:
    return {
        task_type: pd.read_parquet(BENCHMARK_DIR / filename).reset_index(drop=True)
        for task_type, filename in TASK_FILES.items()
    }


def build_cleaned_benchmark() -> pd.DataFrame:
    check_input_files()
    gtool = pd.read_parquet(BENCHMARK_DIR / "irts_gtool.parquet")
    task_frames = load_task_frames()
    task_offsets = {task_type: 0 for task_type in TASK_FILES}
    records: list[dict[str, Any]] = []

    for question_id, gtool_row in gtool.iterrows():
        task_type = str(gtool_row["task_type"])
        if task_type not in task_frames:
            raise ValueError(f"Unknown task_type in irts_gtool.parquet: {task_type!r}")

        task_frame = task_frames[task_type]
        offset = task_offsets[task_type]
        if offset >= len(task_frame):
            raise ValueError(f"Too many irts_gtool rows for task_type={task_type!r}")

        task_row = task_frame.iloc[offset]
        task_offsets[task_type] += 1

        gtool_answer = normalize_answer(gtool_row["answer"])
        task_answer = normalize_answer(task_row["answer"])
        if gtool_answer != task_answer:
            raise ValueError(
                "Answer alignment failed for "
                f"question_id={question_id}, task_type={task_type!r}: "
                f"gtool={gtool_answer!r}, task_file={task_answer!r}"
            )

        records.append(
            {
                "question_id": int(question_id),
                "task_type": task_type,
                "question": build_clean_question(task_type, task_row),
                "answer_format": infer_answer_format(task_type, task_row, gtool_answer),
                "answer": gtool_answer,
                "golden_tool_set": gtool_row["golden_tool_set"],
            }
        )

    for task_type, offset in task_offsets.items():
        expected = len(task_frames[task_type])
        if offset != expected:
            raise ValueError(
                f"Unused rows remain for task_type={task_type!r}: used={offset}, expected={expected}"
            )

    cleaned = pd.DataFrame.from_records(
        records,
        columns=[
            "question_id",
            "task_type",
            "question",
            "answer_format",
            "answer",
            "golden_tool_set",
        ],
    )
    validate_cleaned_benchmark(cleaned, gtool)
    return cleaned


def validate_cleaned_benchmark(cleaned: pd.DataFrame, gtool: pd.DataFrame) -> None:
    if len(cleaned) != len(gtool):
        raise ValueError(f"Row count mismatch: cleaned={len(cleaned)}, gtool={len(gtool)}")
    expected_ids = list(gtool.index.astype(int))
    if cleaned["question_id"].tolist() != expected_ids:
        raise ValueError("question_id does not match irts_gtool original index order.")
    if cleaned["task_type"].astype(str).tolist() != gtool["task_type"].astype(str).tolist():
        raise ValueError("task_type does not match irts_gtool order.")
    if cleaned["answer"].tolist() != [normalize_answer(answer) for answer in gtool["answer"]]:
        raise ValueError("answer does not match irts_gtool order.")
    invalid_answers = sorted(set(cleaned["answer"]) - VALID_ANSWERS)
    if invalid_answers:
        raise ValueError(f"Invalid answers in cleaned benchmark: {invalid_answers}")
    invalid_formats = sorted(set(cleaned["answer_format"]) - set(ANSWER_FORMAT_CHOICES))
    if invalid_formats:
        raise ValueError(f"Invalid answer_format values in cleaned benchmark: {invalid_formats}")
    bad_format_rows = cleaned[
        [
            answer not in ANSWER_FORMAT_CHOICES[answer_format]
            for answer, answer_format in zip(cleaned["answer"], cleaned["answer_format"])
        ]
    ]
    if not bad_format_rows.empty:
        preview = bad_format_rows[["question_id", "task_type", "answer_format", "answer"]].head()
        raise ValueError(f"answer_format does not allow answer for row(s):\n{preview}")
    if cleaned["question"].isna().any() or cleaned["question"].astype(str).str.strip().eq("").any():
        raise ValueError("Cleaned benchmark contains empty question text.")


def main() -> None:
    cleaned = build_cleaned_benchmark()
    output_path = BENCHMARK_DIR / OUTPUT_FILENAME
    cleaned.to_parquet(output_path, index=False)
    print(f"Wrote {len(cleaned)} rows to {output_path}")
    print(cleaned["task_type"].value_counts().sort_index().to_string())
    print(cleaned["answer_format"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
