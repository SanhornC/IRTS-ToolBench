from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


sys.dont_write_bytecode = True

BASE_DIR = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = BASE_DIR / "benchmark" / "irts_cleaned_benchmark.parquet"
TOOL_CALL_COLUMNS = ("raw_tool_calls", "tool_trace")
TOOL_MATCH_LABELS = ("exact_match", "partial_match", "complete_mismatch")
REPORT_FILENAME = "evaluation_report.md"


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Boolean arguments must be True or False.")


def require_columns(df: pd.DataFrame, columns: set[str], source_name: str) -> None:
    missing = sorted(columns - set(df.columns))
    if missing:
        raise ValueError(f"{source_name} is missing required column(s): {', '.join(missing)}")


def validate_scores(df: pd.DataFrame) -> pd.Series:
    require_columns(df, {"score"}, "Input CSV")
    scores = pd.to_numeric(df["score"], errors="coerce")
    if scores.isna().any():
        bad_rows = scores[scores.isna()].index[:5].tolist()
        raise ValueError(f"Input CSV contains non-numeric score value(s) at row(s): {bad_rows}")

    unique_scores = set(scores.unique().tolist())
    if not unique_scores.issubset({0, 1, 0.0, 1.0}):
        raise ValueError("Input CSV score values must be 0 or 1.")
    return scores


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def normalize_tool_name(value: Any) -> str | None:
    if is_missing(value):
        return None
    name = str(value).strip()
    if not name:
        return None
    return name.upper()


def normalize_tool_set(value: Any) -> set[str]:
    if is_missing(value):
        return set()
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == "nan":
            return set()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            cleaned = text.strip("[]")
            if not cleaned:
                return set()
            parsed = cleaned.replace(",", " ").replace("'", " ").replace('"', " ").split()
    elif isinstance(value, dict):
        parsed = value.values()
    elif isinstance(value, (list, tuple, set)):
        parsed = value
    elif hasattr(value, "tolist"):
        parsed = value.tolist()
    else:
        parsed = [value]

    tools: set[str] = set()
    for item in parsed:
        if isinstance(item, dict):
            for key in ("name", "tool_name", "tool"):
                name = normalize_tool_name(item.get(key))
                if name:
                    tools.add(name)
                    break
        else:
            name = normalize_tool_name(item)
            if name:
                tools.add(name)
    return tools


def parse_json_list(value: Any, column_name: str, row_index: int) -> list[Any]:
    if is_missing(value):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Failed to parse {column_name} as JSON at input row {row_index}: {exc}"
        ) from exc
    if not isinstance(parsed, list):
        raise ValueError(f"{column_name} must contain a JSON list at input row {row_index}.")
    return parsed


def called_tools_from_row(row: pd.Series, row_index: int) -> set[str]:
    raw_calls = parse_json_list(row.get("raw_tool_calls"), "raw_tool_calls", row_index)
    tools = normalize_tool_set(raw_calls)
    if tools:
        return tools

    trace = parse_json_list(row.get("tool_trace"), "tool_trace", row_index)
    return normalize_tool_set(trace)


def classify_tool_match(called_tools: set[str], golden_tools: set[str]) -> str:
    if called_tools == golden_tools:
        return "exact_match"
    if not called_tools or not golden_tools:
        return "complete_mismatch"
    if called_tools.isdisjoint(golden_tools):
        return "complete_mismatch"
    return "partial_match"


def load_golden_tool_sets(question_ids: pd.Series) -> dict[int, set[str]]:
    if not BENCHMARK_PATH.exists():
        raise ValueError(f"Benchmark parquet file not found: {BENCHMARK_PATH}")

    benchmark = pd.read_parquet(BENCHMARK_PATH)
    require_columns(benchmark, {"question_id", "golden_tool_set"}, "Benchmark parquet")

    golden_by_question_id = {
        int(question_id): normalize_tool_set(golden_tools)
        for question_id, golden_tools in zip(
            benchmark["question_id"],
            benchmark["golden_tool_set"],
        )
    }
    missing_ids = sorted(set(question_ids.astype(int).tolist()) - set(golden_by_question_id))
    if missing_ids:
        preview = missing_ids[:10]
        raise ValueError(f"Question id(s) are missing from the benchmark: {preview}")
    return golden_by_question_id


def _ordered_groups(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    groups = [("Overall", df)]
    for task_type in sorted(df["task_type"].dropna().astype(str).unique().tolist()):
        groups.append((task_type, df[df["task_type"].astype(str) == task_type]))
    return groups


def build_score_summary(df: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    require_columns(df, {"task_type"}, "Input CSV")
    rows: list[dict[str, Any]] = []
    for task_type, group in _ordered_groups(df):
        group_scores = scores.loc[group.index]
        total = len(group_scores)
        correct = int(group_scores.sum())
        rows.append(
            {
                "task_type": task_type,
                "num_rows": total,
                "num_correct": correct,
                "accuracy": correct / total if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def add_tool_match_labels(df: pd.DataFrame) -> pd.DataFrame:
    require_columns(df, {"question_id", "task_type"}, "Input CSV")
    if not any(column in df.columns for column in TOOL_CALL_COLUMNS):
        raise ValueError(
            "Input CSV is missing tool-use record columns. Expected at least one of: "
            + ", ".join(TOOL_CALL_COLUMNS)
        )

    question_ids = pd.to_numeric(df["question_id"], errors="coerce")
    if question_ids.isna().any():
        bad_rows = question_ids[question_ids.isna()].index[:5].tolist()
        raise ValueError(f"Input CSV contains invalid question_id value(s) at row(s): {bad_rows}")
    if not question_ids.eq(question_ids.astype(int)).all():
        raise ValueError("Input CSV question_id values must be integers.")

    output = df.copy()
    golden_by_question_id = load_golden_tool_sets(question_ids)
    match_labels: list[str] = []
    for row_index, row in df.iterrows():
        question_id = int(question_ids.loc[row_index])
        called_tools = called_tools_from_row(row, int(row_index))
        golden_tools = golden_by_question_id[question_id]
        match_labels.append(classify_tool_match(called_tools, golden_tools))
    output["tool_match"] = match_labels
    return output


def build_tool_match_summary(df_with_matches: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for task_type, group in _ordered_groups(df_with_matches):
        total = len(group)
        counts = Counter(group["tool_match"].tolist())
        row: dict[str, Any] = {"task_type": task_type, "num_rows": total}
        for label in TOOL_MATCH_LABELS:
            row[label] = counts[label]
            row[f"{label}_rate"] = counts[label] / total if total else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _format_rate(value: Any) -> str:
    return f"{float(value) * 100.0:.2f}%"


def markdown_table(
    df: pd.DataFrame,
    columns: list[str],
    headers: list[str],
    *,
    rate_columns: set[str] | None = None,
) -> str:
    rate_columns = rate_columns or set()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if column in rate_columns:
                values.append(_format_rate(value))
            elif isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def score_summary_table(score_summary: pd.DataFrame) -> str:
    return markdown_table(
        score_summary,
        ["task_type", "num_rows", "num_correct", "accuracy"],
        ["Task Type", "Rows", "Correct", "Accuracy"],
        rate_columns={"accuracy"},
    )


def tool_match_summary_table(tool_summary: pd.DataFrame) -> str:
    return markdown_table(
        tool_summary,
        [
            "task_type",
            "num_rows",
            "exact_match",
            "exact_match_rate",
            "partial_match",
            "partial_match_rate",
            "complete_mismatch",
            "complete_mismatch_rate",
        ],
        [
            "Task Type",
            "Rows",
            "Exact Match",
            "Exact Rate",
            "Partial Match",
            "Partial Rate",
            "Complete Mismatch",
            "Mismatch Rate",
        ],
        rate_columns={
            "exact_match_rate",
            "partial_match_rate",
            "complete_mismatch_rate",
        },
    )


def extract_run_metadata(df: pd.DataFrame, input_csv: Path, args: argparse.Namespace) -> list[tuple[str, str]]:
    metadata: list[tuple[str, str]] = [
        ("Input CSV", str(input_csv)),
        ("Use tools", str(args.use_tools)),
        ("Rows", str(len(df))),
    ]
    for column in (
        "provider",
        "model_config",
        "model",
        "renderer",
        "prompt_builder",
        "use_tools",
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
    ):
        if column not in df.columns:
            continue
        values = sorted(str(value) for value in df[column].dropna().unique().tolist())
        if values:
            metadata.append((column, ", ".join(values)))
    return metadata


def metadata_table(metadata: list[tuple[str, str]]) -> str:
    df = pd.DataFrame(metadata, columns=["field", "value"])
    return markdown_table(df, ["field", "value"], ["Field", "Value"])


def tool_match_explanation() -> str:
    return "\n".join(
        [
            "- `exact_match`: the called tool set is exactly the same as the benchmark golden tool set.",
            "- `partial_match`: the called and golden tool sets overlap, but they are not identical.",
            "- `complete_mismatch`: the called and golden tool sets do not overlap, or exactly one side is empty.",
        ]
    )


def build_report(
    *,
    df: pd.DataFrame,
    args: argparse.Namespace,
    score_summary: pd.DataFrame,
    tool_summary: pd.DataFrame | None,
) -> str:
    sections = [
        "# Evaluation Report",
        "",
        "## Run Metadata",
        metadata_table(extract_run_metadata(df, args.input_csv, args)),
        "",
        "## Score Summary",
        score_summary_table(score_summary),
    ]
    if tool_summary is not None:
        sections.extend(
            [
                "",
                "## Tool Match Summary",
                tool_match_summary_table(tool_summary),
                "",
                "## Tool Match Definitions",
                tool_match_explanation(),
            ]
        )
    else:
        sections.extend(
            [
                "",
                "## Tool Match Summary",
                "Tool matching was not evaluated because `--use-tools` is False.",
            ]
        )
    return "\n".join(sections) + "\n"


def print_summary(score_summary: pd.DataFrame, tool_summary: pd.DataFrame | None) -> None:
    print("Score summary:")
    print(score_summary_table(score_summary))

    print("")
    if tool_summary is None:
        print("Tool matching was not evaluated because --use-tools is False.")
        return


    print("Tool match summary:")
    print(tool_match_summary_table(tool_summary))
    print("")
    print("Tool match definitions:")
    print(tool_match_explanation())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a result CSV and optionally summarize tool-set matching."
    )
    parser.add_argument("input_csv", type=Path, help="Path to the result CSV file.")
    parser.add_argument(
        "--use_tools",
        "--use-tools",
        type=parse_bool,
        default=False,
        help="Whether to evaluate tool-use matching. Use True or False. Defaults to False.",
    )
    parser.add_argument(
        "--output_to_file",
        "--output-to-file",
        type=parse_bool,
        default=False,
        help=(
            f"Whether to write {REPORT_FILENAME} next to the input CSV. "
            "Use True or False. Defaults to False."
        ),
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if not args.input_csv.exists():
            raise ValueError(f"Input CSV file not found: {args.input_csv}")
        df = pd.read_csv(args.input_csv)
        if df.empty:
            raise ValueError("Input CSV is empty.")

        require_columns(df, {"task_type"}, "Input CSV")
        scores = validate_scores(df)
        score_summary = build_score_summary(df, scores)
        df_with_matches = add_tool_match_labels(df) if args.use_tools else None
        tool_summary = (
            build_tool_match_summary(df_with_matches)
            if df_with_matches is not None
            else None
        )
        print_summary(score_summary, tool_summary)
        if args.output_to_file:
            output_path = args.input_csv.parent / REPORT_FILENAME
            output_path.write_text(
                build_report(
                    df=df,
                    args=args,
                    score_summary=score_summary,
                    tool_summary=tool_summary,
                ),
                encoding="utf-8",
            )
            print("")
            print(f"Wrote evaluation report to {output_path}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
