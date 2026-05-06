# Result Evaluation

`evaluate_result_file.py` summarizes a result CSV produced by `eval_new/run_eval.py`.
It reports score by `task_type`, with an `Overall` row for the full file.

## Basic Usage

```powershell
.\.venv\Scripts\python.exe .\eval_new\results\evaluate_result_file.py .\eval_new\results\irts_cleaned_smoke_qwen3_6_no_tools.csv
```

The script prints a score table with:

- `Rows`: number of evaluated rows.
- `Correct`: number of rows with `score == 1`.
- `Accuracy`: `Correct / Rows`.

## Tool Match Evaluation

For tool-use runs, add `--use-tools True`:

```powershell
.\.venv\Scripts\python.exe .\eval_new\results\evaluate_result_file.py .\eval_new\results\irts_cleaned_ids_qwen3_6_with_tools_smoke.csv --use-tools True
```

The script compares called tools from `raw_tool_calls` or `tool_trace` against
`golden_tool_set` in `eval_new/benchmark/irts_cleaned_benchmark.parquet`.
Tool match is reported by `task_type` and overall.

- `exact_match`: called tool set exactly equals the golden tool set.
- `partial_match`: called and golden tool sets overlap, but are not identical.
- `complete_mismatch`: called and golden tool sets do not overlap, or exactly one side is empty.

## Markdown Report

Add `--output-to-file True` to write `evaluation_report.md` next to the input CSV:

```powershell
.\.venv\Scripts\python.exe .\eval_new\results\evaluate_result_file.py .\eval_new\results\irts_cleaned_ids_qwen3_6_with_tools_smoke.csv --use-tools True --output-to-file True
```

The report includes run metadata, score summary, tool match summary when enabled,
and the tool match definitions.
