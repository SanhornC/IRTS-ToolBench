# Cleaned Benchmark

`irts_cleaned_benchmark.parquet` is a self-contained benchmark file generated
from the task-specific question parquet files and `irts_gtool.parquet`.

Run the generator from the repository root:

```powershell
.\.venv\Scripts\python.exe .\eval_new\benchmark\create_cleaned_benchmark.py
```

## Conversion Summary

The generator uses `irts_gtool.parquet` as the source of row order,
`question_id`, `task_type`, `answer`, and `golden_tool_set`. For each
`task_type`, it aligns rows with the corresponding `*_questions.parquet` file
by task-local row order, not by question text. This is necessary because some
`irts_gtool.input_question` values contain extra context that is not identical
to the raw task question text.

The cleaned `question` is built from the original task question plus only the
extra context needed to make it self-contained. Answer-leaking fields such as
`correct_value`, `ground_truth`, `ground_truth_ts`, `obs_rate`,
`correct_interval`, `gt_category`, `gt_subtype`, and `input_ts_type` are not
included.

Original answer-format instructions such as `Respond ONLY with...` and
`Please only output...` are removed when they appear in the task question.
The expected output format is stored separately in `answer_format`, so prompt
builders can add one consistent instruction at inference time.

Extra context is added only where needed:

- `classification`: prepends `Irregular time series` and `Meta description`.
- `regular_vs_irregular_discrimination`: prepends A/B choice mapping for
  multiple-choice rows.
- `regularity_recovery`: prepends `Meta description`, `Irregular time series`,
  and `Timestamps`.
- `temporal_relationship`: prepends `Meta description`, `Prefix time series`,
  `Prefix timestamps`, and `Full timestamps`.

Other tasks already contain the necessary series, metadata, timestamps, and
choices in their original question text.

## Columns

- `question_id`: Original global row index from `irts_gtool.parquet`.
- `task_type`: Benchmark task category from `irts_gtool.parquet`.
- `question`: Self-contained question text. It contains the task content and
  required non-answer context, but does not contain a unified answer-format
  instruction.
- `answer_format`: Legal final-answer format. Values are:
  - `multiple_choice_abcd`: answer must be one of `A`, `B`, `C`, `D`.
  - `multiple_choice_abc`: answer must be one of `A`, `B`, `C`.
  - `multiple_choice_ab`: answer must be one of `A`, `B`.
  - `true_false`: answer must be one of `T`, `F`.
- `answer`: Gold answer normalized to a single character.
- `golden_tool_set`: Tool-use metadata copied from `irts_gtool.parquet`.

## Usage For Evaluation

Use `irts_cleaned_benchmark.parquet` as the single benchmark source for both
no-tool and with-tool zero-shot evaluation.

At prompt-build time:

1. Read `question` as the full task content.
2. Use `answer_format` to append one consistent final-answer instruction.
3. For with-tool runs, add the tool-use system or user instruction as needed.
4. Do not add task-specific source columns again; required context is already
   embedded in `question`.
5. Use `answer` for scoring and `golden_tool_set` for tool-use analysis.

