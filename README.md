# IRTS-ToolBench: A Benchmark for Irregular Time Series Question Answering via Tool-Grounded Reasoning

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)
![Questions: 1700](https://img.shields.io/badge/Questions-1700-green.svg)
![Tasks: 10](https://img.shields.io/badge/Tasks-10-green.svg)

---

## Overview

**IRTS-ToolBench** is a benchmark of **1,700 questions** spanning **10 task types** and **13 real-world domains**, designed to evaluate the ability of large language models (LLMs) and AI agents to perform *irregular univariate time-series question answering (TSQA)*. The benchmark probes three qualitatively distinct capabilities:

1. **Standard Reasoning** — tasks solvable by a capable LLM given the series in textual form (anomaly detection, classification, characterization).
2. **Irregularity-Specific Reasoning** — tasks that explicitly require understanding of missing observations, irregular sampling, and temporal gaps (cause attribution, missingness, severity estimation).
3. **Regularity–Irregularity Interface Reasoning** — tasks at the boundary between regular and irregular series, requiring discrimination, recovery, and interface-level analysis (regular vs. irregular discrimination, regularity recovery, temporal relationship, forecasting).

Each question is paired with a **golden tool set** identifying which tools from the IRTS tool library an ideal agent should invoke, enabling both accuracy evaluation and tool-selection analysis.

---

## Benchmark Statistics

| Task | Category | Format | Samples |
| --- | --- | --- | --- |
| Anomaly Detection | Standard Reasoning | MC (ABCD) | 250 |
| Classification | Standard Reasoning | MC / TF | 150 |
| Characterization | Standard Reasoning | MC / TF | 100 |
| Temporal Relationship | Standard Reasoning | MC (ABCD) | 150 |
| Irregularity Cause Attribution | Irregularity-Specific Reasoning | MC (ABC) | 100 |
| Missingness Reasoning | Irregularity-Specific Reasoning | MC (ABCD) | 100 |
| Irregularity Severity Estimation | Irregularity-Specific Reasoning | MC (ABCD) | 150 |
| Regular vs. Irregular Discrimination | Regularity–Irregularity Interface | MC / TF | 400 |
| Regularity Recovery | Regularity–Irregularity Interface | MC (ABCD) | 150 |
| Forecasting | Regularity–Irregularity Interface | MC (ABCD) | 150 |
| **Total** | | | **1,700** |

*MC = multiple choice; TF = true/false. ABCD/ABC/AB denote the number of answer choices.*

---

## Repository Structure

```
IRTS-ToolBench/
├── run_eval.py                            # Primary evaluation CLI
├── evaluator/
│   ├── runner.py                          # Core evaluation logic and answer extraction
│   ├── model_configs.py                   # Named model configurations
│   ├── paths.py                           # Path constants (all relative)
│   ├── prompts.py                         # Prompt builders
│   ├── tsir_adapter.py                    # TSIR agent ↔ benchmark bridge
│   ├── tsir_tinker_client.py              # Structured LLM client for TSIR (Tinker backend)
│   ├── tsir_openai_chat_client.py         # Structured LLM client for TSIR (OpenAI-compat.)
│   └── api_clients/                       # API client protocol + implementations
├── benchmark/
│   ├── irts_cleaned_benchmark.parquet     # ★ The single benchmark dataset (tracked)
│   └── create_cleaned_benchmark.py        # Script to regenerate the dataset from raw files
├── results/
│   └── evaluate_result_file.py            # Post-evaluation analysis CLI
├── tool_calling/                          # Provider-neutral tool-calling helpers
│   ├── adapters.py                        # Convert tool schemas for OpenAI / Tinker
│   ├── executor.py                        # Sequential tool executor
│   ├── formatters.py                      # Format tool results as API messages
│   ├── parsers.py                         # Parse tool-call responses
│   └── schemas.py                         # ToolCall / ToolExecutionResult dataclasses
├── tsir_agent/                            # TSIR Observer → Planner → Executor → Verifier
│   ├── agent.py                           # Main TSIRAgent loop
│   ├── observer.py / planner.py / verifier.py
│   ├── schemas.py                         # TaskInput, Trace, PlannerAction, etc.
│   └── llm/                               # LLM backend adapters (Tinker, OpenAI-compatible)
├── tools/                                 # Time-series tool library (30 tools)
│   ├── irregularity_operators/            # 7 irregularity-aware tools
│   └── advanced_analytical_tools/        # 23 analytical tools
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
# 1. Clone the repository
git clone <repo_url>
cd IRTS-ToolBench

# 2. Create and activate a conda environment (Python 3.11 required)
conda create -n irts_eval python=3.11
conda activate irts_eval

# 3. Install PyPI dependencies
pip install -r requirements.txt
```

### API Keys

API keys are loaded from a `.env` file at the repo root (auto-loaded by `run_eval.py`) or from shell exports.

**Tinker backend** (`qwen3_6`, `qwen3_5_4b` configs — proprietary inference API):
```bash
# Option A: .env file (auto-loaded)
echo "TINKER_API_KEY='<your-key>'" > .env
# Option B: shell export
export TINKER_API_KEY="<your-key>"
```

**OpenAI-compatible backend** (`deepseek_v4_flash` and any custom `--api-base-url` config):
```bash
export DEEPSEEK_API_KEY="<your-key>"   # used by the deepseek_v4_flash config
# or use the generic fallback:
export OPENAI_API_KEY="<your-key>"
```

**Anthropic backend** (optional TSIR-agent path via `tsir_agent/llm/anthropic.py`):
```bash
export ANTHROPIC_API_KEY="<your-key>"
```

---

## Dataset

The benchmark dataset is a single self-contained parquet file:

```
benchmark/irts_cleaned_benchmark.parquet
```

**Schema** (6 columns, 1,700 rows):

| Column | Type | Description |
| --- | --- | --- |
| `question_id` | int | Global row index (0–1699) |
| `task_type` | str | One of the 10 benchmark tasks |
| `question` | str | Self-contained question text with embedded series data |
| `answer_format` | str | `multiple_choice_abcd`, `multiple_choice_abc`, `multiple_choice_ab`, or `true_false` |
| `answer` | str | Gold answer: single character `A`–`D`, `T`, or `F` |
| `golden_tool_set` | list | Ideal tool names an agent should call (empty list if no tools needed) |

**Loading the dataset:**

```python
import pandas as pd

df = pd.read_parquet("benchmark/irts_cleaned_benchmark.parquet")
print(df.columns.tolist())
# ['question_id', 'task_type', 'question', 'answer_format', 'answer', 'golden_tool_set']

print(df["task_type"].value_counts().sort_index())
print(df.head(2))
```

---

## Running an Evaluation

All commands are run from the **repository root**.

### Smoke test (fast sanity check, 1 question per group)

```bash
python run_eval.py \
  --run-mode smoke \
  --model-config qwen3_6
```

### Full evaluation — no tool calling

```bash
python run_eval.py \
  --run-mode full \
  --model-config qwen3_6 \
  --output-path results/my_no_tool_run.csv
```

### Full evaluation — with tool calling enabled

```bash
python run_eval.py \
  --run-mode full \
  --model-config qwen3_6 \
  --use-tools \
  --output-path results/my_tool_run.csv
```

### Full evaluation — OpenAI-compatible provider (e.g., DeepSeek)

```bash
python run_eval.py \
  --run-mode full \
  --model-config deepseek_v4_flash \
  --output-path results/my_deepseek_run.csv
```

You can also point at any OpenAI-compatible endpoint with `--api-base-url` and `--api-key-env`:

```bash
python run_eval.py \
  --run-mode full \
  --model-config qwen3_6 \
  --provider openai_chat \
  --api-base-url "https://your-endpoint/v1" \
  --api-key-env "MY_API_KEY" \
  --output-path results/my_custom_run.csv
```

### TSIR agent mode (Observer → Planner → Executor → Verifier)

```bash
python run_eval.py \
  --run-mode full \
  --model-config qwen3_6 \
  --agent-mode tsir \
  --max-tool-turns 10 \
  --output-path results/my_tsir_run.csv
```

### Evaluate specific question IDs

```bash
python run_eval.py \
  --run-mode ids \
  --question-ids "0-49,100,250-299"
```

### Local checks (no API calls)

```bash
python run_eval.py --local-checks
```

### Key CLI arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--run-mode` | `smoke` | `smoke` (1 per group), `ids` (explicit list), `full` (all 1,700) |
| `--model-config` | `qwen3_6` | Named config; choices: `qwen3_6`, `qwen3_5_4b`, `deepseek_v4_flash` |
| `--use-tools` | off | Enable tool calling in direct mode |
| `--agent-mode` | `direct` | `direct` (prompt-based) or `tsir` (multi-step agent) |
| `--max-tool-turns` | `10` | Max sequential tool-call turns per question |
| `--concurrency` | `10` | Parallel API requests |
| `--benchmark-path` | `benchmark/irts_cleaned_benchmark.parquet` | Override benchmark path |
| `--output-path` | auto-generated | CSV output path |

### Analyzing results

```bash
# Print accuracy table to stdout
python results/evaluate_result_file.py results/my_no_tool_run.csv

# With tool-match analysis (requires a --use-tools run)
python results/evaluate_result_file.py \
  results/my_tool_run.csv \
  --use-tools True

# Write a Markdown report next to the CSV
python results/evaluate_result_file.py \
  results/my_tool_run.csv \
  --use-tools True \
  --output-to-file True
```

---

## Interpreting Results

Three metrics are reported:

### 1. Overall Accuracy
Binary accuracy averaged across all 1,700 samples (1 if the model's extracted answer matches the gold answer, 0 otherwise).

### 2. Task-Level Accuracy
Per-task accuracy breakdown across all 10 task types, reported by `evaluate_result_file.py`.

### 3. Tool-Match Rates (tool-calling runs only)
For each question the agent's called tool set is compared with the `golden_tool_set`:

- **Exact Match** — called tools are identical to the golden tool set.
- **Partial Match** — called and golden sets overlap but are not identical.
- **Complete Mismatch** — the sets are disjoint, or exactly one side is empty.

### Baseline Results

The table below reports overall accuracy for models evaluated in the benchmark paper. Per-task breakdowns are available in `results/`.

| Model | Size | Mode | Overall Acc. |
| --- | --- | --- | --- |
| Qwen3.6-27B | 27B | No tools | 78.59% |
| Qwen3.6-27B | 27B | With tools (direct) | 74.41% |
| DeepSeek-V4-Flash | — | No tools | 60.29% |
| DeepSeek-V4-Flash | — | With tools (direct) | 74.00% |
| DeepSeek-V4-Flash | — | TSIR agent | 66.65% |
| Qwen3.5-4B | 4B | No tools | 55.18% |

<details>
<summary>Per-task breakdown — Qwen3.6-27B (no tools)</summary>

| Task | Accuracy |
| --- | --- |
| anomaly_detection | 96.80% |
| characterization | 97.00% |
| classification | 99.33% |
| forecasting | 56.00% |
| irregularity_cause_attribution | 100.00% |
| irregularity_severity_estimation | 58.00% |
| missingness_reason | 91.00% |
| regular_vs_irregular_discrimination | 81.75% |
| regularity_recovery | 58.00% |
| temporal_relationship | 48.00% |

</details>

<details>
<summary>Per-task breakdown — Qwen3.6-27B (with tools)</summary>

| Task | Accuracy | Exact Match | Partial Match | Complete Mismatch |
| --- | --- | --- | --- | --- |
| anomaly_detection | 99.60% | 0.80% | 2.00% | 97.20% |
| characterization | 94.00% | 12.00% | 3.00% | 85.00% |
| classification | 100.00% | 80.67% | 0.00% | 19.33% |
| forecasting | 46.67% | 0.00% | 7.33% | 92.67% |
| irregularity_cause_attribution | 96.00% | 0.00% | 3.00% | 97.00% |
| irregularity_severity_estimation | 81.33% | 56.00% | 4.00% | 40.00% |
| missingness_reason | 88.00% | 0.00% | 0.00% | 100.00% |
| regular_vs_irregular_discrimination | 61.50% | 0.75% | 5.75% | 93.50% |
| regularity_recovery | 60.00% | 8.00% | 20.00% | 72.00% |
| temporal_relationship | 40.00% | 3.33% | 10.67% | 86.00% |
| **Overall** | **74.41%** | **14.06%** | **5.71%** | **80.24%** |

</details>

<details>
<summary>Per-task breakdown — DeepSeek-V4-Flash (all three modes)</summary>

| Task | No Tools | With Tools | TSIR Agent |
| --- | --- | --- | --- |
| anomaly_detection | 59.20% | 96.40% | 94.40% |
| characterization | 92.00% | 79.00% | 89.00% |
| classification | 90.67% | 92.00% | 100.00% |
| forecasting | 51.33% | 47.33% | 8.67% |
| irregularity_cause_attribution | 84.00% | 86.00% | 95.00% |
| irregularity_severity_estimation | 31.33% | 98.67% | 89.33% |
| missingness_reason | 66.00% | 80.00% | 77.00% |
| regular_vs_irregular_discrimination | 52.00% | 58.00% | 61.00% |
| regularity_recovery | 64.67% | 89.33% | 49.33% |
| temporal_relationship | 46.67% | 32.67% | 14.00% |
| **Overall** | **60.29%** | **74.00%** | **66.65%** |

</details>

---

## Tool Library

IRTS-ToolBench includes a library of **30 deterministic, NumPy-based tools** that models may invoke. Tools are organized into two groups:

### Irregularity Operators

Tools designed specifically to handle the structural properties of irregular time series.

| Tool | Description |
| --- | --- |
| `ALIGN_ASOF` | Align observations from one irregular series onto another time axis using an as-of join. |
| `EVENT_MAP` | Map irregular observations to known event timestamps for event-driven alignment. |
| `GAP_DETECT` | Identify gap segments in a time series and summarize their length distribution. |
| `IRREGULARITY_SCORE` | Compute summary measures describing how irregular a timestamp sequence is. |
| `MISSING_POLICY` | Choose and apply an imputation or masking policy based on the missingness mechanism. |
| `RESAMPLE` | Resample irregular observations onto a regular grid at a requested interval. |
| `TIMESTAMP_JITTER_CORRECT` | Estimate and correct timestamp offsets caused by scheduling jitter or clock drift. |

### Advanced Analytical Tools

General-purpose time-series analysis tools covering numerical, pattern-detection, correlation, and predictive tasks.

| Tool | Description |
| --- | --- |
| `AUTOCORR` | Compute the autocorrelation coefficient for each channel at a given lag. |
| `DATAPOINT_VALUE` | Return the values of all channels at a given index or exact timestamp. |
| `QUANTILE_VALUE` | Compute the empirical quantile value for each channel. |
| `ROLLING_STAT` | Compute rolling channel-wise summary statistics using a sliding window. |
| `SERIES_INFO` | Retrieve basic metadata about a time series including length, channels, and missingness. |
| `SUMMARY_STATS` | Compute a channel-wise summary statistic over an index range. |
| `VOLATILITY` | Compute rolling volatility as the standard deviation of first differences. |
| `DIFF_TRANSFORM` | Compute first-order differences for each channel in a time series. |
| `INTERPOLATE` | Impute missing values channel-wise with linear, cubic spline, or forward-fill interpolation. |
| `WAVELET_TRANSFORM` | Compute a multilevel Haar wavelet decomposition for each channel (requires complete input). |
| `CHANGE_POINT_DETECTOR` | Detect structural breaks in channel mean or variance. |
| `NOISE_PROFILE` | Label each channel as white or red noise using lag-1 autocorrelation. |
| `SEASONALITY_DETECTOR` | Detect periodic patterns and estimate a dominant period per channel. |
| `SPIKE_DETECTOR` | Detect per-channel spikes and dips using robust z-scores and minimum separation. |
| `STATIONARITY_TEST` | Run a NumPy-only heuristic ADF/KPSS-style stationarity check for each channel. |
| `TREND_CLASSIFIER` | Classify each channel trend as up, down, or flat over a full series or bounded interval. |
| `CHANNEL_CORRELATION` | Compute lagged Pearson or Spearman correlation between two channels. |
| `CROSS_CORRELATION` | Compute Pearson correlation scores across multiple lags between two channels. |
| `DTW_DISTANCE` | Measure similarity between two channels using Dynamic Time Warping. |
| `GRANGER_CAUSALITY` | Run a lightweight NumPy-only Granger-style causality test between two channels. |
| `SHAPE_SIMILARITY` | Measure amplitude-invariant shape similarity between two channels using z-score normalization. |
| `ANOMALY_DETECTION` | Detect anomalies with the bundled zero-shot DADA model (best with ≥100 timesteps). |
| `FORECASTER` | Generate multichannel forecasts with the bundled zero-shot LightGTS model. |

---

## Related Repository

This benchmark is derived from our main development repository, which includes the full agent framework, tool library source code, and experimental infrastructure:

**[Irregular-Time-Series-IRTS](https://github.com/SanhornC/Irregular-Time-Series-IRTS-)** — contains the complete TSIR agent implementation, tool development, and training/evaluation pipelines.

---

## Citation

This is a course project benchmark for **CS498: AI Agents** at UIUC.

Team members: sanhorn2@illinois.edu, xc52@illinois.edu, boyul5@illinois.edu, royzhao2@illinois.edu

---

## License

MIT License
