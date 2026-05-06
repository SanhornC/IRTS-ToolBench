from __future__ import annotations

from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EVAL_DIR.parent
BENCHMARK_DIR = EVAL_DIR / "benchmark"
RESULTS_DIR = EVAL_DIR / "results"
DEFAULT_BENCHMARK_PATH = BENCHMARK_DIR / "irts_cleaned_benchmark.parquet"
ENV_PATHS = (EVAL_DIR / ".env", REPO_ROOT / ".env")

