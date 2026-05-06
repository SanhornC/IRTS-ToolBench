from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from tool_calling import execute_tool_calls
from tool_calling.schemas import json_safe

from .api_clients.base import ApiClient
from .model_configs import ModelConfig
from .paths import DEFAULT_BENCHMARK_PATH, ENV_PATHS, RESULTS_DIR
from .prompts import ANSWER_FORMAT_CHOICES, get_answer_choices, get_prompt_builder
from .tsir_adapter import (
    TsirBenchmarkAdapter,
    trace_to_text,
    trace_tool_calls,
    trace_tool_results,
    tsir_base_result,
)

if TYPE_CHECKING:
    from tsir_agent import TSIRAgent


DEFAULT_CONCURRENCY = 10
DEFAULT_CHECKPOINT_EVERY = 10
DEFAULT_MAX_TOOL_TURNS = 10 # Current max number of tools = 6; Set to upper limit to 10
DEFAULT_SMOKE_PER_GROUP = 1
AGENT_MODES = ("direct", "tsir")

_ANSWER_MARKER_RE = re.compile(
    r"(?im)\b(?:final answer|answer|choice)\s*[:\-]?\s*\**\s*(true|false|[a-e]|[tf])\b"
)
_STANDALONE_LINE_RE = re.compile(r"(?im)^\s*\**\s*(true|false|[a-e]|[tf])\s*\**\s*$")
_BOLDED_TOKEN_RE = re.compile(r"(?i)\*\*\s*(true|false|[a-e]|[tf])\s*\*\*")
_LEADING_TOKEN_RE = re.compile(r"(?i)^\s*[\(\[\{<\"'`*_#-]*\s*(true|false|[a-e]|[tf])\b")
_TRAILING_TOKEN_RE = re.compile(
    r"(?i)\b(true|false|[a-e]|[tf])\b\s*[\)\]\}>\'\"`*_.!?,:;~-]*\s*$"
)
_TAIL_WINDOW_CHARS = 256
_TAIL_WINDOW_LINES = 8


def _normalize_answer_candidate(candidate: str, answer_format: str) -> str | None:
    normalized = candidate.strip().lower()
    if answer_format == "true_false":
        if normalized in {"t", "true"}:
            return "T"
        if normalized in {"f", "false"}:
            return "F"
        return None

    if len(normalized) == 1 and "a" <= normalized <= "e":
        token = normalized.upper()
        return token if token in get_answer_choices(answer_format) else None
    return None


def _extract_answer_from_text(text: str, answer_format: str) -> str | None:
    for pattern in (
        _ANSWER_MARKER_RE,
        _STANDALONE_LINE_RE,
        _BOLDED_TOKEN_RE,
        _TRAILING_TOKEN_RE,
    ):
        matches = pattern.findall(text)
        for candidate in reversed(matches):
            token = _normalize_answer_candidate(candidate, answer_format)
            if token is not None:
                return token
    return None


def extract_answer_token(answer: str, answer_format: str) -> str | None:
    get_answer_choices(answer_format)
    text = answer.strip()
    if not text:
        return None

    tail_char_text = text[-_TAIL_WINDOW_CHARS:]
    tail_line_text = "\n".join(text.splitlines()[-_TAIL_WINDOW_LINES:])
    for candidate_text in (tail_char_text, tail_line_text, text):
        token = _extract_answer_from_text(candidate_text, answer_format)
        if token is not None:
            return token

    leading_match = _LEADING_TOKEN_RE.match(text)
    if leading_match:
        token = _normalize_answer_candidate(leading_match.group(1), answer_format)
        if token is not None:
            return token

    normalized = text.lower()
    if normalized.startswith("option "):
        token = _normalize_answer_candidate(normalized.rsplit(" ", 1)[-1], answer_format)
        if token is not None:
            return token

    return _normalize_answer_candidate(normalized, answer_format)


def extract_answer(response_text: str, answer_format: str) -> str:
    token = extract_answer_token(response_text, answer_format)
    if token is None:
        raise ValueError(
            f"Failed to extract a valid {answer_format} answer from response: "
            f"{response_text[:120]!r}"
        )
    return token


def load_dotenv_if_present() -> None:
    for env_path in ENV_PATHS:
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value


def parse_question_ids(value: str) -> set[int]:
    question_ids: set[int] = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            raise argparse.ArgumentTypeError("question ids cannot contain empty entries.")

        if "-" in part and not part.startswith("-"):
            range_parts = part.split("-", 1)
            if len(range_parts) != 2 or not range_parts[0] or not range_parts[1]:
                raise argparse.ArgumentTypeError(f"Invalid question id range: {part!r}")
            try:
                start = int(range_parts[0])
                end = int(range_parts[1])
            except ValueError as exc:
                raise argparse.ArgumentTypeError(f"Invalid question id range: {part!r}") from exc
            if start < 0 or end < 0:
                raise argparse.ArgumentTypeError("question ids must be non-negative.")
            if start > end:
                raise argparse.ArgumentTypeError(f"Invalid descending question id range: {part!r}")
            question_ids.update(range(start, end + 1))
            continue

        try:
            question_id = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid question id: {part!r}") from exc
        if question_id < 0:
            raise argparse.ArgumentTypeError("question ids must be non-negative.")
        question_ids.add(question_id)

    return question_ids


def _to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        try:
            if pd.isna(value):
                return None
        except TypeError:
            pass
        return value
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _to_jsonable(value.tolist())
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def serialize_for_storage(value: Any) -> str:
    return json.dumps(_to_jsonable(value), ensure_ascii=False)


def load_cleaned_benchmark(benchmark_path: Path = DEFAULT_BENCHMARK_PATH) -> pd.DataFrame:
    if not benchmark_path.exists():
        raise ValueError(f"Benchmark parquet file not found: {benchmark_path}")
    benchmark = pd.read_parquet(benchmark_path).reset_index(drop=True)
    required_columns = {
        "question_id",
        "task_type",
        "question",
        "answer_format",
        "answer",
        "golden_tool_set",
    }
    missing_columns = sorted(required_columns - set(benchmark.columns))
    if missing_columns:
        raise ValueError(f"Cleaned benchmark is missing columns: {missing_columns}")

    invalid_formats = sorted(set(benchmark["answer_format"]) - set(ANSWER_FORMAT_CHOICES))
    if invalid_formats:
        raise ValueError(f"Unsupported answer_format value(s): {invalid_formats}")

    invalid_answer_rows = []
    for index, row in benchmark.iterrows():
        allowed = ANSWER_FORMAT_CHOICES[str(row["answer_format"])]
        if str(row["answer"]) not in allowed:
            invalid_answer_rows.append(int(index))
    if invalid_answer_rows:
        raise ValueError(
            "Benchmark contains answer values outside their answer_format at row(s): "
            f"{invalid_answer_rows[:10]}"
        )
    return benchmark


def select_benchmark_rows(
    benchmark: pd.DataFrame,
    *,
    run_mode: str,
    question_ids: set[int] | None,
    smoke_per_group: int,
) -> pd.DataFrame:
    if run_mode not in {"smoke", "ids", "full"}:
        raise ValueError("--run-mode must be one of: smoke, ids, full.")
    if smoke_per_group <= 0:
        raise ValueError("--smoke-per-group must be positive.")
    if run_mode == "ids" and not question_ids:
        raise ValueError("--run-mode ids requires --question-ids.")
    if run_mode != "ids" and question_ids is not None:
        raise ValueError("--question-ids can only be used with --run-mode ids.")

    if run_mode == "full":
        return benchmark.copy().reset_index(drop=True)

    if run_mode == "ids":
        missing_question_ids = sorted(question_ids - set(benchmark["question_id"].astype(int).tolist()))
        if missing_question_ids:
            raise ValueError(f"Unknown question_id value(s): {missing_question_ids}")
        return benchmark[benchmark["question_id"].isin(question_ids)].copy().reset_index(drop=True)

    selected = (
        benchmark.sort_values("question_id")
        .groupby(["task_type", "answer_format"], sort=True, group_keys=False)
        .head(smoke_per_group)
        .sort_values("question_id")
        .reset_index(drop=True)
    )
    if selected.empty:
        raise ValueError("Smoke selection is empty.")
    return selected


def default_output_path(
    *,
    config: ModelConfig,
    run_mode: str,
    use_tools: bool,
    agent_mode: str = "direct",
) -> Path:
    tool_suffix = "with_tools" if use_tools else "no_tools"
    agent_prefix = "" if agent_mode == "direct" else f"{agent_mode}_"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return RESULTS_DIR / (
        f"irts_cleaned_{run_mode}_{agent_prefix}{config.name}_{tool_suffix}_{timestamp}.csv"
    )


async def create_api_client(config: ModelConfig) -> ApiClient:
    if config.provider == "tinker":
        from .api_clients.tinker_client import TinkerApiClient

        return await TinkerApiClient.create(config)
    raise ValueError(f"Unsupported API provider {config.provider!r}.")


async def create_tsir_agent(config: ModelConfig, *, max_turns: int) -> TSIRAgent:
    if config.provider != "tinker":
        raise ValueError(f"TSIR agent mode currently supports provider='tinker', got {config.provider!r}.")
    from tsir_agent import TSIRAgent
    from .tsir_tinker_client import TinkerStructuredClient

    llm = await TinkerStructuredClient.create(config)
    return TSIRAgent(llm, max_turns=max_turns)


def _base_result(row: pd.Series, config: ModelConfig, *, use_tools: bool) -> dict[str, Any]:
    question_id = int(row["question_id"])
    seed = config.base_seed + question_id
    return {
        "question_id": question_id,
        "task_type": row["task_type"],
        "question": row["question"],
        "answer_format": row["answer_format"],
        "answer": row["answer"],
        "golden_tool_set": serialize_for_storage(row["golden_tool_set"]),
        "agent_answer": "",
        "score": 0,
        "raw_response": "",
        "parsed_response": "",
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


def write_results(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values("question_id").reset_index(drop=True)
    df.to_csv(output_path, index=False)


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    num_examples = len(rows)
    num_correct = int(sum(row["score"] for row in rows))
    num_errors = sum(1 for row in rows if row["error_type"])
    num_extraction_errors = sum(1 for row in rows if row["error_type"] == "answer_extraction")
    num_sampling_errors = sum(1 for row in rows if row["error_type"] == "sampling")
    return {
        "num_examples": num_examples,
        "num_correct": num_correct,
        "accuracy": num_correct / num_examples if num_examples else 0.0,
        "num_errors": num_errors,
        "num_extraction_errors": num_extraction_errors,
        "num_sampling_errors": num_sampling_errors,
    }


async def evaluate_row(
    row: pd.Series,
    api_client: ApiClient,
    config: ModelConfig,
    semaphore: asyncio.Semaphore,
    *,
    use_tools: bool,
) -> dict[str, Any]:
    result_row = _base_result(row, config, use_tools=use_tools)
    prompt_builder = get_prompt_builder(config.prompt_builder)
    question_id = result_row["question_id"]

    try:
        messages = prompt_builder(row.to_dict(), use_tools=False)
        response = await api_client.sample_messages(
            messages,
            seed=config.base_seed + question_id,
            semaphore=semaphore,
        )
    except Exception as exc:
        result_row["error_type"] = "sampling"
        result_row["error_message"] = f"{type(exc).__name__}: {exc}"
        return result_row

    result_row["raw_response"] = response.raw_text
    result_row["parsed_response"] = response.parsed_text

    try:
        agent_answer = extract_answer(response.parsed_text, str(row["answer_format"]))
    except Exception as parsed_exc:
        try:
            agent_answer = extract_answer(response.raw_text, str(row["answer_format"]))
        except Exception as raw_exc:
            result_row["error_type"] = "answer_extraction"
            result_row["error_message"] = (
                f"parsed_extraction={type(parsed_exc).__name__}: {parsed_exc}; "
                f"raw_extraction={type(raw_exc).__name__}: {raw_exc}"
            )
            return result_row

    result_row["agent_answer"] = agent_answer
    result_row["score"] = int(agent_answer == str(row["answer"]))
    return result_row


async def evaluate_row_with_tools(
    row: pd.Series,
    api_client: ApiClient,
    config: ModelConfig,
    semaphore: asyncio.Semaphore,
    *,
    max_tool_turns: int,
) -> dict[str, Any]:
    result_row = _base_result(row, config, use_tools=True)
    prompt_builder = get_prompt_builder(config.prompt_builder)
    question_id = result_row["question_id"]
    seed = config.base_seed + question_id
    messages = api_client.build_tool_prefix_messages(str(row["answer_format"])) + prompt_builder(
        row.to_dict(),
        use_tools=True,
    )
    raw_responses: list[str] = []
    parsed_responses: list[str] = []
    tool_trace: list[dict[str, Any]] = []
    raw_tool_calls: list[dict[str, Any]] = []

    try:
        for tool_turn in range(max_tool_turns + 1):
            response = await api_client.sample_messages(
                messages,
                seed=seed + tool_turn,
                semaphore=semaphore,
            )
            raw_responses.append(response.raw_text)
            parsed_responses.append(response.parsed_text)

            try:
                tool_calls = api_client.parse_tool_calls(response.parsed_message)
            except Exception as exc:
                result_row["error_type"] = "tool_call_parse"
                result_row["error_message"] = f"{type(exc).__name__}: {exc}"
                break

            if not tool_calls:
                try:
                    agent_answer = extract_answer(response.parsed_text, str(row["answer_format"]))
                except Exception as parsed_exc:
                    try:
                        agent_answer = extract_answer(response.raw_text, str(row["answer_format"]))
                    except Exception as raw_exc:
                        result_row["error_type"] = "answer_extraction"
                        result_row["error_message"] = (
                            f"parsed_extraction={type(parsed_exc).__name__}: {parsed_exc}; "
                            f"raw_extraction={type(raw_exc).__name__}: {raw_exc}"
                        )
                        break
                result_row["agent_answer"] = agent_answer
                result_row["score"] = int(agent_answer == str(row["answer"]))
                break

            if tool_turn >= max_tool_turns:
                result_row["error_type"] = "tool_turn_limit"
                result_row["error_message"] = (
                    f"Model requested tools after {max_tool_turns} tool turn(s)."
                )
                break

            raw_tool_calls.extend(call.to_dict() for call in tool_calls)
            tool_results = execute_tool_calls(tool_calls)
            tool_trace.extend(result.to_dict() for result in tool_results)
            messages.append(response.parsed_message)
            messages.extend(api_client.format_tool_results(tool_results))

    except Exception as exc:
        result_row["error_type"] = "sampling"
        result_row["error_message"] = f"{type(exc).__name__}: {exc}"

    result_row["raw_response"] = "\n\n--- response ---\n\n".join(raw_responses)
    result_row["parsed_response"] = "\n\n--- response ---\n\n".join(parsed_responses)
    result_row["raw_tool_calls"] = json.dumps(json_safe(raw_tool_calls), ensure_ascii=False)
    result_row["tool_trace"] = json.dumps(json_safe(tool_trace), ensure_ascii=False)
    result_row["num_tool_calls"] = len(tool_trace)
    return result_row


async def evaluate_row_tsir(
    row: pd.Series,
    agent: TSIRAgent,
    adapter: TsirBenchmarkAdapter,
    config: ModelConfig,
) -> dict[str, Any]:
    result_row = tsir_base_result(row, config, use_tools=True)
    try:
        task = adapter.to_task_input(row)
        trace = await asyncio.to_thread(agent.run, task)
    except Exception as exc:
        result_row["error_type"] = "tsir_runtime"
        result_row["error_message"] = f"{type(exc).__name__}: {exc}"
        return result_row

    result_row["raw_response"] = trace_to_text(trace)
    result_row["parsed_response"] = "" if trace.final_answer is None else str(trace.final_answer)
    result_row["raw_tool_calls"] = json.dumps(json_safe(trace_tool_calls(trace)), ensure_ascii=False)
    tool_trace = trace_tool_results(trace)
    result_row["tool_trace"] = json.dumps(json_safe(tool_trace), ensure_ascii=False)
    result_row["num_tool_calls"] = len(tool_trace)

    if trace.incomplete:
        result_row["error_type"] = "tsir_incomplete"
        result_row["error_message"] = "TSIR reached the turn limit without a verified answer."
        return result_row
    if trace.final_answer is None:
        result_row["error_type"] = "tsir_no_answer"
        result_row["error_message"] = "TSIR stopped without a final answer."
        return result_row

    try:
        agent_answer = extract_answer(str(trace.final_answer), str(row["answer_format"]))
    except Exception as exc:
        result_row["error_type"] = "answer_extraction"
        result_row["error_message"] = f"{type(exc).__name__}: {exc}"
        return result_row

    result_row["agent_answer"] = agent_answer
    result_row["score"] = int(agent_answer == str(row["answer"]))
    result_row["error_type"] = ""
    result_row["error_message"] = ""
    return result_row


async def run_evaluation(
    *,
    config: ModelConfig,
    run_mode: str,
    question_ids: set[int] | None,
    smoke_per_group: int,
    benchmark_path: Path,
    concurrency: int,
    checkpoint_every: int,
    use_tools: bool,
    max_tool_turns: int,
    output_path: Path,
    agent_mode: str = "direct",
) -> dict[str, float | int]:
    if agent_mode not in AGENT_MODES:
        raise ValueError(f"agent_mode must be one of {AGENT_MODES}, got {agent_mode!r}")
    benchmark = select_benchmark_rows(
        load_cleaned_benchmark(benchmark_path),
        run_mode=run_mode,
        question_ids=question_ids,
        smoke_per_group=smoke_per_group,
    )

    load_dotenv_if_present()
    api_client = None if agent_mode == "tsir" else await create_api_client(config)
    tsir_agent = await create_tsir_agent(config, max_turns=max_tool_turns) if agent_mode == "tsir" else None
    tsir_adapter = TsirBenchmarkAdapter.from_benchmark_path(benchmark_path) if agent_mode == "tsir" else None
    semaphore = asyncio.Semaphore(concurrency)
    checkpoint_lock = asyncio.Lock()
    rows: list[dict[str, Any]] = []
    completed = 0

    async def run_and_checkpoint(row: pd.Series) -> dict[str, Any]:
        nonlocal completed
        if agent_mode == "tsir":
            if tsir_agent is None or tsir_adapter is None:
                raise AssertionError("TSIR mode was selected but TSIR components were not initialized.")
            result_row = await evaluate_row_tsir(row, tsir_agent, tsir_adapter, config)
        elif use_tools:
            if api_client is None:
                raise AssertionError("Direct mode requires an API client.")
            result_row = await evaluate_row_with_tools(
                row,
                api_client,
                config,
                semaphore,
                max_tool_turns=max_tool_turns,
            )
        else:
            if api_client is None:
                raise AssertionError("Direct mode requires an API client.")
            result_row = await evaluate_row(
                row,
                api_client,
                config,
                semaphore,
                use_tools=False,
            )
        async with checkpoint_lock:
            rows.append(result_row)
            completed += 1
            if completed % checkpoint_every == 0 or completed == len(benchmark):
                write_results(rows, output_path)
                print(f"Checkpointed {completed}/{len(benchmark)} rows to {output_path}")
        return result_row

    tasks = [asyncio.create_task(run_and_checkpoint(row)) for _, row in benchmark.iterrows()]
    await asyncio.gather(*tasks)

    write_results(rows, output_path)
    summary = summarize_results(rows)
    print(f"Summary: {summary}")
    return summary


def run_local_checks(
    *,
    config: ModelConfig,
    run_mode: str,
    question_ids: set[int] | None,
    smoke_per_group: int,
    benchmark_path: Path,
    use_tools: bool,
    agent_mode: str = "direct",
) -> None:
    if agent_mode not in AGENT_MODES:
        raise ValueError(f"agent_mode must be one of {AGENT_MODES}, got {agent_mode!r}")
    benchmark = select_benchmark_rows(
        load_cleaned_benchmark(benchmark_path),
        run_mode=run_mode,
        question_ids=question_ids,
        smoke_per_group=smoke_per_group,
    )
    if benchmark.empty:
        raise AssertionError("Benchmark selection is empty.")
    if not benchmark.index.equals(pd.RangeIndex(start=0, stop=len(benchmark), step=1)):
        raise AssertionError("Benchmark index is not contiguous after loading.")

    if agent_mode == "tsir":
        adapter = TsirBenchmarkAdapter.from_benchmark_path(benchmark_path)
        for _, row in benchmark.iterrows():
            task = adapter.to_task_input(row)
            if not task.values:
                raise AssertionError("TSIR TaskInput contains empty values.")
            if len(task.timestamps) != len(task.values):
                raise AssertionError("TSIR TaskInput timestamps are not aligned with values.")
            if task.qtype not in {"multiple_choice", "true_false"}:
                raise AssertionError(f"Unexpected TSIR qtype: {task.qtype!r}")
            if str(row["question"]) != task.question:
                raise AssertionError("TSIR TaskInput does not preserve the cleaned benchmark question.")

    prompt_builder = get_prompt_builder(config.prompt_builder)
    for _, row in benchmark.iterrows():
        question_text = str(row["question"])
        prompt_messages = prompt_builder(row.to_dict(), use_tools)
        prompt_text = "\n".join(message["content"] for message in prompt_messages)
        if question_text not in prompt_text:
            raise AssertionError("Prompt is missing the cleaned benchmark question.")
        non_question_prompt_text = "\n".join(
            message["content"].replace(question_text, "", 1)
            for message in prompt_messages
        )
        if serialize_for_storage(row["golden_tool_set"]) in non_question_prompt_text:
            raise AssertionError("Prompt leaks golden_tool_set.")
        if use_tools and "You may call tools" not in prompt_text:
            raise AssertionError("Tool-use prompt is missing tool-use instruction.")

    extraction_examples = {
        "multiple_choice_abcd": "Final answer: D",
        "multiple_choice_abc": "Final answer: C",
        "multiple_choice_ab": "Final answer: B",
        "true_false": "Final answer: T",
    }
    for answer_format, response_text in extraction_examples.items():
        expected = response_text.rsplit(" ", 1)[-1]
        observed = extract_answer(response_text, answer_format)
        if observed != expected:
            raise AssertionError(
                f"Extractor returned {observed!r} for {answer_format}, expected {expected!r}."
            )

    dry_run_rows = [_base_result(row, config, use_tools=use_tools) for _, row in benchmark.iterrows()]
    dry_run_df = pd.DataFrame(dry_run_rows)
    expected_columns = {
        "question_id",
        "task_type",
        "question",
        "answer_format",
        "answer",
        "golden_tool_set",
        "agent_answer",
        "score",
        "raw_response",
        "parsed_response",
        "error_type",
        "error_message",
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
        "seed",
        "raw_tool_calls",
        "tool_trace",
        "num_tool_calls",
    }
    missing_columns = expected_columns - set(dry_run_df.columns)
    if missing_columns:
        raise AssertionError(f"Dry-run DataFrame is missing columns: {sorted(missing_columns)}")

    print(
        "Local checks passed: "
        f"rows={len(benchmark)}, "
        f"run_mode={run_mode}, "
        f"use_tools={use_tools}, "
        f"config={asdict(config)}"
    )
