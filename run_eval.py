from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import replace
from pathlib import Path


sys.dont_write_bytecode = True

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evaluator.model_configs import (  # noqa: E402
    DEFAULT_MODEL_CONFIG,
    MODEL_CONFIGS,
    get_model_config,
    override_model_config,
)
from evaluator.paths import DEFAULT_BENCHMARK_PATH  # noqa: E402
from evaluator.prompts import PROMPT_BUILDERS  # noqa: E402
from evaluator.runner import (  # noqa: E402
    DEFAULT_CHECKPOINT_EVERY,
    DEFAULT_CONCURRENCY,
    DEFAULT_MAX_TOOL_TURNS,
    DEFAULT_SMOKE_PER_GROUP,
    default_output_path,
    parse_question_ids,
    run_evaluation,
    run_local_checks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run evaluation on eval_new/benchmark/irts_cleaned_benchmark.parquet."
    )
    parser.add_argument(
        "--run-mode",
        choices=("smoke", "ids", "full"),
        default="smoke",
        help="Evaluation scope. Defaults to smoke.",
    )
    parser.add_argument(
        "--question-ids",
        type=parse_question_ids,
        default=None,
        help='Only for --run-mode ids. Accepts ids and ranges, e.g. "2,17-20,249".',
    )
    parser.add_argument(
        "--smoke-per-group",
        type=int,
        default=DEFAULT_SMOKE_PER_GROUP,
        help=(
            "Rows sampled per (task_type, answer_format) group in smoke mode. "
            f"Defaults to {DEFAULT_SMOKE_PER_GROUP}."
        ),
    )
    parser.add_argument(
        "--benchmark-path",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help=f"Cleaned benchmark parquet path. Defaults to {DEFAULT_BENCHMARK_PATH}.",
    )
    parser.add_argument(
        "--model-config",
        choices=tuple(sorted(MODEL_CONFIGS)),
        default=DEFAULT_MODEL_CONFIG,
        help=f"Named model config. Defaults to {DEFAULT_MODEL_CONFIG}.",
    )
    parser.add_argument("--base-model", default=None, help="Override the API base model.")
    parser.add_argument(
        "--provider",
        choices=("tinker", "openai_chat"),
        default=None,
        help="Override the API provider selected by the model config.",
    )
    parser.add_argument(
        "--api-base-url",
        default=None,
        help="Override the OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Environment variable containing the OpenAI-compatible API key.",
    )
    parser.add_argument("--renderer", default=None, help="Override the Tinker renderer.")
    parser.add_argument(
        "--prompt-builder",
        choices=tuple(sorted(PROMPT_BUILDERS)),
        default=None,
        help="Override the prompt builder selected by the model config.",
    )
    parser.add_argument("--temperature", type=float, default=None, help="Override temperature.")
    parser.add_argument("--top-p", type=float, default=None, help="Override top_p.")
    parser.add_argument("--top-k", type=int, default=None, help="Override top_k.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Override max_tokens. Use -1 to omit max_tokens.",
    )
    parser.add_argument("--base-seed", type=int, default=None, help="Override base seed.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Maximum concurrent sample requests. Defaults to {DEFAULT_CONCURRENCY}.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=DEFAULT_CHECKPOINT_EVERY,
        help=f"Write CSV checkpoint after this many completed rows. Defaults to {DEFAULT_CHECKPOINT_EVERY}.",
    )
    parser.add_argument(
        "--use-tools",
        action="store_true",
        help="Run with tool calling enabled.",
    )
    parser.add_argument(
        "--agent-mode",
        choices=("direct", "tsir"),
        default="direct",
        help=(
            "Execution path. 'direct' runs the existing prompt-based evaluator; "
            "'tsir' runs the Observer/Planner/Executor/Verifier TSIR framework."
        ),
    )
    parser.add_argument(
        "--max-tool-turns",
        type=int,
        default=DEFAULT_MAX_TOOL_TURNS,
        help=f"Maximum sequential tool-call turns per row. Defaults to {DEFAULT_MAX_TOOL_TURNS}.",
    )
    parser.add_argument("--output-path", type=Path, default=None, help="CSV output path.")
    parser.add_argument(
        "--local-checks",
        action="store_true",
        help="Run local data/prompt/extraction checks without calling the model API.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace):
    config = override_model_config(
        get_model_config(args.model_config),
        provider=args.provider,
        base_model=args.base_model,
        api_base_url=args.api_base_url,
        api_key_env=args.api_key_env,
        renderer=args.renderer,
        prompt_builder=args.prompt_builder,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        base_seed=args.base_seed,
    )
    if args.max_tokens == -1:
        config = replace(config, max_tokens=None)
    return config


def validate_args(args: argparse.Namespace) -> None:
    if args.run_mode == "ids" and args.question_ids is None:
        raise ValueError("--run-mode ids requires --question-ids.")
    if args.run_mode != "ids" and args.question_ids is not None:
        raise ValueError("--question-ids can only be used with --run-mode ids.")
    if args.smoke_per_group <= 0:
        raise ValueError("--smoke-per-group must be positive.")
    if args.concurrency <= 0:
        raise ValueError("--concurrency must be positive.")
    if args.checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be positive.")
    if args.max_tokens is not None and args.max_tokens != -1 and args.max_tokens <= 0:
        raise ValueError("--max-tokens must be positive, or -1 to omit max_tokens.")
    if args.max_tool_turns < 0:
        raise ValueError("--max-tool-turns must be non-negative.")
    if args.agent_mode == "tsir" and args.max_tool_turns == 0:
        raise ValueError("--agent-mode tsir requires --max-tool-turns greater than zero.")


async def main() -> None:
    args = parse_args()
    validate_args(args)
    config = build_config(args)
    output_path = args.output_path or default_output_path(
        config=config,
        run_mode=args.run_mode,
        use_tools=args.use_tools or args.agent_mode == "tsir",
        agent_mode=args.agent_mode,
    )

    if args.local_checks:
        run_local_checks(
            config=config,
            run_mode=args.run_mode,
            question_ids=args.question_ids,
            smoke_per_group=args.smoke_per_group,
            benchmark_path=args.benchmark_path,
            use_tools=args.use_tools,
            agent_mode=args.agent_mode,
        )
        return

    await run_evaluation(
        config=config,
        run_mode=args.run_mode,
        question_ids=args.question_ids,
        smoke_per_group=args.smoke_per_group,
        benchmark_path=args.benchmark_path,
        concurrency=args.concurrency,
        checkpoint_every=args.checkpoint_every,
        use_tools=args.use_tools,
        max_tool_turns=args.max_tool_turns,
        output_path=output_path,
        agent_mode=args.agent_mode,
    )


if __name__ == "__main__":
    asyncio.run(main())
