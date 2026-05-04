from __future__ import annotations

import argparse
import json

from benchmark_pipeline.model_backends import GenerationConfig, build_backend
from benchmark_pipeline.pipeline import run_inference, run_judge


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        choices=["local-hf", "openai-compatible", "anthropic-messages"],
        required=True,
        help="Model backend for generation or judging.",
    )
    parser.add_argument("--model", required=True, help="Local model path or remote model name.")
    parser.add_argument("--api-key", default=None, help="API key for openai-compatible provider.")
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Environment variable name that stores the API key. Defaults to OPENAI_API_KEY.",
    )
    parser.add_argument("--base-url", default=None, help="Base URL for openai-compatible provider.")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=32768)


def _add_common_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="Input JSONL benchmark or prediction file.")
    parser.add_argument("--task-type", choices=["multi_choice", "open_ended"], default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified CLI for benchmark inference and LLM-as-a-judge evaluation."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer_parser = subparsers.add_parser("infer", help="Run a model on the benchmark and save predictions.")
    _add_backend_args(infer_parser)
    _add_common_data_args(infer_parser)
    infer_parser.add_argument("--output", required=True, help="Output JSONL with predicted answers and reasoning.")
    infer_parser.add_argument(
        "--system-prompt",
        default="",
        help="Optional system prompt for the generation model. Leave empty to match the legacy setup.",
    )
    infer_parser.add_argument(
        "--reasoning-mode",
        choices=["direct", "cot"],
        default="cot",
        help="Legacy inference prompt mode.",
    )
    infer_parser.add_argument(
        "--answer-only",
        action="store_true",
        help="Only generate the model answer. Skip step splitting and keyword extraction.",
    )

    judge_parser = subparsers.add_parser("judge", help="Run LLM-as-a-judge on prediction files.")
    _add_backend_args(judge_parser)
    _add_common_data_args(judge_parser)
    judge_parser.add_argument("--output", required=True, help="Output JSONL with per-sample judge metrics.")
    judge_parser.add_argument("--summary-output", required=True, help="Output JSON summary with aggregate metrics.")
    judge_parser.add_argument(
        "--system-prompt",
        default="You are an expert medical reasoning evaluator.",
        help="System prompt for the judge model.",
    )
    judge_parser.add_argument(
        "--evaluation-scope",
        choices=["all", "final-answer"],
        default="all",
        help="Use 'final-answer' for direct-mode outputs; use 'all' for CoT outputs.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    backend = build_backend(
        provider=args.provider,
        model_name=args.model,
        api_key=args.api_key,
        api_key_env=args.api_key_env,
        base_url=args.base_url,
        dtype=args.dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )
    config = GenerationConfig(temperature=args.temperature, max_new_tokens=args.max_new_tokens)

    if args.command == "infer":
        run_inference(
            input_path=args.input,
            output_path=args.output,
            backend=backend,
            config=config,
            task_type=args.task_type,
            system_prompt=args.system_prompt,
            start_index=args.start_index,
            max_samples=args.max_samples,
            overwrite=args.overwrite,
            reasoning_mode=args.reasoning_mode,
            answer_only=args.answer_only,
        )
        return

    if args.command == "judge":
        summary = run_judge(
            input_path=args.input,
            output_path=args.output,
            summary_path=args.summary_output,
            backend=backend,
            config=config,
            task_type=args.task_type,
            system_prompt=args.system_prompt,
            start_index=args.start_index,
            max_samples=args.max_samples,
            overwrite=args.overwrite,
            evaluate_reasoning=args.evaluation_scope == "all",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
