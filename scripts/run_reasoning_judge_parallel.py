from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from benchmark_pipeline.data_loading import normalize_record
from benchmark_pipeline.io_utils import append_jsonl, load_existing_ids, read_jsonl, write_json
from benchmark_pipeline.json_utils import parse_json_from_text
from benchmark_pipeline.metrics import deterministic_final_answer_match, exact_final_answer_match, extract_meaningful_option_letter
from benchmark_pipeline.model_backends import GenerationConfig, build_backend
from benchmark_pipeline.pipeline import _build_metrics_record, _final_answer_is_correct
from benchmark_pipeline.prompts import (
    DEFAULT_JUDGE_SYSTEM_PROMPT,
    build_final_answer_judge_prompt,
    build_key_points_precision_prompt,
    build_key_points_recall_prompt,
    build_steps_precision_prompt,
    build_steps_recall_prompt,
)


write_lock = threading.Lock()


class JudgeParseError(ValueError):
    def __init__(self, message: str, raw_response: str) -> None:
        super().__init__(message)
        self.raw_response = raw_response


def _generate_json_array(backend, prompt: str, system_prompt: str, config: GenerationConfig) -> tuple[list[dict], str]:
    raw_text = backend.generate(prompt, system_prompt, config)
    try:
        payload = parse_json_from_text(raw_text)
    except Exception as exc:
        raise JudgeParseError(str(exc), raw_text) from exc
    if not isinstance(payload, list):
        raise JudgeParseError(f"Expected JSON array, got {type(payload).__name__}", raw_text)
    return payload, raw_text


def _judge_final_answer(sample: dict, backend, system_prompt: str, config: GenerationConfig) -> tuple[bool, str]:
    if sample.get("task_type") == "multi_choice":
        deterministic_match = deterministic_final_answer_match(
            predicted_answer=sample.get("predicted_answer", ""),
            ground_truth_answer=sample["answer"],
            answer_options=sample.get("answer_options", []),
            answer_idx=sample.get("answer_idx"),
        )
        if deterministic_match is not None:
            return deterministic_match, "DETERMINISTIC_MATCH" if deterministic_match else "DETERMINISTIC_MISMATCH"

    raw_text = backend.generate(build_final_answer_judge_prompt(sample), system_prompt, config).strip()
    normalized = raw_text.casefold()
    if "yes" in normalized:
        return True, raw_text
    if "no" in normalized:
        return False, raw_text
    if sample.get("task_type") == "multi_choice":
        judged_letter = extract_meaningful_option_letter(raw_text)
        answer_idx = str(sample.get("answer_idx") or "").strip().upper()
        if judged_letter and answer_idx:
            return judged_letter == answer_idx, raw_text
    raise ValueError(f"Expected YES/NO from final-answer judge, got: {raw_text}")


def _mean_or_zero(records: list[dict], path: tuple[str, ...]) -> float:
    values = []
    for record in records:
        current = record
        for key in path:
            current = current[key]
        values.append(current)
    return mean(values) if values else 0.0


def _build_summary(records: list[dict], errors: int) -> dict:
    summary = {
        "count": len(records),
        "error_count": errors,
        "final_answer_accuracy": mean(1.0 if record["final_answer_accuracy"] else 0.0 for record in records) if records else 0.0,
        "final_answer_exact_match": mean(1.0 if record["final_answer_exact_match"] else 0.0 for record in records) if records else 0.0,
    }
    reasoning_records = [record for record in records if record.get("metrics")]
    if reasoning_records:
        summary["reasoning_count"] = len(reasoning_records)
        summary["steps"] = {
            "recall": _mean_or_zero(reasoning_records, ("metrics", "steps", "recall")),
            "precision": _mean_or_zero(reasoning_records, ("metrics", "steps", "precision")),
            "f1": _mean_or_zero(reasoning_records, ("metrics", "steps", "f1")),
        }
        summary["key_points"] = {
            "recall": _mean_or_zero(reasoning_records, ("metrics", "key_points", "recall")),
            "precision": _mean_or_zero(reasoning_records, ("metrics", "key_points", "precision")),
            "f1": _mean_or_zero(reasoning_records, ("metrics", "key_points", "f1")),
        }
    return summary


def judge_one_once(sample: dict, backend, system_prompt: str, config: GenerationConfig) -> dict:
    final_answer_correct, final_answer_raw = _judge_final_answer(sample, backend, system_prompt, config)
    raw_responses: dict[str, str] = {}
    steps_recall, raw_responses["steps_recall"] = _generate_json_array(
        backend, build_steps_recall_prompt(sample), system_prompt, config
    )
    steps_precision, raw_responses["steps_precision"] = _generate_json_array(
        backend, build_steps_precision_prompt(sample), system_prompt, config
    )
    key_recall, raw_responses["key_points_recall"] = _generate_json_array(
        backend, build_key_points_recall_prompt(sample), system_prompt, config
    )
    key_precision, raw_responses["key_points_precision"] = _generate_json_array(
        backend, build_key_points_precision_prompt(sample), system_prompt, config
    )
    return _build_metrics_record(
        sample,
        {"judgment": "Correct" if final_answer_correct else "Incorrect", "raw_response": final_answer_raw},
        steps_recall,
        steps_precision,
        key_recall,
        key_precision,
        raw_responses,
    )


def judge_one(sample: dict, backend, system_prompt: str, config: GenerationConfig, retries: int, retry_sleep: float) -> dict:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return judge_one_once(sample, backend, system_prompt, config)
        except Exception as exc:
            last_exc = exc
            if attempt >= retries:
                break
            time.sleep(retry_sleep * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel reasoning judge with raw-response persistence.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--error-output", default=None)
    parser.add_argument("--task-type", choices=["multi_choice", "open_ended"], default=None)
    parser.add_argument("--provider", default="openai-compatible", choices=["openai-compatible", "anthropic-messages"])
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--system-prompt", default=DEFAULT_JUDGE_SYSTEM_PROMPT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=5.0)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    output_path = Path(args.output)
    error_path = Path(args.error_output or (args.output + ".errors.jsonl"))
    samples = [normalize_record(record, task_type=args.task_type) for record in read_jsonl(args.input)]
    existing_ids = load_existing_ids(str(output_path))
    samples = [sample for sample in samples if sample["id"] not in existing_ids]
    if args.max_samples is not None:
        samples = samples[: args.max_samples]

    backend = build_backend(
        provider=args.provider,
        model_name=args.model,
        api_key_env=args.api_key_env,
        base_url=args.base_url,
    )
    config = GenerationConfig(temperature=args.temperature, max_new_tokens=args.max_new_tokens)

    completed = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(judge_one, sample, backend, args.system_prompt, config, args.retries, args.retry_sleep): sample
            for sample in samples
        }
        for future in as_completed(futures):
            sample = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                errors += 1
                error_record = {
                    "id": sample["id"],
                    "task_type": sample.get("task_type"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "raw_response": getattr(exc, "raw_response", ""),
                    "question": sample.get("question", ""),
                    "predicted_answer": sample.get("predicted_answer", ""),
                    "predicted_steps": sample.get("predicted_steps", []),
                    "predicted_key_points": sample.get("predicted_key_points", []),
                }
                with write_lock:
                    append_jsonl(str(error_path), error_record)
            else:
                completed += 1
                with write_lock:
                    append_jsonl(str(output_path), record)
            if (completed + errors) % 10 == 0:
                print(json.dumps({"done": completed, "errors": errors, "pending": len(samples) - completed - errors}, ensure_ascii=False), flush=True)

    records = read_jsonl(str(output_path))
    summary = _build_summary(records, errors)
    write_json(args.summary_output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
