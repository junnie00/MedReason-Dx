from __future__ import annotations

from statistics import mean
from typing import Dict, List, Tuple

from .data_loading import normalize_record
from .io_utils import append_jsonl, clear_file, iter_slice, load_existing_ids, read_jsonl, write_json
from .json_utils import (
    coerce_string_list,
    deduplicate_keep_order,
    extract_bracket_list,
    extract_last_boxed_or_braced_content,
    parse_json_from_text,
    split_reasoning_steps,
)
from .metrics import (
    compute_f1,
    compute_precision,
    compute_recall,
    deterministic_final_answer_match,
    exact_final_answer_match,
    extract_meaningful_option_letter,
)
from .model_backends import BaseBackend, GenerationConfig
from .prompts import (
    DEFAULT_JUDGE_SYSTEM_PROMPT,
    build_final_answer_judge_prompt,
    build_key_points_precision_prompt,
    build_key_points_recall_prompt,
    build_keyword_extraction_prompt,
    build_legacy_infer_prompt,
    build_steps_precision_prompt,
    build_steps_recall_prompt,
    keyword_extraction_system_prompt,
)


def run_inference(
    input_path: str,
    output_path: str,
    backend: BaseBackend,
    config: GenerationConfig,
    task_type: str | None = None,
    system_prompt: str = "",
    start_index: int = 0,
    max_samples: int | None = None,
    overwrite: bool = False,
    reasoning_mode: str = "cot",
    answer_only: bool = False,
) -> None:
    records = [normalize_record(record, task_type=task_type) for record in read_jsonl(input_path)]
    if overwrite:
        clear_file(output_path)
    existing_ids = set() if overwrite else load_existing_ids(output_path)

    for sample in iter_slice(records, start_index, max_samples):
        if sample["id"] in existing_ids:
            continue

        prompt = build_legacy_infer_prompt(sample, reasoning_mode=reasoning_mode)
        raw_text = backend.generate(prompt, system_prompt, config)

        sample["predicted_answer"] = extract_last_boxed_or_braced_content(raw_text)
        if answer_only:
            sample["predicted_steps"] = []
            sample["predicted_key_points"] = []
            keyword_response = ""
        else:
            sample["predicted_steps"] = deduplicate_keep_order(split_reasoning_steps(raw_text)) if reasoning_mode == "cot" else []
            keyword_prompt = build_keyword_extraction_prompt(sample, raw_text)
            keyword_response = backend.generate(
                keyword_prompt,
                keyword_extraction_system_prompt(),
                config,
            )
            sample["predicted_key_points"] = deduplicate_keep_order(extract_bracket_list(keyword_response))
        sample["generation_raw_text"] = raw_text
        sample["keyword_extraction_raw_text"] = keyword_response

        append_jsonl(output_path, sample)


def _judge_json_array(
    backend: BaseBackend,
    prompt: str,
    system_prompt: str,
    config: GenerationConfig,
) -> Tuple[List[Dict], str]:
    raw_text = backend.generate(prompt, system_prompt, config)
    payload = parse_json_from_text(raw_text)
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON array from judge model, got {type(payload).__name__}")
    return payload, raw_text


def _judge_json_object(
    backend: BaseBackend,
    prompt: str,
    system_prompt: str,
    config: GenerationConfig,
) -> Tuple[Dict, str]:
    raw_text = backend.generate(prompt, system_prompt, config)
    payload = parse_json_from_text(raw_text)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object from judge model, got {type(payload).__name__}")
    return payload, raw_text


def _judge_yes_no(
    backend: BaseBackend,
    prompt: str,
    system_prompt: str,
    config: GenerationConfig,
) -> Tuple[bool, str]:
    raw_text = backend.generate(prompt, system_prompt, config).strip()
    normalized = raw_text.casefold()
    if "yes" in normalized:
        return True, raw_text
    if "no" in normalized:
        return False, raw_text
    raise ValueError(f"Expected YES/NO from judge model, got: {raw_text}")


def _judge_final_answer(
    sample: Dict,
    backend: BaseBackend,
    system_prompt: str,
    config: GenerationConfig,
) -> Tuple[bool, str]:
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

    raise ValueError(f"Expected YES/NO from judge model, got: {raw_text}")


def _final_answer_is_correct(judgment_payload: Dict) -> bool:
    judgment = str(judgment_payload.get("judgment", "")).strip().casefold()
    return judgment in {"correct", "matched", "yes", "true"}


def _build_metrics_record(
    sample: Dict,
    final_answer_judgment: Dict,
    step_recall: List[Dict] | None = None,
    step_precision: List[Dict] | None = None,
    key_recall: List[Dict] | None = None,
    key_precision: List[Dict] | None = None,
    reasoning_raw_responses: Dict[str, str] | None = None,
) -> Dict:
    step_recall = step_recall or []
    step_precision = step_precision or []
    key_recall = key_recall or []
    key_precision = key_precision or []
    reasoning_raw_responses = reasoning_raw_responses or {}
    exact_match = exact_final_answer_match(
        predicted_answer=sample.get("predicted_answer", ""),
        ground_truth_answer=sample["answer"],
        answer_options=sample.get("answer_options", []),
    )

    record = {
        "id": sample["id"],
        "task_type": sample.get("task_type"),
        "question": sample["question"],
        "answer": sample["answer"],
        "predicted_answer": sample.get("predicted_answer", ""),
        "final_answer_accuracy": _final_answer_is_correct(final_answer_judgment),
        "final_answer_exact_match": exact_match,
        "final_answer_judgment": final_answer_judgment,
        "predicted_steps": sample.get("predicted_steps", []),
        "predicted_key_points": sample.get("predicted_key_points", []),
        "judgments": {},
        "judgment_raw_responses": reasoning_raw_responses,
        "metrics": {},
    }

    if step_recall or step_precision or key_recall or key_precision:
        step_recall_score = compute_recall(step_recall, positive_labels=["Matched"])
        step_precision_score = compute_precision(
            step_precision,
            positive_labels=["Match", "Reasonable"],
            ignore_labels=["N/A"],
        )
        key_recall_score = compute_recall(key_recall, positive_labels=["Matched"])
        key_precision_score = compute_precision(key_precision, positive_labels=["Matched"])
        record["judgments"] = {
            "steps_recall": step_recall,
            "steps_precision": step_precision,
            "key_points_recall": key_recall,
            "key_points_precision": key_precision,
        }
        record["metrics"] = {
            "steps": {
                "recall": step_recall_score,
                "precision": step_precision_score,
                "f1": compute_f1(step_precision_score, step_recall_score),
            },
            "key_points": {
                "recall": key_recall_score,
                "precision": key_precision_score,
                "f1": compute_f1(key_precision_score, key_recall_score),
            },
        }

    return record


def _build_summary(judged_records: List[Dict]) -> Dict:
    if not judged_records:
        return {
            "count": 0,
            "final_answer_accuracy": 0.0,
            "final_answer_exact_match": 0.0,
        }

    summary = {
        "count": len(judged_records),
        "final_answer_accuracy": mean(1.0 if record["final_answer_accuracy"] else 0.0 for record in judged_records),
        "final_answer_exact_match": mean(
            1.0 if record["final_answer_exact_match"] else 0.0 for record in judged_records
        ),
    }

    records_with_reasoning = [record for record in judged_records if record.get("metrics")]
    if records_with_reasoning:
        summary["reasoning_count"] = len(records_with_reasoning)
        summary["steps"] = {
            "recall": mean(record["metrics"]["steps"]["recall"] for record in records_with_reasoning),
            "precision": mean(record["metrics"]["steps"]["precision"] for record in records_with_reasoning),
            "f1": mean(record["metrics"]["steps"]["f1"] for record in records_with_reasoning),
        }
        summary["key_points"] = {
            "recall": mean(record["metrics"]["key_points"]["recall"] for record in records_with_reasoning),
            "precision": mean(record["metrics"]["key_points"]["precision"] for record in records_with_reasoning),
            "f1": mean(record["metrics"]["key_points"]["f1"] for record in records_with_reasoning),
        }

    return summary


def run_judge(
    input_path: str,
    output_path: str,
    summary_path: str,
    backend: BaseBackend,
    config: GenerationConfig,
    task_type: str | None = None,
    system_prompt: str = DEFAULT_JUDGE_SYSTEM_PROMPT,
    start_index: int = 0,
    max_samples: int | None = None,
    overwrite: bool = False,
    evaluate_reasoning: bool = True,
) -> Dict:
    samples = [normalize_record(record, task_type=task_type) for record in read_jsonl(input_path)]
    if overwrite:
        clear_file(output_path)
    existing_ids = set() if overwrite else load_existing_ids(output_path)
    judged_records: List[Dict] = []

    for sample in iter_slice(samples, start_index, max_samples):
        if sample["id"] in existing_ids:
            continue

        exact_match = exact_final_answer_match(
            predicted_answer=sample.get("predicted_answer", ""),
            ground_truth_answer=sample["answer"],
            answer_options=sample.get("answer_options", []),
        )
        deterministic_match = deterministic_final_answer_match(
            predicted_answer=sample.get("predicted_answer", ""),
            ground_truth_answer=sample["answer"],
            answer_options=sample.get("answer_options", []),
            answer_idx=sample.get("answer_idx"),
        )
        if sample.get("task_type") == "multi_choice" and deterministic_match is not None:
            final_answer_correct = deterministic_match
            final_answer_raw = (
                "DETERMINISTIC_MATCH"
                if deterministic_match
                else "DETERMINISTIC_MISMATCH"
            )
        else:
            final_answer_correct, final_answer_raw = _judge_final_answer(sample, backend, system_prompt, config)
        step_recall: List[Dict] = []
        step_precision: List[Dict] = []
        key_recall: List[Dict] = []
        key_precision: List[Dict] = []
        reasoning_raw_responses: Dict[str, str] = {}
        if evaluate_reasoning:
            step_recall, reasoning_raw_responses["steps_recall"] = _judge_json_array(
                backend, build_steps_recall_prompt(sample), system_prompt, config
            )
            step_precision, reasoning_raw_responses["steps_precision"] = _judge_json_array(
                backend, build_steps_precision_prompt(sample), system_prompt, config
            )
            key_recall, reasoning_raw_responses["key_points_recall"] = _judge_json_array(
                backend, build_key_points_recall_prompt(sample), system_prompt, config
            )
            key_precision, reasoning_raw_responses["key_points_precision"] = _judge_json_array(
                backend, build_key_points_precision_prompt(sample), system_prompt, config
            )

        metrics_record = _build_metrics_record(
            sample,
            {
                "judgment": "Correct" if final_answer_correct else "Incorrect",
                "raw_response": final_answer_raw,
            },
            step_recall,
            step_precision,
            key_recall,
            key_precision,
            reasoning_raw_responses,
        )
        judged_records.append(metrics_record)
        append_jsonl(output_path, metrics_record)

    judged_records = read_jsonl(output_path)

    summary = _build_summary(judged_records)
    write_json(summary_path, summary)
    return summary
