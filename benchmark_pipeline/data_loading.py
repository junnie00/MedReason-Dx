from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List
from uuid import NAMESPACE_URL, uuid5

from .json_utils import coerce_string_list, deduplicate_keep_order, split_reasoning_steps


def infer_task_type(record: Dict[str, Any], default: str | None = None) -> str:
    if default:
        return default
    if record.get("answer_options") or record.get("options"):
        return "multi_choice"
    return "open_ended"


def _normalize_answer_options(record: Dict[str, Any]) -> List[str]:
    answer_options = record.get("answer_options") or record.get("options")
    if isinstance(answer_options, dict):
        return [str(value).strip() for _, value in sorted(answer_options.items()) if str(value).strip()]
    return coerce_string_list(answer_options)


def _normalize_answer_steps(record: Dict[str, Any]) -> List[str]:
    if record.get("answer_steps"):
        return deduplicate_keep_order(coerce_string_list(record["answer_steps"]))

    if isinstance(record.get("split_step_explanation"), list):
        return deduplicate_keep_order(coerce_string_list(record["split_step_explanation"]))

    if record.get("step_explanation_4o"):
        return deduplicate_keep_order(split_reasoning_steps(record["step_explanation_4o"]))

    return []


def _normalize_answer_key_points(record: Dict[str, Any]) -> List[str]:
    key_points = (
        record.get("answer_key_points")
        or record.get("key_words_4o")
        or record.get("key_words")
        or []
    )
    return deduplicate_keep_order(coerce_string_list(key_points))


def _normalize_predicted_steps(record: Dict[str, Any]) -> List[str]:
    predicted_steps = record.get("predicted_steps")
    if predicted_steps:
        return deduplicate_keep_order(coerce_string_list(predicted_steps))
    if record.get("reasoning_steps"):
        return deduplicate_keep_order(coerce_string_list(record["reasoning_steps"]))
    return []


def _normalize_predicted_key_points(record: Dict[str, Any]) -> List[str]:
    key_points = (
        record.get("predicted_key_points")
        or record.get("provided_key_words")
        or record.get("key_points")
        or []
    )
    return deduplicate_keep_order(coerce_string_list(key_points))


def normalize_record(record: Dict[str, Any], task_type: str | None = None) -> Dict[str, Any]:
    task_type = infer_task_type(record, task_type)
    question = record.get("question") or record.get("open_question")
    answer = record.get("answer")

    if not question:
        raise ValueError("Record is missing question/open_question")
    if answer is None:
        raise ValueError(f"Record is missing answer: {question[:120]}")

    normalized = deepcopy(record)
    normalized["task_type"] = task_type
    normalized["id"] = str(record.get("id") or uuid5(NAMESPACE_URL, f"{task_type}:{question}"))
    normalized["question"] = question
    normalized["answer"] = answer
    normalized["specialty"] = record.get("specialty") or record.get("科室") or ""
    normalized["source"] = record.get("source") or ""
    normalized["answer_options"] = _normalize_answer_options(record)
    normalized["answer_idx"] = record.get("answer_idx")
    normalized["answer_steps"] = _normalize_answer_steps(record)
    normalized["answer_key_points"] = _normalize_answer_key_points(record)
    normalized["predicted_answer"] = record.get("predicted_answer") or record.get("final_answer") or ""
    normalized["predicted_steps"] = _normalize_predicted_steps(record)
    normalized["predicted_key_points"] = _normalize_predicted_key_points(record)

    return normalized
