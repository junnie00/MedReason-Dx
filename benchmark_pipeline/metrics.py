from __future__ import annotations

import re
from typing import Dict, Iterable, List

from .json_utils import clean_text


def compute_recall(judgments: Iterable[Dict], positive_labels: Iterable[str]) -> float:
    judgments = list(judgments)
    if not judgments:
        return 0.0
    positives = set(positive_labels)
    matches = sum(1 for item in judgments if clean_text(item.get("judgment")) in positives)
    return matches / len(judgments)


def compute_precision(judgments: Iterable[Dict], positive_labels: Iterable[str], ignore_labels: Iterable[str] | None = None) -> float:
    judgments = list(judgments)
    ignore = set(ignore_labels or [])
    filtered = [item for item in judgments if clean_text(item.get("judgment")) not in ignore]
    if not filtered:
        return 0.0
    positives = set(positive_labels)
    matches = sum(1 for item in filtered if clean_text(item.get("judgment")) in positives)
    return matches / len(filtered)


def compute_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _normalize_answer_text(text: str) -> str:
    text = clean_text(text)
    text = re.sub(r"\\box(?:ed)?\{([^}]*)\}", r"\1", text)
    text = re.sub(r"^[Tt]herefore[,:\s]*the answer is\s*", "", text)
    text = re.sub(r"^[Aa]nswer\s*[:：]\s*", "", text)
    text = text.strip(" .,:;()[]{}")
    return text.casefold()


def _extract_option_letter(text: str) -> str | None:
    match = re.search(r"\b([A-E])\b", text.upper())
    return match.group(1) if match else None


def extract_meaningful_option_letter(text: str) -> str | None:
    text = clean_text(text)
    if not text:
        return None

    boxed_matches = re.findall(r"\\box(?:ed)?\{([^{}]*)\}", text, flags=re.IGNORECASE)
    for candidate in boxed_matches:
        normalized = clean_text(candidate)
        normalized = normalized.strip(" .,:;()[]{}")
        if re.fullmatch(r"[A-Ea-e]", normalized):
            return normalized.upper()

    normalized = re.sub(r"\\box(?:ed)?\{([^}]*)\}", r"\1", text, flags=re.IGNORECASE)
    normalized = normalized.strip(" .,:;()[]{}")
    if re.fullmatch(r"[A-Ea-e]", normalized):
        return normalized.upper()

    final_answer_patterns = [
        r"(?:therefore,?\s*)?(?:the\s+)?answer\s+(?:is|:)\s*[\(\[]?\s*([A-Ea-e])\s*[\)\]]?",
        r"(?:final\s+answer|correct\s+answer)\s*(?:is|:)\s*[\(\[]?\s*([A-Ea-e])\s*[\)\]]?",
        r"(?:choose|select|picked)\s+(?:option|choice)?\s*[\(\[]?\s*([A-Ea-e])\s*[\)\]]?",
        r"(?:因此|所以|故)?\s*(?:最终)?答案\s*(?:是|为|:|：)\s*[\(\[]?\s*([A-Ea-e])\s*[\)\]]?",
        r"(?:我选择|选择|应选)\s*[\(\[]?\s*([A-Ea-e])\s*[\)\]]?",
    ]
    for pattern in final_answer_patterns:
        matches = re.findall(pattern, normalized, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()

    if len(normalized) <= 20:
        leading = re.match(r"^\s*[\(\[]?\s*([A-Ea-e])\s*[\)\]]?\s*(?:[.:：、,\-]|$)", normalized)
        if leading:
            return leading.group(1).upper()

    return None


def deterministic_final_answer_match(
    predicted_answer: str,
    ground_truth_answer: str,
    answer_options: List[str] | None = None,
    answer_idx: str | None = None,
) -> bool | None:
    predicted_norm = _normalize_answer_text(predicted_answer)
    ground_truth_norm = _normalize_answer_text(ground_truth_answer)
    if predicted_norm == ground_truth_norm:
        return True

    answer_options = answer_options or []
    normalized_options = [_normalize_answer_text(option) for option in answer_options]
    if predicted_norm and predicted_norm in normalized_options:
        option_index = normalized_options.index(predicted_norm)
        predicted_letter = chr(ord("A") + option_index)
        if answer_idx:
            return predicted_letter == str(answer_idx).strip().upper()
        return predicted_norm == ground_truth_norm

    letter = extract_meaningful_option_letter(predicted_answer)
    if letter:
        if answer_idx:
            return letter == str(answer_idx).strip().upper()
        option_index = ord(letter) - ord("A")
        if 0 <= option_index < len(answer_options):
            option_text = normalized_options[option_index]
            return option_text == ground_truth_norm
        return False

    return None


def exact_final_answer_match(predicted_answer: str, ground_truth_answer: str, answer_options: List[str] | None = None) -> bool:
    predicted_norm = _normalize_answer_text(predicted_answer)
    ground_truth_norm = _normalize_answer_text(ground_truth_answer)
    if predicted_norm == ground_truth_norm:
        return True

    if answer_options:
        letter = _extract_option_letter(predicted_answer)
        if letter:
            option_index = ord(letter) - ord("A")
            if 0 <= option_index < len(answer_options):
                option_text = _normalize_answer_text(answer_options[option_index])
                if option_text == ground_truth_norm:
                    return True

    return False
