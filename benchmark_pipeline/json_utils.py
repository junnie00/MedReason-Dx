from __future__ import annotations

import ast
import json
import re
from typing import Any, Iterable, List


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _find_balanced_json_substring(text: str) -> str | None:
    start_index = None
    opening = None
    for index, char in enumerate(text):
        if char in "[{":
            start_index = index
            opening = char
            break
    if start_index is None or opening is None:
        return None

    closing = "]" if opening == "[" else "}"
    stack: List[str] = []
    in_string = False
    escape_next = False

    for index in range(start_index, len(text)):
        char = text[index]

        if escape_next:
            escape_next = False
            continue

        if char == "\\":
            escape_next = True
            continue

        if char == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == opening:
            stack.append(char)
        elif char == closing:
            if stack:
                stack.pop()
            if not stack:
                return text[start_index : index + 1]
        elif opening == "[" and char == "{":
            stack.append(char)
        elif opening == "{" and char == "[":
            stack.append(char)
        elif opening == "[" and char == "}":
            if stack and stack[-1] == "{":
                stack.pop()
        elif opening == "{" and char == "]":
            if stack and stack[-1] == "[":
                stack.pop()

    return None


def _escape_control_chars_in_strings(text: str) -> str:
    output: List[str] = []
    in_string = False
    escape_next = False

    for char in text:
        if escape_next:
            output.append(char)
            escape_next = False
            continue

        if char == "\\":
            output.append(char)
            escape_next = True
            continue

        if char == '"':
            output.append(char)
            in_string = not in_string
            continue

        if in_string:
            if char == "\n":
                output.append("\\n")
                continue
            if char == "\r":
                output.append("\\r")
                continue
            if char == "\t":
                output.append("\\t")
                continue

        output.append(char)

    return "".join(output)


def _escape_backslashes_in_strings(text: str) -> str:
    output: List[str] = []
    in_string = False
    escape_next = False

    for char in text:
        if escape_next:
            if char in {'"', "\\"}:
                output.append(char)
            else:
                output.append("\\")
                output.append(char)
            escape_next = False
            continue

        if char == "\\" and in_string:
            output.append("\\")
            escape_next = True
            continue

        if char == '"':
            output.append(char)
            in_string = not in_string
            continue

        output.append(char)

    if escape_next:
        output.append("\\")

    return "".join(output)


def _repair_duplicate_object_openers(text: str) -> str:
    previous = None
    repaired = text
    while previous != repaired:
        previous = repaired
        repaired = re.sub(r"(\{\s*)\{(?=\s*\")", r"\1", repaired)
    return repaired


def parse_json_from_text(text: str) -> Any:
    cleaned = strip_code_fences(text)
    candidates = [cleaned]

    extracted = _find_balanced_json_substring(cleaned)
    if extracted and extracted != cleaned:
        candidates.append(extracted)

    for candidate in list(candidates):
        repaired = _repair_duplicate_object_openers(candidate)
        if repaired != candidate:
            candidates.append(repaired)

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    for candidate in candidates:
        try:
            return json.loads(_escape_control_chars_in_strings(candidate))
        except json.JSONDecodeError:
            pass

    for candidate in candidates:
        try:
            repaired = _repair_duplicate_object_openers(_escape_backslashes_in_strings(candidate))
            return json.loads(_escape_control_chars_in_strings(repaired))
        except json.JSONDecodeError:
            pass

    for candidate in candidates:
        try:
            parsed = ast.literal_eval(candidate)
            return json.loads(json.dumps(parsed))
        except (ValueError, SyntaxError):
            pass

    raise ValueError(f"Could not parse JSON from model output:\n{cleaned[:2000]}")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def coerce_string_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [clean_text(item) for item in value if clean_text(item)]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        return [clean_text(item) for item in re.split(r"\n+|•|- |\d+\.\s+", text) if clean_text(item)]
    return [clean_text(value)]


def split_reasoning_steps(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []

    normalized = text.replace("\r\n", "\n")
    step_chunks = re.split(r"(?:^|\n)\s*Step\s*\d+\s*[:.\-]\s*", normalized, flags=re.IGNORECASE)
    step_chunks = [clean_text(chunk) for chunk in step_chunks if clean_text(chunk)]
    if len(step_chunks) > 1:
        return step_chunks

    bullet_chunks = [clean_text(chunk) for chunk in normalized.split("\n") if clean_text(chunk)]
    if len(bullet_chunks) > 1:
        return bullet_chunks

    sentence_chunks = [clean_text(chunk) for chunk in re.split(r"(?<=[.!?])\s+", normalized) if clean_text(chunk)]
    return sentence_chunks


def deduplicate_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in items:
        cleaned = clean_text(item)
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        output.append(cleaned)
    return output


def _balanced_brace_content(text: str, opening_brace_index: int) -> tuple[str, int] | None:
    if opening_brace_index >= len(text) or text[opening_brace_index] != "{":
        return None

    depth = 0
    escape_next = False
    for index in range(opening_brace_index, len(text)):
        char = text[index]
        if escape_next:
            escape_next = False
            continue
        if char == "\\":
            escape_next = True
            continue
        if char == "{":
            depth += 1
            continue
        if char == "}":
            depth -= 1
            if depth == 0:
                return text[opening_brace_index + 1 : index], index
    return None


def _extract_boxed_contents(text: str) -> List[str]:
    contents: List[str] = []
    for match in re.finditer(r"\\box(?:ed)?\s*\{", text, flags=re.IGNORECASE):
        extracted = _balanced_brace_content(text, match.end() - 1)
        if extracted is not None:
            contents.append(extracted[0])
    return contents


def _strip_latex_wrappers(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^\$+\s*", "", cleaned)
    cleaned = re.sub(r"\s*\$+$", "", cleaned)

    wrapper_pattern = re.compile(r"^\\(?:text|mathrm|mathbf|operatorname)\s*\{", flags=re.IGNORECASE)
    while True:
        match = wrapper_pattern.match(cleaned)
        if not match:
            break
        extracted = _balanced_brace_content(cleaned, match.end() - 1)
        if extracted is None or extracted[1] != len(cleaned) - 1:
            break
        cleaned = extracted[0].strip()

    cleaned = cleaned.replace(r"\%", "%")
    return cleaned


def extract_last_boxed_or_braced_content(text: str) -> str:
    boxed_matches = _extract_boxed_contents(text)
    if boxed_matches:
        return clean_text(_strip_latex_wrappers(boxed_matches[-1]))

    explicit_patterns = [
        r"(?:因此，?答案是|因此答案是|所以答案是|答案是|最终答案是|the answer is|therefore,? the answer is|therefore the answer is)\s*[:：]?\s*(?:\\box(?:ed)?\{)?([A-E])(?:\})?",
        r"(?:因此，?答案是|因此答案是|所以答案是|答案是|最终答案是|the answer is|therefore,? the answer is|therefore the answer is)\s*[:：]?\s*(.+?)(?:[。\n]|$)",
        r"(?:我选择|选择)\s*([A-E])(?:[。.\n]|$)",
    ]
    for pattern in explicit_patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            candidate = clean_text(matches[-1])
            if candidate:
                return candidate

    brace_matches = re.findall(r"\{([^{}]*)\}", text)
    for candidate in reversed(brace_matches):
        cleaned = clean_text(candidate)
        if not cleaned:
            continue
        if ":" in cleaned and "," in cleaned:
            continue
        if len(cleaned) > 200:
            continue
        return cleaned

    return clean_text(text)


def extract_bracket_list(text: str) -> List[str]:
    matches = re.findall(r"\[([^\]]+)\]", text)
    items: List[str] = []
    for match in matches:
        parts = [clean_text(part) for part in match.split(",")]
        items.extend([part for part in parts if part])
    return deduplicate_keep_order(items)
