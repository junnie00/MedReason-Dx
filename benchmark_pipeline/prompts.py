from __future__ import annotations

from pathlib import Path
from typing import Dict, List


DEFAULT_SYSTEM_PROMPT = "You are a careful medical reasoning assistant."
DEFAULT_JUDGE_SYSTEM_PROMPT = "You are an expert medical reasoning evaluator."
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _format_answer_options(answer_options: List[str]) -> str:
    if not answer_options:
        return "No answer options are provided."
    lines = []
    for index, option in enumerate(answer_options):
        label = chr(ord("A") + index)
        lines.append(f"{label}. {option}")
    return "\n".join(lines)


def _build_legacy_question_text(sample: Dict) -> str:
    question = sample["question"]
    if sample.get("options") is not None:
        return f"{question} {sample['options']}"
    if sample.get("answer_options"):
        return f"{question}\n{_format_answer_options(sample['answer_options'])}"
    return question


def build_legacy_infer_prompt(sample: Dict, reasoning_mode: str) -> str:
    question_text = _build_legacy_question_text(sample)
    if reasoning_mode == "direct":
        return (
            "你是一个医学专家，请回答以下问题\n\n"
            f"问题是: {question_text}\n\n"
            "请将你的答案放在\\box{}中."
        )
    if reasoning_mode == "cot":
        return (
            "你是一个医学专家，请回答以下问题\n\n"
            f"问题是: {question_text}\n\n"
            "请以如下具有清晰逻辑的格式给出你的回答：\n"
            "步骤一:\n步骤二:\n...\n因此，答案是\\box{}."
        )
    raise ValueError(f"Unsupported reasoning mode: {reasoning_mode}")


def keyword_extraction_system_prompt() -> str:
    return (
        "You are a medical professional. We want to find out how many key points "
        "the AI model got right in its answer, so please extract the keywords in "
        "the answer provided by the AI model based on the question and the answer. "
        "Please use as many words from the answer as possible."
    )


def build_keyword_extraction_prompt(sample: Dict, model_answer: str) -> str:
    question_text = _build_legacy_question_text(sample)
    return (
        "The oringal question is "
        + question_text
        + " And the answer provided by the AI model is "
        + model_answer
        + " Please put the found key words into a list: [keyword1, keyword2,...]."
    )


def _load_prompt_template(filename: str) -> str:
    with open(PROMPTS_DIR / filename, "r", encoding="utf-8") as handle:
        return handle.read()


def _format_steps(steps: List[str]) -> str:
    return "\n".join(f"Step {index + 1}: {step}" for index, step in enumerate(steps))


def _format_key_points(items: List[str]) -> str:
    return "\n".join(f"({index + 1}): {item}" for index, item in enumerate(items))


def build_final_answer_judge_prompt(sample: Dict) -> str:
    template = _load_prompt_template("semantic_acc_prompt.txt")
    return template.format(
        question=sample["question"],
        answer_options=_format_answer_options(sample.get("answer_options", [])),
        answer_steps=sample["answer"],
        predicted_steps=sample.get("predicted_answer", ""),
    )


def build_steps_recall_prompt(sample: Dict) -> str:
    template = _load_prompt_template("recall_prompt_steps.txt")
    return template.format(
        question=sample["question"],
        answer=sample["answer"],
        predicted_steps=_format_steps(sample.get("predicted_steps", [])),
        answer_options=_format_answer_options(sample.get("answer_options", [])),
        answer_steps=_format_steps(sample["answer_steps"]),
    )


def build_steps_precision_prompt(sample: Dict) -> str:
    template = _load_prompt_template("precision_prompt_steps.txt")
    return template.format(
        question=sample["question"],
        answer=sample["answer"],
        predicted_steps=_format_steps(sample.get("predicted_steps", [])),
        answer_options=_format_answer_options(sample.get("answer_options", [])),
        answer_steps=_format_steps(sample["answer_steps"]),
    )


def build_key_points_recall_prompt(sample: Dict) -> str:
    template = _load_prompt_template("recall_prompt_key_points.txt")
    return template.format(
        question=sample["question"],
        answer=sample["answer"],
        answer_options=_format_answer_options(sample.get("answer_options", [])),
        answer_steps=_format_steps(sample["answer_steps"]),
        key_words=_format_key_points(sample["answer_key_points"]),
        provided_key_words=_format_key_points(sample.get("predicted_key_points", [])),
    )


def build_key_points_precision_prompt(sample: Dict) -> str:
    template = _load_prompt_template("precision_prompt_key_points.txt")
    return template.format(
        question=sample["question"],
        answer=sample["answer"],
        answer_options=_format_answer_options(sample.get("answer_options", [])),
        answer_steps=_format_steps(sample["answer_steps"]),
        key_words=_format_key_points(sample["answer_key_points"]),
        provided_key_words=_format_key_points(sample.get("predicted_key_points", [])),
    )
