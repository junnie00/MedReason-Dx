# Medical Reasoning Evaluation Toolkit

This repository contains the evaluation code used for a medical reasoning benchmark. It supports:

- running model inference on multiple-choice and open-ended medical questions;
- extracting final answers, reasoning steps, and key points;
- evaluating final-answer accuracy with an LLM judge;
- evaluating reasoning quality with step/key-point precision, recall, and F1.

The repository intentionally excludes datasets, model outputs, API keys, logs, and experiment artifacts.

## Expected Data Format

Each benchmark example should be a JSONL row with fields like:

```json
{
  "id": "example_0001",
  "task_type": "multi_choice",
  "question": "...",
  "answer_options": ["...", "..."],
  "answer_idx": "A",
  "answer": "...",
  "answer_steps": ["...", "..."],
  "answer_key_points": ["...", "..."],
  "specialty": "...",
  "source": "..."
}
```

For open-ended questions, `answer_options` can be an empty list and `answer_idx` can be empty.

## Installation

```bash
pip install -r requirements.txt
```

## Inference

```bash
python benchmark_cli.py infer \
  --provider openai-compatible \
  --model MODEL_NAME \
  --api-key-env OPENAI_API_KEY \
  --input path/to/input.jsonl \
  --task-type multi_choice \
  --reasoning-mode cot \
  --output runs/model_predictions.jsonl
```

Use `--answer-only` to skip post-generation step/key-point extraction.

## Final-Answer Evaluation

```bash
python benchmark_cli.py judge \
  --provider openai-compatible \
  --model gpt-4o-mini \
  --api-key-env OPENAI_API_KEY \
  --input runs/model_predictions.jsonl \
  --task-type multi_choice \
  --evaluation-scope final-answer \
  --output runs/model_answer_eval.jsonl \
  --summary-output runs/model_answer_summary.json
```

## Reasoning Evaluation

```bash
python benchmark_cli.py judge \
  --provider openai-compatible \
  --model gpt-4o-mini \
  --api-key-env OPENAI_API_KEY \
  --input runs/model_predictions.jsonl \
  --task-type multi_choice \
  --evaluation-scope all \
  --output runs/model_reasoning_eval.jsonl \
  --summary-output runs/model_reasoning_summary.json
```

For large runs, `scripts/run_reasoning_judge_parallel.py` provides a parallel reasoning judge with retry support and raw-response persistence.

## Outputs

Evaluation outputs include:

- `final_answer_accuracy`
- `final_answer_exact_match`
- reasoning step `precision`, `recall`, and `f1`
- key-point `precision`, `recall`, and `f1`
- raw judge responses for debugging parser issues

## License

MIT License.
