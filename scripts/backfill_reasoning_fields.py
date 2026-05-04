from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile

from benchmark_pipeline.json_utils import deduplicate_keep_order, extract_bracket_list, split_reasoning_steps
from benchmark_pipeline.model_backends import GenerationConfig, build_backend
from benchmark_pipeline.prompts import build_keyword_extraction_prompt, keyword_extraction_system_prompt


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        tmp_path = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def _backup_once(path: Path) -> None:
    backup_path = path.with_suffix(path.suffix + ".bak_before_reasoning_backfill")
    if not backup_path.exists():
        backup_path.write_bytes(path.read_bytes())


def backfill_file(
    path: Path,
    backend,
    config: GenerationConfig,
    sleep_seconds: float,
    save_every: int,
    overwrite_steps: bool,
    overwrite_key_points: bool,
    workers: int,
) -> dict:
    rows = _read_jsonl(path)
    _backup_once(path)

    changed_steps = 0
    pending_key_point_indices: list[int] = []
    for index, row in enumerate(rows, start=1):
        raw_text = row.get("generation_raw_text", "")
        if overwrite_steps or not row.get("predicted_steps"):
            row["predicted_steps"] = deduplicate_keep_order(split_reasoning_steps(raw_text))
            changed_steps += 1

        if overwrite_key_points or not row.get("predicted_key_points"):
            pending_key_point_indices.append(index - 1)

    _write_jsonl_atomic(path, rows)

    changed_key_points = 0
    generated_key_points = 0
    errors: list[dict] = []

    def extract_keywords(row_index: int) -> tuple[int, str, list[str]]:
        row = rows[row_index]
        prompt = build_keyword_extraction_prompt(row, row.get("generation_raw_text", ""))
        raw_keywords = backend.generate(prompt, keyword_extraction_system_prompt(), config)
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
        return row_index, raw_keywords, deduplicate_keep_order(extract_bracket_list(raw_keywords))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(extract_keywords, row_index) for row_index in pending_key_point_indices]
        for future in as_completed(futures):
            try:
                row_index, raw_keywords, key_points = future.result()
            except Exception as exc:
                errors.append({"error": type(exc).__name__, "message": str(exc)})
                _write_jsonl_atomic(path, rows)
                print(
                    json.dumps(
                        {
                            "file": str(path),
                            "error": errors[-1],
                            "generated_key_points": generated_key_points,
                            "pending_key_points": len(pending_key_point_indices),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                continue
            rows[row_index]["keyword_extraction_raw_text"] = raw_keywords
            rows[row_index]["predicted_key_points"] = key_points
            changed_key_points += 1
            generated_key_points += 1

            if changed_key_points % save_every == 0:
                _write_jsonl_atomic(path, rows)
                print(
                    json.dumps(
                        {
                            "file": str(path),
                            "generated_key_points": generated_key_points,
                            "pending_key_points": len(pending_key_point_indices),
                            "changed_steps": changed_steps,
                            "changed_key_points": changed_key_points,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    if changed_steps or changed_key_points:
        _write_jsonl_atomic(path, rows)
        if not pending_key_point_indices:
            _write_jsonl_atomic(path, rows)
            print(
                json.dumps(
                    {
                        "file": str(path),
                        "total": len(rows),
                        "changed_steps": changed_steps,
                        "changed_key_points": changed_key_points,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    return {
        "file": str(path),
        "rows": len(rows),
        "changed_steps": changed_steps,
        "changed_key_points": changed_key_points,
        "generated_key_points": generated_key_points,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill predicted_steps and predicted_key_points from saved CoT outputs.")
    parser.add_argument("--input", action="append", required=True, help="Prediction JSONL file. Can be passed multiple times.")
    parser.add_argument("--provider", default="openai-compatible", choices=["openai-compatible", "anthropic-messages"])
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite-steps", action="store_true")
    parser.add_argument("--overwrite-key-points", action="store_true")
    args = parser.parse_args()

    backend = build_backend(
        provider=args.provider,
        model_name=args.model,
        api_key_env=args.api_key_env,
        base_url=args.base_url,
    )
    config = GenerationConfig(temperature=args.temperature, max_new_tokens=args.max_new_tokens)

    summaries = []
    for input_path in args.input:
        summaries.append(
            backfill_file(
                Path(input_path),
                backend,
                config,
                sleep_seconds=args.sleep_seconds,
                save_every=args.save_every,
                overwrite_steps=args.overwrite_steps,
                overwrite_key_points=args.overwrite_key_points,
                workers=args.workers,
            )
        )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
