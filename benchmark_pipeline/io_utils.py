from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Set


def ensure_parent_dir(path: str | Path) -> None:
    Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: str | Path) -> List[Dict]:
    records: List[Dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
    return records


def append_jsonl(path: str | Path, record: Dict) -> None:
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: str | Path, payload: Dict) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def clear_file(path: str | Path) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8"):
        pass


def load_existing_ids(path: str | Path) -> Set[str]:
    output_path = Path(path)
    if not output_path.exists():
        return set()

    seen: Set[str] = set()
    for record in read_jsonl(output_path):
        record_id = str(record.get("id", "")).strip()
        if record_id:
            seen.add(record_id)
    return seen


def iter_slice(records: Iterable[Dict], start_index: int, max_samples: int | None) -> Iterable[Dict]:
    end_index = None if max_samples is None else start_index + max_samples
    for index, record in enumerate(records):
        if index < start_index:
            continue
        if end_index is not None and index >= end_index:
            break
        yield record
