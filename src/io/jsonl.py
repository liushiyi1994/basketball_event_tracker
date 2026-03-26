from __future__ import annotations

import json
from pathlib import Path

from src.io.schema import AUX_LABELS, EVENT_LABELS


def _canonicalize_json(value: object) -> object:
    if isinstance(value, dict):
        keys = set(value)
        if keys == set(EVENT_LABELS):
            return {label: _canonicalize_json(value[label]) for label in EVENT_LABELS}
        if keys == set(AUX_LABELS):
            return {label: _canonicalize_json(value[label]) for label in AUX_LABELS}
        return {key: _canonicalize_json(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_canonicalize_json(item) for item in value]
    if isinstance(value, tuple):
        return [_canonicalize_json(item) for item in value]
    return value


def write_jsonl(path: str | Path, rows: list[dict[str, object]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(_canonicalize_json(row), ensure_ascii=True, separators=(",", ":"), allow_nan=False))
            handle.write("\n")


def read_jsonl(path: str | Path) -> list[dict[str, object]]:
    input_path = Path(path)
    if not input_path.exists():
        return []
    with input_path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: str | Path, payload: object) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(_canonicalize_json(payload), handle, ensure_ascii=True, indent=2, allow_nan=False)
        handle.write("\n")


def read_json(path: str | Path) -> object:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)
