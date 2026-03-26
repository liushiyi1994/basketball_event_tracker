from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


def _deep_merge(base: dict[str, object], override: dict[str, object]) -> dict[str, object]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)  # type: ignore[index]
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path, *, default_path: str | Path = "configs/default.yaml") -> dict[str, object]:
    config_path = Path(path)
    base_path = Path(default_path)

    with base_path.open("r", encoding="utf-8") as handle:
        base = yaml.safe_load(handle) or {}

    if config_path.resolve() == base_path.resolve():
        return base

    with config_path.open("r", encoding="utf-8") as handle:
        override = yaml.safe_load(handle) or {}

    return _deep_merge(base, override)
