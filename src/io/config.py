from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


def _resolve_repo_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = Path(__file__).resolve().parents[2] / resolved
    return resolved.resolve()


def _load_yaml_mapping(handle, *, source: Path) -> dict[str, object]:
    data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML document at {source} must be a mapping")
    return data


def _deep_merge(base: dict[str, object], override: dict[str, object]) -> dict[str, object]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)  # type: ignore[index]
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path, *, default_path: str | Path = "configs/default.yaml") -> dict[str, object]:
    config_path = _resolve_repo_path(path)
    base_path = _resolve_repo_path(default_path)

    with base_path.open("r", encoding="utf-8") as handle:
        base = _load_yaml_mapping(handle, source=base_path)

    if config_path == base_path:
        return base

    with config_path.open("r", encoding="utf-8") as handle:
        override = _load_yaml_mapping(handle, source=config_path)

    return _deep_merge(base, override)
