from __future__ import annotations

from copy import deepcopy
from pathlib import Path

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - fallback for stripped test envs
    yaml = None


def _parse_scalar(raw: str) -> object:
    value = raw.strip()
    if value[:1] == value[-1:] and value[:1] in {'"', "'"}:
        return value[1:-1]
    lowered = value.lower()
    if lowered in {"null", "none", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if any(ch in lowered for ch in (".", "e")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _fallback_safe_load(text: str) -> dict[str, object]:
    root: dict[str, object] = {}
    stack: list[tuple[dict[str, object], int]] = [(root, -1)]

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        while stack and indent <= stack[-1][1]:
            stack.pop()

        parent = stack[-1][0]
        key, sep, value = stripped.partition(":")
        if not sep:
            continue

        key = key.strip()
        value = value.strip()
        if not value:
            child: dict[str, object] = {}
            parent[key] = child
            stack.append((child, indent))
        else:
            parent[key] = _parse_scalar(value)

    return root


def _safe_load(handle) -> dict[str, object]:
    if yaml is not None:
        return yaml.safe_load(handle) or {}
    return _fallback_safe_load(handle.read())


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
        base = _safe_load(handle)

    if config_path.resolve() == base_path.resolve():
        return base

    with config_path.open("r", encoding="utf-8") as handle:
        override = _safe_load(handle)

    return _deep_merge(base, override)
