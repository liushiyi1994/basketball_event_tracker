from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path

try:
    import yaml  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - exercised indirectly in this sandbox
    yaml = None


def _resolve_repo_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = Path(__file__).resolve().parents[2] / resolved
    return resolved.resolve()


def _load_yaml_mapping(handle, *, source: Path) -> dict[str, object]:
    if yaml is not None:
        data = yaml.safe_load(handle)
    else:
        data = _load_simple_yaml(handle.read(), source=source)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML document at {source} must be a mapping")
    return data


def _coerce_scalar(value: str) -> object:
    if value in {"null", "Null", "NULL", "~"}:
        return None
    if value in {"true", "True", "TRUE"}:
        return True
    if value in {"false", "False", "FALSE"}:
        return False
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _load_simple_yaml(text: str, *, source: Path) -> dict[str, object]:
    stripped_text = text.strip()
    if stripped_text and ":" not in stripped_text:
        try:
            return ast.literal_eval(stripped_text)
        except (ValueError, SyntaxError):
            return stripped_text

    root: dict[str, object] = {}
    stack: list[tuple[int, dict[str, object]]] = [(0, root)]

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if indent % 2 != 0:
            raise ValueError(f"Unsupported indentation in YAML document at {source}:{lineno}")

        while stack and indent < stack[-1][0]:
            stack.pop()
        if not stack:
            raise ValueError(f"Invalid YAML structure at {source}:{lineno}")

        parent_indent, parent = stack[-1]
        if indent > parent_indent and indent != parent_indent + 2:
            raise ValueError(f"Unsupported nesting in YAML document at {source}:{lineno}")

        if ":" not in stripped:
            raise ValueError(f"Invalid YAML line at {source}:{lineno}")

        key, raw_value = stripped.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if not key:
            raise ValueError(f"Invalid YAML key at {source}:{lineno}")

        if raw_value == "":
            nested: dict[str, object] = {}
            parent[key] = nested
            stack.append((indent + 2, nested))
            continue

        parent[key] = _coerce_scalar(raw_value)

    return root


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
