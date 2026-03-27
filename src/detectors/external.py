from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from src.detectors.errors import DetectorInitError, DetectorRuntimeError
from src.detectors.types import ProposalBox


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_runner_command(runner: Sequence[str]) -> list[str]:
    command = [str(part) for part in runner]
    if command and command[0].lower() in {"python", "python.exe"}:
        command[0] = sys.executable
    return command


def _build_runner_env() -> dict[str, str]:
    env = os.environ.copy()
    repo_root = _repo_root().resolve()
    env.setdefault("YOLO_CONFIG_DIR", str(repo_root))
    env.setdefault("MODEL_CACHE_DIR", str((repo_root / ".cache" / "roboflow").resolve()))
    env.setdefault("MODELS_CACHE_AUTH_ENABLED", "false")

    vendor_path = repo_root / ".vendor"
    if vendor_path.exists():
        python_path_parts = [str(vendor_path.resolve())]
        existing_python_path = env.get("PYTHONPATH")
        if existing_python_path:
            python_path_parts.append(existing_python_path)
        env["PYTHONPATH"] = os.pathsep.join(python_path_parts)
    return env


def run_detector_command(
    *,
    runner: Sequence[str],
    model_path: str,
    frame_paths: Sequence[str | Path],
    class_names: Sequence[str],
    device: str,
) -> list[ProposalBox]:
    if not frame_paths:
        return []

    payload = {
        "model_path": model_path,
        "device": device,
        "frame_paths": [str(path) for path in frame_paths],
        "class_names": list(class_names),
    }
    command = _resolve_runner_command(runner)
    try:
        completed = subprocess.run(
            command,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=False,
            cwd=str(_repo_root()),
            env=_build_runner_env(),
        )
    except FileNotFoundError as exc:
        executable = runner[0] if runner else "<missing runner>"
        raise DetectorInitError(f"Detector runner not found: {executable}") from exc
    if completed.returncode != 0:
        stderr = completed.stderr or ""
        if "ModuleNotFoundError" in stderr or "ImportError" in stderr:
            raise DetectorInitError(stderr.strip() or "Detector backend failed to import")
        raise DetectorRuntimeError(stderr.strip() or "Detector backend command failed")

    try:
        rows = json.loads(completed.stdout or "[]")
    except json.JSONDecodeError as exc:
        raise DetectorRuntimeError("Detector backend returned invalid JSON") from exc

    proposals: list[ProposalBox] = []
    for row in rows:
        try:
            bbox_values = row["bbox_xyxy"]
            bbox = tuple(float(value) for value in bbox_values)
            if len(bbox) != 4:
                raise ValueError("bbox_xyxy must contain exactly 4 values")
            proposals.append(
                ProposalBox(
                    frame_idx=int(row["frame_idx"]),
                    bbox_xyxy=(bbox[0], bbox[1], bbox[2], bbox[3]),
                    conf=float(row["conf"]),
                    label=str(row["label"]),
                    backend_name=str(row["backend_name"]),
                    source=str(row["source"]),
                )
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise DetectorRuntimeError("Detector backend returned malformed proposal rows") from exc
    return proposals
