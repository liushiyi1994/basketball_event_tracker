from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

from src.detectors.errors import DetectorInitError, DetectorRuntimeError
from src.detectors.types import ProposalBox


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
    try:
        completed = subprocess.run(
            list(runner),
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=False,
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
