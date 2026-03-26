from __future__ import annotations

import subprocess
from pathlib import Path

from src.detectors.errors import DetectorRuntimeError


def _build_select_expr(frame_indices: list[int]) -> str:
    selected = [f"eq(n\\,{frame_index - 1})" for frame_index in sorted(frame_indices)]
    return "+".join(selected)


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    frame_indices: list[int],
) -> list[Path]:
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select='{_build_select_expr(frame_indices)}'",
        "-vsync",
        "0",
        str(output_dir / "%06d.png"),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise DetectorRuntimeError(completed.stderr.strip() or "ffmpeg frame extraction failed")

    selected_indices = sorted(frame_indices)
    sequential_paths = [output_dir / f"{position:06d}.png" for position in range(1, len(selected_indices) + 1)]
    for sequential_path, frame_index in zip(sequential_paths, selected_indices, strict=False):
        expected_path = output_dir / f"{frame_index:06d}.png"
        if expected_path.exists():
            continue
        if sequential_path.exists():
            sequential_path.replace(expected_path)

    return [output_dir / f"{frame_index:06d}.png" for frame_index in frame_indices]
