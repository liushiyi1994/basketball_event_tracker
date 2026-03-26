from __future__ import annotations

import subprocess
from pathlib import Path

from src.detectors.errors import DetectorRuntimeError


def _build_select_expr(frame_indices: list[int]) -> str:
    selected = [f"eq(n\\,{frame_index - 1})" for frame_index in sorted(set(frame_indices))]
    return "+".join(selected)


def _validate_frame_indices(frame_indices: list[int]) -> None:
    if not frame_indices:
        raise ValueError("frame_indices must not be empty")
    if any(frame_index <= 0 for frame_index in frame_indices):
        raise ValueError("frame_indices must contain only positive frame numbers")


def _prepare_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for existing_path in output_dir.glob("*.png"):
        existing_path.unlink()


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    frame_indices: list[int],
) -> list[Path]:
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    _validate_frame_indices(frame_indices)
    _prepare_output_dir(output_dir)

    selected_indices = sorted(set(frame_indices))

    command = [
        "ffmpeg",
        "-y",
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
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise DetectorRuntimeError("ffmpeg binary not found") from exc
    if completed.returncode != 0:
        raise DetectorRuntimeError(completed.stderr.strip() or "ffmpeg frame extraction failed")

    sequential_paths = [output_dir / f"{position:06d}.png" for position in range(1, len(selected_indices) + 1)]
    for sequential_path, frame_index in zip(sequential_paths, selected_indices, strict=False):
        expected_path = output_dir / f"{frame_index:06d}.png"
        if sequential_path == expected_path:
            continue
        if sequential_path.exists():
            if expected_path.exists():
                expected_path.unlink()
            sequential_path.replace(expected_path)

    return [output_dir / f"{frame_index:06d}.png" for frame_index in frame_indices]
