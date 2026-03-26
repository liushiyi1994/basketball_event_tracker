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
    for existing_path in output_dir.iterdir():
        if existing_path.is_file() and (existing_path.suffix == ".png" or existing_path.name.endswith(".stage")):
            existing_path.unlink()


def _stage_path(sequential_path: Path) -> Path:
    return sequential_path.with_name(f".{sequential_path.name}.stage")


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
    requested_paths = [output_dir / f"{frame_index:06d}.png" for frame_index in frame_indices]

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
    staged_paths: list[tuple[Path, Path]] = []
    for sequential_path, frame_index in zip(sequential_paths, selected_indices, strict=False):
        expected_path = output_dir / f"{frame_index:06d}.png"
        if sequential_path == expected_path:
            staged_paths.append((sequential_path, expected_path))
            continue
        if sequential_path.exists():
            staged_path = _stage_path(sequential_path)
            if staged_path.exists():
                staged_path.unlink()
            sequential_path.replace(staged_path)
            staged_paths.append((staged_path, expected_path))

    for staged_path, expected_path in staged_paths:
        if staged_path == expected_path:
            continue
        if expected_path.exists():
            expected_path.unlink()
        staged_path.replace(expected_path)

    missing_paths = [path for path in requested_paths if not path.exists()]
    if missing_paths:
        missing_list = ", ".join(str(path) for path in missing_paths)
        raise DetectorRuntimeError(f"ffmpeg exited 0 but missing output(s): {missing_list}")

    return requested_paths
