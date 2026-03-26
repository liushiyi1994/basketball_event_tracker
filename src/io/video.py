from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


@dataclass(slots=True)
class VideoInfo:
    """Video metadata for real clips or synthetic stubs.

    `width`, `height`, `frame_count`, and `fps` may be unavailable when the
    file is a placeholder or ffprobe cannot decode it.
    """

    video_id: str
    path: str
    width: int | None = None
    height: int | None = None
    frame_count: int | None = None
    fps: float | None = None


def _parse_fps(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    try:
        return float(Fraction(value))
    except (ZeroDivisionError, ValueError):
        return None


def load_video_info(video_path: str | Path) -> VideoInfo:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Video path must be a file: {path}")

    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe binary not found") from exc

    if completed.returncode != 0:
        return VideoInfo(video_id=path.stem, path=str(path))

    payload = json.loads(completed.stdout or "{}")
    stream = (payload.get("streams") or [{}])[0]
    width = stream.get("width")
    height = stream.get("height")
    nb_frames = stream.get("nb_frames")

    return VideoInfo(
        video_id=path.stem,
        path=str(path),
        width=int(width) if width is not None else None,
        height=int(height) if height is not None else None,
        frame_count=int(nb_frames) if nb_frames not in (None, "N/A") else None,
        fps=_parse_fps(stream.get("avg_frame_rate")),
    )
