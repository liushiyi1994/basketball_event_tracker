from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class VideoInfo:
    video_id: str
    path: str
    frame_count: int | None = None
    fps: float | None = None


def load_video_info(video_path: str | Path) -> VideoInfo:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Video path must be a file: {path}")
    return VideoInfo(video_id=path.stem, path=str(path))
