from __future__ import annotations

from pathlib import Path

from src.io.schema import HoopObservation
from src.io.video import VideoInfo


class StubHoopDetector:
    name = "stub_hoop"

    def detect(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[HoopObservation]:
        return []
