from __future__ import annotations

from pathlib import Path

from src.io.video import VideoInfo


class StubCourtKeypointDetector:
    name = "stub_court"

    def detect(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[dict[str, object]]:
        return []
