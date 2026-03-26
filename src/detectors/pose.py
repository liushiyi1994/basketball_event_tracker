from __future__ import annotations

from pathlib import Path


class NullPoseBackend:
    name = "null_pose"

    def infer_window(
        self,
        video_path: str | Path,
        start_frame: int,
        end_frame: int,
        player_boxes: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        return []
