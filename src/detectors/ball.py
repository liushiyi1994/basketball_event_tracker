from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.detectors.external import run_detector_command
from src.io.schema import BallObservation
from src.io.video import VideoInfo


class StubBallTracker:
    name = "stub_ball"

    def track(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[BallObservation]:
        return []


@dataclass(slots=True)
class SelectedBallTracker:
    name: str
    runner: list[str]
    model_path: str
    class_names: list[str]

    def track_from_frames(
        self,
        *,
        frame_paths: list[str | Path],
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[BallObservation]:
        detectors_config = config.get("detectors", {})
        device = "cpu"
        ball_config: dict[str, object] = {}
        if isinstance(detectors_config, dict):
            device = str(detectors_config.get("device", "cpu"))
            candidate_config = detectors_config.get("ball", {})
            if isinstance(candidate_config, dict):
                ball_config = candidate_config
        proposals = run_detector_command(
            runner=self.runner,
            model_path=self.model_path,
            frame_paths=frame_paths,
            class_names=self.class_names,
            device=device,
        )
        from src.detectors.temporal import build_ball_track

        return build_ball_track(video_info.video_id, proposals, ball_config)
