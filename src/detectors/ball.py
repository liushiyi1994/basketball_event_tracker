from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.detectors.errors import DetectorInitError
from src.detectors.external import run_detector_command
from src.detectors.frame_source import extract_frames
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
        proposals = run_detector_command(
            runner=self.runner,
            model_path=self.model_path,
            frame_paths=frame_paths,
            class_names=self.class_names,
            device=str(config["detectors"]["device"]),
        )
        try:
            from src.detectors.temporal import build_ball_track
        except ModuleNotFoundError as exc:
            raise DetectorInitError("Detector temporal helpers are unavailable") from exc

        return build_ball_track(video_info.video_id, proposals, config["detectors"]["ball"])

    def track(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[BallObservation]:
        frame_count = video_info.frame_count or 0
        frame_paths = extract_frames(
            video_path,
            Path("runs") / video_info.video_id / "ball_frames",
            list(range(1, frame_count + 1)),
        )
        return self.track_from_frames(frame_paths=frame_paths, video_info=video_info, config=config)
