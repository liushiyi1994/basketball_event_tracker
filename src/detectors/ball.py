from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.detectors.external import run_detector_command
from src.detectors.types import ProposalBox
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


def build_ball_track(
    video_id: str,
    proposals: list[ProposalBox],
    config: dict[str, object],
) -> list[BallObservation]:
    _ = config
    observations: list[BallObservation] = []
    for proposal in proposals:
        x1, y1, x2, y2 = proposal.bbox_xyxy
        observations.append(
            BallObservation(
                video_id=video_id,
                frame_idx=proposal.frame_idx,
                x=(x1 + x2) / 2.0,
                y=(y1 + y2) / 2.0,
                conf=proposal.conf,
                source=proposal.source,
            )
        )
    return observations


@dataclass(slots=True)
class SelectedBallTracker:
    name: str
    runner: list[str]
    model_path: str
    class_names: list[str]

    def track(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[BallObservation]:
        _ = video_path
        return self.track_from_frames(frame_paths=[], video_info=video_info, config=config)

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
        return build_ball_track(video_info.video_id, proposals, ball_config)
