from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.detectors.external import run_detector_command
from src.detectors.types import ProposalBox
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


def stabilize_hoop_track(
    video_id: str,
    proposals: list[ProposalBox],
    config: dict[str, object],
) -> list[HoopObservation]:
    _ = config
    return [
        HoopObservation(
            video_id=video_id,
            frame_idx=proposal.frame_idx,
            bbox_xyxy=proposal.bbox_xyxy,
            conf=proposal.conf,
            source=proposal.source,
        )
        for proposal in proposals
    ]


@dataclass(slots=True)
class SelectedHoopDetector:
    name: str
    runner: list[str]
    model_path: str
    class_names: list[str]

    def detect(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[HoopObservation]:
        _ = video_path
        return self.detect_from_frames(frame_paths=[], video_info=video_info, config=config)

    def detect_from_frames(
        self,
        *,
        frame_paths: list[str | Path],
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[HoopObservation]:
        detectors_config = config.get("detectors", {})
        device = "cpu"
        hoop_config: dict[str, object] = {}
        if isinstance(detectors_config, dict):
            device = str(detectors_config.get("device", "cpu"))
            candidate_config = detectors_config.get("hoop", {})
            if isinstance(candidate_config, dict):
                hoop_config = candidate_config
        proposals = run_detector_command(
            runner=self.runner,
            model_path=self.model_path,
            frame_paths=frame_paths,
            class_names=self.class_names,
            device=device,
        )
        return stabilize_hoop_track(video_info.video_id, proposals, hoop_config)
