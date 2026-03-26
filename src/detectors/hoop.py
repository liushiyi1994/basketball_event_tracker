from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.detectors.errors import DetectorInitError
from src.detectors.external import run_detector_command
from src.detectors.frame_source import extract_frames
from src.detectors.types import DetectorDiagnostics
from src.io.schema import HoopObservation
from src.io.video import VideoInfo


class StubHoopDetector:
    name = "stub_hoop"

    def diagnostics(self) -> dict[str, object]:
        return DetectorDiagnostics(
            stage="hoop",
            backend_name=self.name,
            status="ok",
            model_path="",
            device="cpu",
            proposal_count=0,
            accepted_count=0,
            gap_count=0,
        ).to_dict()

    def detect(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[HoopObservation]:
        return []


@dataclass(slots=True)
class SelectedHoopDetector:
    name: str
    runner: list[str]
    model_path: str
    class_names: list[str]
    _last_diagnostics: dict[str, object] | None = None

    def diagnostics(self) -> dict[str, object]:
        if self._last_diagnostics is not None:
            return dict(self._last_diagnostics)
        return DetectorDiagnostics(
            stage="hoop",
            backend_name=self.name,
            status="ok",
            model_path=self.model_path,
            device="",
            proposal_count=0,
            accepted_count=0,
            gap_count=0,
        ).to_dict()

    def detect_from_frames(
        self,
        *,
        frame_paths: list[str | Path],
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[HoopObservation]:
        proposals = run_detector_command(
            runner=self.runner,
            model_path=self.model_path,
            frame_paths=frame_paths,
            class_names=self.class_names,
            device=str(config["detectors"]["device"]),
        )
        try:
            from src.detectors.temporal import stabilize_hoop_track
        except ModuleNotFoundError as exc:
            raise DetectorInitError("Detector temporal helpers are unavailable") from exc

        observations = stabilize_hoop_track(video_info.video_id, proposals, config["detectors"]["hoop"])
        self._last_diagnostics = DetectorDiagnostics(
            stage="hoop",
            backend_name=self.name,
            status="ok",
            model_path=self.model_path,
            device=str(config["detectors"]["device"]),
            proposal_count=len(proposals),
            accepted_count=len(observations),
            gap_count=0,
        ).to_dict()
        return observations

    def detect(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[HoopObservation]:
        frame_count = video_info.frame_count or 0
        if frame_count <= 0:
            self._last_diagnostics = DetectorDiagnostics(
                stage="hoop",
                backend_name=self.name,
                status="ok",
                model_path=self.model_path,
                device=str(config["detectors"]["device"]),
                proposal_count=0,
                accepted_count=0,
                gap_count=0,
                notes=["frame_count unavailable"],
            ).to_dict()
            return []
        sample_stride = max(1, int(config["detectors"]["hoop"]["sample_stride"]))
        frame_paths = extract_frames(
            video_path,
            Path("runs") / video_info.video_id / "hoop_frames",
            list(range(1, frame_count + 1, sample_stride)),
        )
        return self.detect_from_frames(frame_paths=frame_paths, video_info=video_info, config=config)
