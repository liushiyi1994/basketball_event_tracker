from __future__ import annotations

from src.detectors.ball import SelectedBallTracker, StubBallTracker
from src.detectors.errors import DetectorSelectionError
from src.detectors.hoop import SelectedHoopDetector, StubHoopDetector


def _find_candidate(candidates: list[dict[str, object]], name: str) -> dict[str, object]:
    for candidate in candidates:
        if candidate.get("name") == name:
            return candidate
    raise DetectorSelectionError(f"Detector candidate not found: {name}")


def build_ball_detector(config: dict[str, object]) -> StubBallTracker | SelectedBallTracker:
    backend_name = str((config.get("backends") or {}).get("ball", ""))
    if backend_name == "stub_ball":
        return StubBallTracker()
    if backend_name != "selected_ball_backend":
        raise DetectorSelectionError(f"Unsupported ball backend: {backend_name}")

    detectors = config.get("detectors") or {}
    selected_name = str((detectors.get("selected") or {}).get("ball", ""))
    candidates = (detectors.get("candidates") or {}).get("ball") or []
    candidate = _find_candidate(candidates, selected_name)
    return SelectedBallTracker(
        name=str(candidate["name"]),
        runner=[str(part) for part in candidate["runner"]],
        model_path=str(candidate["model_path"]),
        class_names=[str(name) for name in candidate.get("class_names", [])],
    )


def build_hoop_detector(config: dict[str, object]) -> StubHoopDetector | SelectedHoopDetector:
    backend_name = str((config.get("backends") or {}).get("hoop", ""))
    if backend_name == "stub_hoop":
        return StubHoopDetector()
    if backend_name != "selected_hoop_backend":
        raise DetectorSelectionError(f"Unsupported hoop backend: {backend_name}")

    detectors = config.get("detectors") or {}
    selected_name = str((detectors.get("selected") or {}).get("hoop", ""))
    candidates = (detectors.get("candidates") or {}).get("hoop") or []
    candidate = _find_candidate(candidates, selected_name)
    return SelectedHoopDetector(
        name=str(candidate["name"]),
        runner=[str(part) for part in candidate["runner"]],
        model_path=str(candidate["model_path"]),
        class_names=[str(name) for name in candidate.get("class_names", [])],
        track_config=dict(candidate.get("track_config", {})),
    )
