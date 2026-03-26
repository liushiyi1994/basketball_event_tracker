from pathlib import Path

import pytest

from src.detectors.external import run_detector_command
from src.detectors.frame_source import extract_frames


def _extract_fixture_frame(tmp_path, frame_indices: list[int]) -> list[Path]:
    return extract_frames(
        "tests/fixtures/synthetic/video_stub.mp4",
        tmp_path / "frames",
        frame_indices,
    )


@pytest.mark.detector_models
def test_ultralytics_candidate_runner_loads_local_weights(tmp_path):
    frame_paths = _extract_fixture_frame(tmp_path, [1])

    model_path = Path("models/ball/candidate_yolo26_s.pt")
    if not model_path.exists():
        pytest.skip("Local Ultralytics weights not present")

    rows = run_detector_command(
        runner=["python", "tools/detectors/run_ultralytics_predict.py"],
        model_path=str(model_path),
        frame_paths=frame_paths,
        class_names=["sports ball"],
        device="cuda",
    )

    assert isinstance(rows, list)
    assert all(row.frame_idx == 1 for row in rows)
    assert all(row.backend_name == model_path.stem for row in rows)
    assert all(row.source.startswith("ultralytics:") for row in rows)


@pytest.mark.detector_models
def test_rtdetrv2_candidate_runner_loads_local_weights(tmp_path):
    frame_paths = _extract_fixture_frame(tmp_path, [1])

    model_path = Path("models/ball/candidate_rtdetrv2_s")
    if not model_path.exists():
        pytest.skip("Local RT-DETRv2 weights not present")

    rows = run_detector_command(
        runner=["python", "tools/detectors/run_rtdetrv2_predict.py"],
        model_path=str(model_path),
        frame_paths=frame_paths,
        class_names=["sports ball"],
        device="cuda",
    )

    assert isinstance(rows, list)
    assert all(row.frame_idx == 1 for row in rows)
    assert all(row.backend_name == model_path.stem for row in rows)
    assert all(row.source.startswith("rtdetrv2:") for row in rows)
