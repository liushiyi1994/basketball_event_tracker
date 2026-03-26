from pathlib import Path

import pytest

from src.detectors.external import run_detector_command


@pytest.mark.detector_models
def test_ultralytics_candidate_runner_loads_local_weights():
    model_path = Path("models/ball/candidate_yolo26_s.pt")
    if not model_path.exists():
        pytest.skip("Local Ultralytics weights not present")

    frame_path = Path(".codex_tmp") / "detector_models" / "000001.png"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    frame_path.write_bytes(b"fake")

    rows = run_detector_command(
        runner=["python", "tools/detectors/run_ultralytics_predict.py"],
        model_path=str(model_path),
        frame_paths=[frame_path],
        class_names=["sports ball"],
        device="cuda",
    )

    assert isinstance(rows, list)


@pytest.mark.detector_models
def test_rtdetrv2_candidate_runner_loads_local_weights():
    model_path = Path("models/ball/candidate_rtdetrv2_s")
    if not model_path.exists():
        pytest.skip("Local RT-DETRv2 weights not present")

    frame_path = Path(".codex_tmp") / "detector_models" / "000001.png"
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    frame_path.write_bytes(b"fake")

    rows = run_detector_command(
        runner=["python", "tools/detectors/run_rtdetrv2_predict.py"],
        model_path=str(model_path),
        frame_paths=[frame_path],
        class_names=["sports ball"],
        device="cuda",
    )

    assert isinstance(rows, list)
