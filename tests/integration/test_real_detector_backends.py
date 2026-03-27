from pathlib import Path

import pytest

from src.detectors.external import run_detector_command


FIXTURE_FRAME_PATH = Path("tests/fixtures/detectors/000001.png")


@pytest.mark.detector_models
def test_ultralytics_candidate_runner_loads_local_weights():
    model_path = Path("models/ball/candidate_yolo26_s.pt")
    if not model_path.exists():
        pytest.skip("Local Ultralytics weights not present")
    frame_paths = [FIXTURE_FRAME_PATH]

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
def test_rtdetrv2_candidate_runner_loads_local_weights():
    model_path = Path("models/ball/candidate_rtdetrv2_s")
    if not model_path.exists():
        pytest.skip("Local RT-DETRv2 weights not present")
    frame_paths = [FIXTURE_FRAME_PATH]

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


@pytest.mark.detector_models
def test_yoloe_candidate_runner_loads_local_weights():
    model_path = Path("models/hoop/candidate_yoloe26_s.pt")
    if not model_path.exists():
        pytest.skip("Local YOLOE weights not present")
    frame_paths = [FIXTURE_FRAME_PATH]

    rows = run_detector_command(
        runner=["python", "tools/detectors/run_yoloe_predict.py"],
        model_path=str(model_path),
        frame_paths=frame_paths,
        class_names=["ring"],
        device="cuda",
    )

    assert isinstance(rows, list)
    assert all(row.frame_idx == 1 for row in rows)
    assert all(row.backend_name == model_path.stem for row in rows)
    assert all(row.source.startswith("yoloe:") for row in rows)


@pytest.mark.detector_models
def test_roboflow_candidate_runner_loads_cached_model():
    cache_path = Path(".cache/roboflow/hoop-gbvbe/1/weights.onnx")
    if not cache_path.exists():
        pytest.skip("Local Roboflow cache not present")
    frame_paths = [FIXTURE_FRAME_PATH]

    rows = run_detector_command(
        runner=["python", "tools/detectors/run_roboflow_predict.py"],
        model_path="hoop-gbvbe/1",
        frame_paths=frame_paths,
        class_names=["HOOP"],
        device="cuda",
    )

    assert isinstance(rows, list)
    assert all(row.frame_idx == 1 for row in rows)
    assert all(row.backend_name == "hoop-gbvbe_1" for row in rows)
    assert all(row.source.startswith("roboflow:hoop-gbvbe/1") for row in rows)
