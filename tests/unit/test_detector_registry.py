import json
import subprocess
import sys
from pathlib import Path

from src.detectors.errors import DetectorSelectionError
from src.detectors.registry import build_ball_detector, build_hoop_detector


def _selected_detector_config() -> dict[str, object]:
    return {
        "backends": {
            "ball": "selected_ball_backend",
            "hoop": "selected_hoop_backend",
        },
        "detectors": {
            "device": "cuda",
            "candidates": {
                "ball": [
                    {
                        "name": "mock_ball",
                        "runner": ["python", "tests/fixtures/detectors/mock_runner.py", "--label", "sports ball"],
                        "model_path": "models/ball/mock.pt",
                        "class_names": ["sports ball"],
                    }
                ],
                "hoop": [
                    {
                        "name": "mock_hoop",
                        "runner": ["python", "tests/fixtures/detectors/mock_runner.py", "--label", "hoop"],
                        "model_path": "models/hoop/mock.pt",
                        "class_names": ["hoop"],
                    }
                ],
            },
            "selected": {
                "ball": "mock_ball",
                "hoop": "mock_hoop",
            },
        },
    }


def test_registry_builds_command_backed_detectors():
    config = _selected_detector_config()

    ball = build_ball_detector(config)
    hoop = build_hoop_detector(config)

    assert ball.name == "mock_ball"
    assert hoop.name == "mock_hoop"


def test_registry_builds_frame_only_selected_detectors():
    config = _selected_detector_config()

    ball = build_ball_detector(config)
    hoop = build_hoop_detector(config)

    assert hasattr(ball, "track_from_frames")
    assert not hasattr(ball, "track")
    assert hasattr(hoop, "detect_from_frames")
    assert not hasattr(hoop, "detect")


def test_registry_rejects_missing_selected_candidate():
    config = {
        "backends": {"ball": "selected_ball_backend", "hoop": "selected_hoop_backend"},
        "detectors": {"candidates": {"ball": [], "hoop": []}, "selected": {"ball": "missing", "hoop": "missing"}},
    }

    try:
        build_ball_detector(config)
    except DetectorSelectionError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("Expected DetectorSelectionError")


def test_mock_runner_emits_plan_shaped_rows():
    runner = Path("tests/fixtures/detectors/mock_runner.py")
    payload = {
        "model_path": "models/mock.pt",
        "device": "cpu",
        "frame_paths": ["frames/000001.jpg", "frames/000002.jpg"],
        "class_names": ["sports ball"],
    }

    completed = subprocess.run(
        [sys.executable, str(runner), "--label", "sports ball"],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    rows = json.loads(completed.stdout)
    assert rows[0]["frame_idx"] == 1
    assert rows[1]["frame_idx"] == 2
    assert rows[0]["source"] == "mock"
