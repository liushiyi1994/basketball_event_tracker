from src.detectors.errors import DetectorSelectionError
from src.detectors.registry import build_ball_detector, build_hoop_detector


def test_registry_builds_command_backed_detectors():
    config = {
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

    ball = build_ball_detector(config)
    hoop = build_hoop_detector(config)

    assert ball.name == "mock_ball"
    assert hoop.name == "mock_hoop"


def test_registry_rejects_missing_selected_candidate():
    misconfigured_backend = {"backends": {}, "detectors": {"candidates": {"ball": [], "hoop": []}, "selected": {}}}

    try:
        build_ball_detector(misconfigured_backend)
    except DetectorSelectionError:
        pass
    else:
        raise AssertionError("Expected DetectorSelectionError for missing backend selection")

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
