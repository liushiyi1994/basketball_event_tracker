import importlib.util
import io
import json
import sys
import types
from pathlib import Path


RUNNER_PATH = Path(__file__).resolve().parents[2] / "tools" / "detectors" / "run_roboflow_predict.py"


class _FakePrediction:
    def __init__(self, *, class_name, confidence, x, y, width, height):
        self.class_name = class_name
        self.confidence = confidence
        self.x = x
        self.y = y
        self.width = width
        self.height = height


class _FakeResponse:
    def __init__(self, predictions):
        self.predictions = predictions


def _load_runner_module(monkeypatch, fake_model):
    fake_inference = types.ModuleType("inference")
    fake_inference.get_model = lambda model_id, api_key=None: fake_model
    monkeypatch.setitem(sys.modules, "inference", fake_inference)

    spec = importlib.util.spec_from_file_location("test_run_roboflow_predict_module", RUNNER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_roboflow_predict_filters_and_serializes_rows(monkeypatch):
    captured = {}

    class _FakeModel:
        def infer(self, image, confidence=0.0):
            captured["image"] = image
            captured["confidence"] = confidence
            return [
                _FakeResponse(
                    [
                        _FakePrediction(
                            class_name="HOOP",
                            confidence=0.8,
                            x=50.0,
                            y=60.0,
                            width=20.0,
                            height=10.0,
                        ),
                        _FakePrediction(
                            class_name="-0",
                            confidence=0.9,
                            x=10.0,
                            y=10.0,
                            width=4.0,
                            height=4.0,
                        ),
                    ]
                )
            ]

    module = _load_runner_module(monkeypatch, _FakeModel())
    payload = {
        "model_path": "hoop-gbvbe/1",
        "device": "cuda",
        "frame_paths": [r"C:\tmp\000123.png"],
        "class_names": ["HOOP"],
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)

    assert module.main() == 0

    rows = json.loads(stdout.getvalue())
    assert captured == {"image": "C:/tmp/000123.png", "confidence": 0.0}
    assert rows == [
        {
            "frame_idx": 123,
            "bbox_xyxy": [40.0, 55.0, 60.0, 65.0],
            "conf": 0.8,
            "label": "HOOP",
            "backend_name": "hoop-gbvbe_1",
            "source": "roboflow:hoop-gbvbe/1",
        }
    ]
