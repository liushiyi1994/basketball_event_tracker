import os
import sys
from pathlib import Path

from src.detectors.external import run_detector_command


def test_run_detector_command_uses_session_python_and_repo_runtime_env(tmp_path):
    runner_path = tmp_path / "echo_runtime.py"
    runner_path.write_text(
        "\n".join(
            [
                "from __future__ import annotations",
                "",
                "import json",
                "import os",
                "import sys",
                "",
                "payload = json.load(sys.stdin)",
                "json.dump(",
                "    [",
                "        {",
                '            "frame_idx": 1,',
                '            "bbox_xyxy": [1.0, 2.0, 3.0, 4.0],',
                '            "conf": 0.9,',
                '            "label": payload["class_names"][0],',
                '            "backend_name": sys.executable,',
                '            "source": "|".join([',
                '                os.environ.get("YOLO_CONFIG_DIR", ""),',
                '                os.environ.get("PYTHONPATH", ""),',
                '                os.environ.get("MODEL_CACHE_DIR", ""),',
                '                os.environ.get("MODELS_CACHE_AUTH_ENABLED", ""),',
                '            ]),',
                "        }",
                "    ],",
                "    sys.stdout,",
                ")",
            ]
        ),
        encoding="utf-8",
    )
    frame_path = tmp_path / "000001.png"
    frame_path.write_bytes(b"frame")

    rows = run_detector_command(
        runner=["python", str(runner_path)],
        model_path="models/mock.pt",
        frame_paths=[frame_path],
        class_names=["ball"],
        device="cpu",
    )

    assert rows[0].backend_name == sys.executable
    yolo_config_dir, python_path, model_cache_dir, auth_enabled = rows[0].source.split("|", maxsplit=3)
    assert Path(yolo_config_dir).resolve() == Path.cwd().resolve()
    assert str((Path.cwd() / ".vendor").resolve()) in python_path.split(os.pathsep)
    assert Path(model_cache_dir).resolve() == (Path.cwd() / ".cache" / "roboflow").resolve()
    assert auth_enabled == "false"
