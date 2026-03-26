import pytest

from src.cli.derive_events import main
from src.io.jsonl import read_json, read_jsonl


def test_cli_writes_detector_artifacts_for_stub_backends(tmp_path):
    output_dir = tmp_path / "run"

    exit_code = main(
        [
            "--video",
            "tests/fixtures/synthetic/video_stub.mp4",
            "--tracking",
            "tests/fixtures/synthetic/sample_tracking.txt",
            "--output",
            str(output_dir),
            "--config",
            "configs/default.yaml",
        ]
    )

    assert exit_code == 0
    assert (output_dir / "hoop_tracks.jsonl").exists()
    assert (output_dir / "detector_diagnostics.json").exists()
    diagnostics = read_json(output_dir / "detector_diagnostics.json")
    assert diagnostics["ball"]["backend_name"] == "stub_ball"
    assert diagnostics["hoop"]["backend_name"] == "stub_hoop"


def test_cli_fails_fast_for_missing_selected_model(tmp_path):
    config_path = tmp_path / "selected.yaml"
    config_path.write_text(
        """
backends:
  ball: selected_ball_backend
  hoop: selected_hoop_backend
detectors:
  device: cuda
  ball:
    top_k: 8
    min_conf: 0.10
    max_speed_px: 140.0
    max_accel_px: 90.0
    max_gap_frames: 3
    radius_px_range: [2.0, 18.0]
  hoop:
    sample_stride: 5
    min_conf: 0.35
  selected:
    ball: missing_ball
    hoop: missing_hoop
  candidates:
    ball: []
    hoop: []
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(Exception):
        main(
            [
                "--video",
                "tests/fixtures/synthetic/video_stub.mp4",
                "--tracking",
                "tests/fixtures/synthetic/sample_tracking.txt",
                "--output",
                str(tmp_path / "out"),
                "--config",
                str(config_path),
            ]
        )


def test_cli_selected_mock_hoop_path_writes_dense_hoop_tracks(tmp_path):
    config_path = tmp_path / "selected_mock.yaml"
    output_dir = tmp_path / "selected_mock_out"
    config_path.write_text(
        """
backends:
  ball: selected_ball_backend
  hoop: selected_hoop_backend
detectors:
  device: cuda
  ball:
    top_k: 8
    min_conf: 0.10
    max_speed_px: 140.0
    max_accel_px: 90.0
    max_gap_frames: 3
    radius_px_range: [2.0, 18.0]
  hoop:
    sample_stride: 5
    min_conf: 0.35
  selected:
    ball: mock_ball
    hoop: mock_hoop
  candidates:
    ball:
      - name: mock_ball
        runner: ["python", "tests/fixtures/detectors/mock_runner.py", "--label", "sports ball"]
        model_path: tests/fixtures/synthetic/video_stub.mp4
        class_names: ["sports ball"]
    hoop:
      - name: mock_hoop
        runner: ["python", "tests/fixtures/detectors/mock_runner.py", "--label", "sports ball"]
        model_path: tests/fixtures/synthetic/video_stub.mp4
        class_names: ["sports ball"]
""".strip(),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--video",
            "tests/fixtures/synthetic/video_stub.mp4",
            "--tracking",
            "tests/fixtures/synthetic/sample_tracking.txt",
            "--output",
            str(output_dir),
            "--config",
            str(config_path),
        ]
    )

    hoop_tracks = read_jsonl(output_dir / "hoop_tracks.jsonl")
    diagnostics = read_json(output_dir / "detector_diagnostics.json")

    assert exit_code == 0
    assert [item["frame_idx"] for item in hoop_tracks] == [1, 2, 3, 4, 5]
    assert diagnostics["hoop"]["backend_name"] == "mock_hoop"
