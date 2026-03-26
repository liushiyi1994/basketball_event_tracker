from pathlib import Path

from src.detectors.ball import StubBallTracker
from src.detectors.court import StubCourtKeypointDetector
from src.detectors.hoop import StubHoopDetector
from src.detectors.pose import NullPoseBackend
from src.io.config import load_config
from src.io.video import load_video_info


def test_load_config_merges_default_and_override():
    config = load_config(Path("configs/indoor.yaml"))

    assert config["control_radius_px"] == 68.0
    assert config["backends"]["ball"] == "stub_ball"
    assert config["scoring"]["above_margin_px"] == 14.0


def test_stub_backends_return_empty_outputs(tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub video file", encoding="utf-8")
    video_info = load_video_info(video_path)

    assert video_info.video_id == "clip"
    assert StubBallTracker().track(video_path, video_info, {}) == []
    assert StubHoopDetector().detect(video_path, video_info, {}) == []
    assert StubCourtKeypointDetector().detect(video_path, video_info, {}) == []
    assert NullPoseBackend().infer_window(video_path, 1, 3, []) == []


def test_load_video_info_rejects_directory(tmp_path):
    video_dir = tmp_path / "clip_dir"
    video_dir.mkdir()

    try:
        load_video_info(video_dir)
    except IsADirectoryError as exc:
        assert "Video path must be a file" in str(exc)
    else:
        raise AssertionError("Expected IsADirectoryError")


def test_load_config_uses_repo_default_outside_cwd_and_rejects_bad_yaml(tmp_path, monkeypatch):
    repo_config = Path(__file__).resolve().parents[2] / "configs" / "indoor.yaml"
    monkeypatch.chdir(tmp_path)

    config = load_config(repo_config)
    assert config["control_radius_px"] == 68.0

    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("[]\n", encoding="utf-8")

    try:
        load_config(bad_config)
    except ValueError as exc:
        assert "must be a mapping" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_load_config_resolves_relative_override_from_repo_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    config = load_config("configs/indoor.yaml")

    assert config["control_radius_px"] == 68.0
