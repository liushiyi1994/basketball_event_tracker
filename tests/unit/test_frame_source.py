from pathlib import Path

import pytest

from src.detectors.errors import DetectorRuntimeError
from src.detectors.frame_source import extract_frames
from src.io.video import load_video_info


class Completed:
    def __init__(self, *, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_load_video_info_uses_ffprobe(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub", encoding="utf-8")

    def fake_run(command, capture_output, text, check):
        assert "ffprobe" in command[0]
        return Completed(
            returncode=0,
            stdout='{"streams":[{"width":1280,"height":720,"avg_frame_rate":"30000/1001","nb_frames":"42"}]}',
        )

    monkeypatch.setattr("subprocess.run", fake_run)
    info = load_video_info(video_path)

    assert info.width == 1280
    assert info.height == 720
    assert info.frame_count == 42
    assert round(info.fps, 2) == 29.97


def test_load_video_info_falls_back_when_ffprobe_returns_nonzero(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub", encoding="utf-8")

    def fake_run(command, capture_output, text, check):
        assert "ffprobe" in command[0]
        return Completed(returncode=1, stderr="ffprobe parse failed")

    monkeypatch.setattr("subprocess.run", fake_run)
    info = load_video_info(video_path)

    assert info.video_id == "clip"
    assert info.path == str(video_path)
    assert info.width is None
    assert info.height is None
    assert info.frame_count is None
    assert info.fps is None


def test_load_video_info_raises_when_ffprobe_binary_is_missing(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub", encoding="utf-8")

    def fake_run(command, capture_output, text, check):
        raise FileNotFoundError("ffprobe not found")

    monkeypatch.setattr("subprocess.run", fake_run)

    with pytest.raises(RuntimeError, match="ffprobe"):
        load_video_info(video_path)


def test_extract_frames_deduplicates_and_reuses_existing_output_dir(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub", encoding="utf-8")
    output_dir = tmp_path / "frames"
    output_dir.mkdir()
    (output_dir / "000001.png").write_text("stale-1", encoding="utf-8")
    (output_dir / "000003.png").write_text("stale-3", encoding="utf-8")

    calls = []

    def fake_run(command, capture_output, text, check):
        calls.append(command)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "000001.png").write_text("fresh-1", encoding="utf-8")
        (output_dir / "000002.png").write_text("fresh-2", encoding="utf-8")
        return Completed(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)
    extracted = extract_frames(video_path, output_dir, [3, 1, 3])

    assert len(calls) == 1
    assert "ffmpeg" in calls[0][0]
    vf_index = calls[0].index("-vf")
    assert "select='eq(n\\,0)+eq(n\\,2)'" == calls[0][vf_index + 1]
    vsync_index = calls[0].index("-vsync")
    assert calls[0][vsync_index + 1] == "0"
    assert extracted == [output_dir / "000003.png", output_dir / "000001.png", output_dir / "000003.png"]
    assert (output_dir / "000001.png").read_text(encoding="utf-8") == "fresh-1"
    assert (output_dir / "000003.png").read_text(encoding="utf-8") == "fresh-2"


def test_extract_frames_handles_adjacent_output_collisions(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub", encoding="utf-8")
    output_dir = tmp_path / "frames"

    def fake_run(command, capture_output, text, check):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "000001.png").write_text("first", encoding="utf-8")
        (output_dir / "000002.png").write_text("second", encoding="utf-8")
        return Completed(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)
    extracted = extract_frames(video_path, output_dir, [2, 3])

    assert extracted == [output_dir / "000002.png", output_dir / "000003.png"]
    assert (output_dir / "000002.png").read_text(encoding="utf-8") == "first"
    assert (output_dir / "000003.png").read_text(encoding="utf-8") == "second"


def test_extract_frames_raises_when_requested_output_is_missing(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub", encoding="utf-8")
    output_dir = tmp_path / "frames"

    def fake_run(command, capture_output, text, check):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "000001.png").write_text("first", encoding="utf-8")
        return Completed(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)

    with pytest.raises(DetectorRuntimeError, match="missing"):
        extract_frames(video_path, output_dir, [2, 3])


def test_extract_frames_rejects_invalid_frame_indices(tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub", encoding="utf-8")
    output_dir = tmp_path / "frames"

    with pytest.raises(ValueError, match="frame_indices"):
        extract_frames(video_path, output_dir, [])

    with pytest.raises(ValueError, match="positive"):
        extract_frames(video_path, output_dir, [1, 0])
