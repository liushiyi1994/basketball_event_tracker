from pathlib import Path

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


def test_extract_frames_builds_expected_ffmpeg_command(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub", encoding="utf-8")
    output_dir = tmp_path / "frames"

    calls = []

    def fake_run(command, capture_output, text, check):
        calls.append(command)
        output_dir.mkdir(parents=True, exist_ok=True)
        for frame_idx in (1, 3):
            (output_dir / f"{frame_idx:06d}.png").write_text("frame", encoding="utf-8")
        return Completed(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)
    extracted = extract_frames(video_path, output_dir, [1, 3])

    assert len(calls) == 1
    assert "ffmpeg" in calls[0][0]
    assert extracted == [output_dir / "000001.png", output_dir / "000003.png"]
