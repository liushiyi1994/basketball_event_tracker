from pathlib import Path

from src.adapters.trackid3x3 import load_trackid3x3


def test_load_trackid3x3_sorts_tracks_and_preserves_ids():
    frames = load_trackid3x3(Path("tests/fixtures/synthetic/sample_tracking.txt"), video_id="sample")

    assert [frame.video_id for frame in frames] == ["sample", "sample"]
    assert [frame.frame_idx for frame in frames] == [1, 3]
    assert [player.track_id for player in frames[0].players] == [4, 7]
    assert frames[0].players[0].bbox_xyxy == (50.0, 120.0, 68.0, 158.0)


def test_load_trackid3x3_can_include_empty_frames():
    frames = load_trackid3x3(
        Path("tests/fixtures/synthetic/sample_tracking.txt"),
        video_id="sample",
        include_empty=True,
    )

    assert [frame.video_id for frame in frames] == ["sample", "sample", "sample"]
    assert [frame.frame_idx for frame in frames] == [1, 2, 3]
    assert frames[1].players == []
