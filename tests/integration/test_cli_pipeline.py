from pathlib import Path

from src.cli.derive_events import main
from src.io.jsonl import read_json, read_jsonl


FIXTURE_VIDEO = Path("tests/fixtures/synthetic/video_stub.mp4")
FIXTURE_TRACKING = Path("tests/fixtures/synthetic/sample_tracking.txt")
FIXTURE_CONFIG = Path("configs/default.yaml")


def _run_cli(output_dir: Path) -> int:
    return main(
        [
            "--video",
            str(FIXTURE_VIDEO),
            "--tracking",
            str(FIXTURE_TRACKING),
            "--output",
            str(output_dir),
            "--config",
            str(FIXTURE_CONFIG),
        ]
    )


def test_cli_writes_all_expected_artifacts(tmp_path):
    output_dir = tmp_path / "run"

    exit_code = _run_cli(output_dir)

    assert exit_code == 0
    ball_tracks_path = output_dir / "ball_tracks.jsonl"
    assert ball_tracks_path.exists()
    assert read_jsonl(ball_tracks_path) == []
    assert read_jsonl(output_dir / "possession.jsonl") == [
        {
            "video_id": "video_stub",
            "frame_idx": 1,
            "ball_owner_track_id": None,
            "owner_conf": 0.0,
            "state": "unknown",
            "source": "heuristic",
        },
        {
            "video_id": "video_stub",
            "frame_idx": 2,
            "ball_owner_track_id": None,
            "owner_conf": 0.0,
            "state": "unknown",
            "source": "heuristic",
        },
        {
            "video_id": "video_stub",
            "frame_idx": 3,
            "ball_owner_track_id": None,
            "owner_conf": 0.0,
            "state": "unknown",
            "source": "heuristic",
        },
    ]
    assert read_jsonl(output_dir / "events_frame.jsonl") == [
        {
            "video_id": "video_stub",
            "frame_idx": 1,
            "events": {
                "shot_attempt": 0,
                "pass": 0,
                "dribble": 0,
                "rebound": 0,
                "free_throw": 0,
                "deflection": 0,
                "block": 0,
                "steal": 0,
                "no_action": 1,
            },
            "aux": {
                "made_basket": 0,
                "shot_missed": 0,
                "possession_change": 0,
            },
            "actor_track_id": None,
            "target_track_id": None,
            "confidence": 0.0,
            "evidence": [],
            "source": "",
        },
        {
            "video_id": "video_stub",
            "frame_idx": 2,
            "events": {
                "shot_attempt": 0,
                "pass": 0,
                "dribble": 0,
                "rebound": 0,
                "free_throw": 0,
                "deflection": 0,
                "block": 0,
                "steal": 0,
                "no_action": 1,
            },
            "aux": {
                "made_basket": 0,
                "shot_missed": 0,
                "possession_change": 0,
            },
            "actor_track_id": None,
            "target_track_id": None,
            "confidence": 0.0,
            "evidence": [],
            "source": "",
        },
        {
            "video_id": "video_stub",
            "frame_idx": 3,
            "events": {
                "shot_attempt": 0,
                "pass": 0,
                "dribble": 0,
                "rebound": 0,
                "free_throw": 0,
                "deflection": 0,
                "block": 0,
                "steal": 0,
                "no_action": 1,
            },
            "aux": {
                "made_basket": 0,
                "shot_missed": 0,
                "possession_change": 0,
            },
            "actor_track_id": None,
            "target_track_id": None,
            "confidence": 0.0,
            "evidence": [],
            "source": "",
        },
    ]
    assert read_json(output_dir / "events_segments.json") == []
    metadata = read_json(output_dir / "run_metadata.json")
    assert metadata["video_id"] == "video_stub"
    assert Path(metadata["config_path"]).as_posix() == "configs/default.yaml"
    assert metadata["backend_names"] == {
        "ball": "stub_ball",
        "hoop": "stub_hoop",
        "court": "stub_court",
        "pose": "null_pose",
    }
    assert metadata["frame_count_from_tracking"] == 3


def test_exported_actor_ids_reference_known_tracking_ids(tmp_path):
    output_dir = tmp_path / "run"

    assert _run_cli(output_dir) == 0

    frame_rows = read_jsonl(output_dir / "events_frame.jsonl")
    segment_rows = read_json(output_dir / "events_segments.json")
    known_ids = {4, 7}

    for row in frame_rows:
        actor_id = row.get("actor_track_id")
        target_id = row.get("target_track_id")
        if actor_id is not None:
            assert actor_id in known_ids
        if target_id is not None:
            assert target_id in known_ids

    for row in segment_rows:
        actor_id = row.get("actor_track_id")
        target_id = row.get("target_track_id")
        if actor_id is not None:
            assert actor_id in known_ids
        if target_id is not None:
            assert target_id in known_ids


def test_cli_is_deterministic_for_same_fixture(tmp_path):
    first_output = tmp_path / "first"
    second_output = tmp_path / "second"

    assert _run_cli(first_output) == 0
    assert _run_cli(second_output) == 0

    first_frame_text = (first_output / "events_frame.jsonl").read_text(encoding="utf-8")
    second_frame_text = (second_output / "events_frame.jsonl").read_text(encoding="utf-8")
    first_segment_text = (first_output / "events_segments.json").read_text(encoding="utf-8")
    second_segment_text = (second_output / "events_segments.json").read_text(encoding="utf-8")

    assert first_frame_text == second_frame_text
    assert first_segment_text == second_segment_text
