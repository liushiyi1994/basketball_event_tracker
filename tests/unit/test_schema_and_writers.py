from src.export.writer import (
    write_ball_tracks,
    write_event_frames,
    write_event_segments,
    write_possession_states,
    write_run_metadata,
)
from src.io.jsonl import read_json, read_jsonl
from src.io.schema import (
    AUX_LABELS,
    EVENT_LABELS,
    BallObservation,
    EventFrame,
    EventSegment,
    FrameTracks,
    HoopObservation,
    PlayerTrack,
    PossessionState,
    empty_aux_labels,
    empty_event_labels,
)


def test_schema_serialization_and_writer_round_trip(tmp_path):
    frame = FrameTracks(
        video_id="demo",
        frame_idx=5,
        players=[PlayerTrack(track_id=4, bbox_xyxy=(10.0, 20.0, 30.0, 60.0), team_id=1)],
    )
    hoop = HoopObservation(video_id="demo", frame_idx=5, bbox_xyxy=(100.0, 50.0, 110.0, 80.0), conf=0.77)
    ball = BallObservation(video_id="demo", frame_idx=5, x=14.0, y=28.0, conf=0.95, vx=1.5, vy=-3.0, source="stub")
    possession = PossessionState(
        video_id="demo",
        frame_idx=5,
        ball_owner_track_id=4,
        owner_conf=0.82,
        state="controlled",
        source="heuristic",
    )
    events = empty_event_labels()
    events["shot_attempt"] = 1
    aux = empty_aux_labels()
    event_frame = EventFrame(
        video_id="demo",
        frame_idx=5,
        events=events,
        aux=aux,
        actor_track_id=4,
        target_track_id=None,
        confidence=0.88,
        evidence=["owner_release", "upward_velocity"],
        source="rules_v1",
    )
    segment = EventSegment(
        event_id="demo_shot_0001",
        video_id="demo",
        label="shot_attempt",
        start_frame=5,
        peak_frame=5,
        end_frame=8,
        actor_track_id=4,
        target_track_id=None,
        confidence=0.88,
        source="rules_v1",
        evidence=["owner_release"],
    )

    output_dir = tmp_path / "out"
    write_ball_tracks(output_dir, [ball])
    write_possession_states(output_dir, [possession])
    write_event_frames(output_dir, [event_frame])
    write_event_segments(output_dir, [segment])
    write_run_metadata(output_dir, {"video_id": "demo", "backend_names": {"ball": "stub_ball"}})

    ball_rows = read_jsonl(output_dir / "ball_tracks.jsonl")
    possession_rows = read_jsonl(output_dir / "possession.jsonl")
    frame_rows = read_jsonl(output_dir / "events_frame.jsonl")
    segment_rows = read_json(output_dir / "events_segments.json")
    metadata = read_json(output_dir / "run_metadata.json")

    assert frame.players[0].track_id == 4
    assert hoop.to_dict()["bbox_xyxy"] == [100.0, 50.0, 110.0, 80.0]
    assert ball_rows[0]["source"] == "stub"
    assert possession_rows[0]["state"] == "controlled"
    assert frame_rows[0]["events"]["shot_attempt"] == 1
    assert frame_rows[0]["events"]["free_throw"] == 0
    assert list(frame_rows[0]["events"]) == list(EVENT_LABELS)
    assert list(frame_rows[0]["aux"]) == list(AUX_LABELS)
    assert segment_rows[0]["label"] == "shot_attempt"
    assert metadata["video_id"] == "demo"


def test_json_writers_are_order_independent_for_equivalent_payloads(tmp_path):
    from src.io.jsonl import write_json, write_jsonl

    first_jsonl = tmp_path / "first.jsonl"
    second_jsonl = tmp_path / "second.jsonl"
    first_json = tmp_path / "first.json"
    second_json = tmp_path / "second.json"

    row_a = {"b": 2, "a": 1}
    row_b = {"a": 1, "b": 2}
    payload_a = {"b": 2, "a": 1}
    payload_b = {"a": 1, "b": 2}

    write_jsonl(first_jsonl, [row_a])
    write_jsonl(second_jsonl, [row_b])
    write_json(first_json, payload_a)
    write_json(second_json, payload_b)

    assert first_jsonl.read_text(encoding="utf-8") == second_jsonl.read_text(encoding="utf-8")
    assert first_json.read_text(encoding="utf-8") == second_json.read_text(encoding="utf-8")
