from src.events.pass_rule import detect_passes
from src.events.shot import detect_shot_attempts
from src.io.schema import BallObservation, EventCandidate, HoopObservation, PossessionState


def test_detect_shot_attempts_classifies_hoop_aligned_upward_release():
    possessions = [
        PossessionState(
            video_id="demo",
            frame_idx=1,
            ball_owner_track_id=4,
            owner_conf=0.9,
            state="controlled",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=2,
            ball_owner_track_id=None,
            owner_conf=0.3,
            state="loose",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=3,
            ball_owner_track_id=None,
            owner_conf=0.2,
            state="loose",
            source="stub",
        ),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60, y=150, conf=0.95, vx=0, vy=-5, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=62, y=138, conf=0.95, vx=0, vy=-6, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=64, y=126, conf=0.95, vx=0, vy=-6, source="stub"),
    ]
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50, 100, 70, 110),
            conf=0.99,
            source="stub",
        )
        for frame_idx in (1, 2, 3)
    ]

    shots = detect_shot_attempts(
        "demo",
        balls,
        possessions,
        hoops,
        shot_upward_velocity_threshold=-2.0,
        shot_hoop_alignment_px=20.0,
        shot_max_duration_frames=12,
    )

    assert len(shots) == 1
    assert shots[0].actor_track_id == 4
    assert shots[0].label == "shot_attempt"


def test_detect_shot_attempts_rejects_controlled_to_unknown_transition():
    possessions = [
        PossessionState(
            video_id="demo",
            frame_idx=1,
            ball_owner_track_id=4,
            owner_conf=0.9,
            state="controlled",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=2,
            ball_owner_track_id=None,
            owner_conf=0.3,
            state="unknown",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=3,
            ball_owner_track_id=None,
            owner_conf=0.2,
            state="loose",
            source="stub",
        ),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60, y=150, conf=0.95, vx=0, vy=-5, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=62, y=138, conf=0.95, vx=0, vy=-6, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=64, y=126, conf=0.95, vx=0, vy=-6, source="stub"),
    ]
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50, 100, 70, 110),
            conf=0.99,
            source="stub",
        )
        for frame_idx in (1, 2, 3)
    ]

    assert (
        detect_shot_attempts(
            "demo",
            balls,
            possessions,
            hoops,
            shot_upward_velocity_threshold=-2.0,
            shot_hoop_alignment_px=20.0,
            shot_max_duration_frames=12,
        )
        == []
    )


def test_detect_shot_attempts_caps_end_frame_by_available_frame_range():
    possessions = [
        PossessionState(
            video_id="demo",
            frame_idx=1,
            ball_owner_track_id=4,
            owner_conf=0.9,
            state="controlled",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=2,
            ball_owner_track_id=None,
            owner_conf=0.3,
            state="loose",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=3,
            ball_owner_track_id=None,
            owner_conf=0.2,
            state="loose",
            source="stub",
        ),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60, y=150, conf=0.95, vx=0, vy=-5, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=64, y=126, conf=0.95, vx=0, vy=-6, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=62, y=138, conf=0.95, vx=0, vy=-6, source="stub"),
    ]
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50, 100, 70, 110),
            conf=0.99,
            source="stub",
        )
        for frame_idx in (1, 2, 3)
    ]

    shots = detect_shot_attempts(
        "demo",
        balls,
        possessions,
        hoops,
        shot_upward_velocity_threshold=-2.0,
        shot_hoop_alignment_px=20.0,
        shot_max_duration_frames=12,
    )

    assert len(shots) == 1
    assert shots[0].end_frame == 3


def test_detect_passes_requires_owner_change_and_non_shot_flight():
    possessions = [
        PossessionState(
            video_id="demo",
            frame_idx=1,
            ball_owner_track_id=4,
            owner_conf=0.9,
            state="controlled",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=2,
            ball_owner_track_id=None,
            owner_conf=0.3,
            state="loose",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=3,
            ball_owner_track_id=8,
            owner_conf=0.9,
            state="controlled",
            source="stub",
        ),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=40, y=120, conf=0.95, vx=6.0, vy=0.0, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=46, y=120, conf=0.95, vx=6.0, vy=0.0, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=52, y=120, conf=0.95, vx=6.0, vy=0.0, source="stub"),
    ]

    passes = detect_passes(
        "demo",
        balls,
        possessions,
        shot_attempts=[],
        pass_min_flight_frames=1,
        pass_max_flight_frames=6,
    )

    assert len(passes) == 1
    assert passes[0].actor_track_id == 4
    assert passes[0].target_track_id == 8


def test_detect_passes_rejects_unknown_gap_between_controlled_states():
    possessions = [
        PossessionState(
            video_id="demo",
            frame_idx=1,
            ball_owner_track_id=4,
            owner_conf=0.9,
            state="controlled",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=2,
            ball_owner_track_id=None,
            owner_conf=0.3,
            state="unknown",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=3,
            ball_owner_track_id=8,
            owner_conf=0.9,
            state="controlled",
            source="stub",
        ),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=40, y=120, conf=0.95, vx=6.0, vy=0.0, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=46, y=120, conf=0.95, vx=6.0, vy=0.0, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=52, y=120, conf=0.95, vx=6.0, vy=0.0, source="stub"),
    ]

    assert (
        detect_passes(
            "demo",
            balls,
            possessions,
            shot_attempts=[],
            pass_min_flight_frames=1,
            pass_max_flight_frames=6,
        )
        == []
    )


def test_detect_passes_suppresses_events_starting_inside_shot_window():
    possessions = [
        PossessionState(
            video_id="demo",
            frame_idx=1,
            ball_owner_track_id=4,
            owner_conf=0.9,
            state="controlled",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=2,
            ball_owner_track_id=None,
            owner_conf=0.3,
            state="loose",
            source="stub",
        ),
        PossessionState(
            video_id="demo",
            frame_idx=3,
            ball_owner_track_id=8,
            owner_conf=0.9,
            state="controlled",
            source="stub",
        ),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=40, y=120, conf=0.95, vx=6.0, vy=0.0, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=46, y=120, conf=0.95, vx=6.0, vy=0.0, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=52, y=120, conf=0.95, vx=6.0, vy=0.0, source="stub"),
    ]
    shot_attempts = [
        EventCandidate(
            video_id="demo",
            label="shot_attempt",
            start_frame=1,
            peak_frame=1,
            end_frame=2,
            actor_track_id=4,
            target_track_id=None,
            confidence=0.85,
            evidence=["owner_release"],
            source="shot_rule_v1",
        )
    ]

    assert (
        detect_passes(
            "demo",
            balls,
            possessions,
            shot_attempts=shot_attempts,
            pass_min_flight_frames=1,
            pass_max_flight_frames=6,
        )
        == []
    )
