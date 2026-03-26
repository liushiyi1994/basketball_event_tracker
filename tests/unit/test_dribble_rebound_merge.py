from src.events.dribble_rule import detect_dribbles
from src.events.merge import merge_event_candidates
from src.events.rebound_rule import detect_rebounds
from src.export.writer import build_event_frames
from src.io.schema import BallObservation, EventCandidate, HoopObservation, PossessionState


def test_detect_dribble_requires_same_owner_and_vertical_oscillation():
    possessions = [
        PossessionState(video_id="demo", frame_idx=1, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
        PossessionState(video_id="demo", frame_idx=2, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
        PossessionState(video_id="demo", frame_idx=3, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=40.0, y=30.0, conf=0.95, vy=4.0),
        BallObservation(video_id="demo", frame_idx=2, x=40.0, y=60.0, conf=0.95, vy=-5.0),
        BallObservation(video_id="demo", frame_idx=3, x=40.0, y=28.0, conf=0.95, vy=4.0),
    ]

    dribbles = detect_dribbles(
        "demo",
        balls,
        possessions,
        blocked_events=[],
        dribble_min_vertical_range_px=24.0,
        dribble_min_direction_changes=2,
    )

    assert len(dribbles) == 1
    assert dribbles[0].label == "dribble"
    assert dribbles[0].actor_track_id == 4


def test_detect_dribble_finds_window_before_later_owner_change():
    possessions = [
        PossessionState(video_id="demo", frame_idx=1, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
        PossessionState(video_id="demo", frame_idx=2, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
        PossessionState(video_id="demo", frame_idx=3, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
        PossessionState(video_id="demo", frame_idx=4, ball_owner_track_id=9, owner_conf=0.9, state="controlled"),
        PossessionState(video_id="demo", frame_idx=5, ball_owner_track_id=9, owner_conf=0.9, state="controlled"),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=40.0, y=30.0, conf=0.95, vy=4.0),
        BallObservation(video_id="demo", frame_idx=2, x=40.0, y=60.0, conf=0.95, vy=-5.0),
        BallObservation(video_id="demo", frame_idx=3, x=40.0, y=28.0, conf=0.95, vy=4.0),
        BallObservation(video_id="demo", frame_idx=4, x=40.0, y=90.0, conf=0.95, vy=1.0),
        BallObservation(video_id="demo", frame_idx=5, x=40.0, y=91.0, conf=0.95, vy=1.0),
    ]

    dribbles = detect_dribbles(
        "demo",
        balls,
        possessions,
        blocked_events=[],
        dribble_min_vertical_range_px=24.0,
        dribble_min_direction_changes=2,
    )

    assert len(dribbles) == 1
    assert dribbles[0].actor_track_id == 4
    assert dribbles[0].start_frame == 1
    assert dribbles[0].end_frame == 3


def test_detect_dribble_suppresses_overlap_with_blocked_event():
    possessions = [
        PossessionState(video_id="demo", frame_idx=1, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
        PossessionState(video_id="demo", frame_idx=2, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
        PossessionState(video_id="demo", frame_idx=3, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=40.0, y=30.0, conf=0.95, vy=4.0),
        BallObservation(video_id="demo", frame_idx=2, x=40.0, y=60.0, conf=0.95, vy=-5.0),
        BallObservation(video_id="demo", frame_idx=3, x=40.0, y=28.0, conf=0.95, vy=4.0),
    ]
    blocked_events = [
        EventCandidate(
            video_id="demo",
            label="pass",
            start_frame=2,
            peak_frame=2,
            end_frame=2,
            actor_track_id=4,
            target_track_id=8,
            confidence=0.8,
            evidence=["owner_release"],
            source="pass_rule_v1",
        )
    ]

    dribbles = detect_dribbles(
        "demo",
        balls,
        possessions,
        blocked_events=blocked_events,
        dribble_min_vertical_range_px=24.0,
        dribble_min_direction_changes=2,
    )

    assert dribbles == []


def test_detect_rebound_requires_recent_missed_shot_and_new_control():
    shots = [
        EventCandidate(
            video_id="demo",
            label="shot_attempt",
            start_frame=1,
            peak_frame=2,
            end_frame=4,
            actor_track_id=4,
            target_track_id=None,
            confidence=0.85,
            evidence=["owner_release"],
            source="shot_rule_v1",
        )
    ]
    possessions = [
        PossessionState(video_id="demo", frame_idx=4, ball_owner_track_id=None, owner_conf=0.2, state="loose"),
        PossessionState(video_id="demo", frame_idx=5, ball_owner_track_id=8, owner_conf=0.9, state="controlled"),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=4, x=58.0, y=120.0, conf=0.95, vy=4.0),
        BallObservation(video_id="demo", frame_idx=5, x=61.0, y=128.0, conf=0.95, vy=5.0),
    ]
    hoops = [
        HoopObservation(video_id="demo", frame_idx=4, bbox_xyxy=(50.0, 100.0, 70.0, 110.0), conf=0.99),
        HoopObservation(video_id="demo", frame_idx=5, bbox_xyxy=(50.0, 100.0, 70.0, 110.0), conf=0.99),
    ]

    rebounds = detect_rebounds(
        "demo",
        balls,
        possessions,
        shots,
        made_baskets=[],
        hoops=hoops,
        rebound_lookback_frames=10,
        rebound_near_hoop_px=30.0,
    )

    assert len(rebounds) == 1
    assert rebounds[0].label == "rebound"
    assert rebounds[0].actor_track_id == 8


def test_detect_rebound_can_match_earlier_shot_in_multi_shot_clip():
    shots = [
        EventCandidate(
            video_id="demo",
            label="shot_attempt",
            start_frame=1,
            peak_frame=2,
            end_frame=4,
            actor_track_id=4,
            target_track_id=None,
            confidence=0.85,
            evidence=["owner_release"],
            source="shot_rule_v1",
        ),
        EventCandidate(
            video_id="demo",
            label="shot_attempt",
            start_frame=9,
            peak_frame=10,
            end_frame=12,
            actor_track_id=4,
            target_track_id=None,
            confidence=0.85,
            evidence=["owner_release"],
            source="shot_rule_v1",
        ),
    ]
    possessions = [
        PossessionState(video_id="demo", frame_idx=5, ball_owner_track_id=8, owner_conf=0.9, state="controlled"),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=5, x=61.0, y=128.0, conf=0.95, vy=5.0),
    ]
    hoops = [
        HoopObservation(video_id="demo", frame_idx=5, bbox_xyxy=(50.0, 100.0, 70.0, 110.0), conf=0.99),
    ]

    rebounds = detect_rebounds(
        "demo",
        balls,
        possessions,
        shots,
        made_baskets=[],
        hoops=hoops,
        rebound_lookback_frames=10,
        rebound_near_hoop_px=30.0,
    )

    assert len(rebounds) == 1
    assert rebounds[0].start_frame == 4
    assert rebounds[0].peak_frame == 5
    assert rebounds[0].actor_track_id == 8


def test_detect_rebound_ignores_unrelated_made_basket_elsewhere_in_video():
    shots = [
        EventCandidate(
            video_id="demo",
            label="shot_attempt",
            start_frame=1,
            peak_frame=2,
            end_frame=4,
            actor_track_id=4,
            target_track_id=None,
            confidence=0.85,
            evidence=["owner_release"],
            source="shot_rule_v1",
        )
    ]
    made_baskets = [
        EventCandidate(
            video_id="demo",
            label="made_basket",
            start_frame=20,
            peak_frame=21,
            end_frame=22,
            actor_track_id=None,
            target_track_id=None,
            confidence=0.95,
            evidence=["ball_below_hoop"],
            source="scoring_fsm_v1",
        )
    ]
    possessions = [
        PossessionState(video_id="demo", frame_idx=4, ball_owner_track_id=None, owner_conf=0.2, state="loose"),
        PossessionState(video_id="demo", frame_idx=5, ball_owner_track_id=8, owner_conf=0.9, state="controlled"),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=4, x=58.0, y=120.0, conf=0.95, vy=4.0),
        BallObservation(video_id="demo", frame_idx=5, x=61.0, y=128.0, conf=0.95, vy=5.0),
    ]
    hoops = [
        HoopObservation(video_id="demo", frame_idx=4, bbox_xyxy=(50.0, 100.0, 70.0, 110.0), conf=0.99),
        HoopObservation(video_id="demo", frame_idx=5, bbox_xyxy=(50.0, 100.0, 70.0, 110.0), conf=0.99),
    ]

    rebounds = detect_rebounds(
        "demo",
        balls,
        possessions,
        shots,
        made_baskets=made_baskets,
        hoops=hoops,
        rebound_lookback_frames=10,
        rebound_near_hoop_px=30.0,
    )

    assert len(rebounds) == 1
    assert rebounds[0].actor_track_id == 8


def test_detect_rebound_requires_transition_after_shot_end_not_same_owner_continuation():
    shots = [
        EventCandidate(
            video_id="demo",
            label="shot_attempt",
            start_frame=1,
            peak_frame=2,
            end_frame=3,
            actor_track_id=4,
            target_track_id=None,
            confidence=0.85,
            evidence=["owner_release"],
            source="shot_rule_v1",
        )
    ]
    possessions = [
        PossessionState(video_id="demo", frame_idx=3, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
        PossessionState(video_id="demo", frame_idx=4, ball_owner_track_id=4, owner_conf=0.9, state="controlled"),
    ]
    balls = [BallObservation(video_id="demo", frame_idx=4, x=61.0, y=128.0, conf=0.95, vy=5.0)]
    hoops = [HoopObservation(video_id="demo", frame_idx=4, bbox_xyxy=(50.0, 100.0, 70.0, 110.0), conf=0.99)]

    assert (
        detect_rebounds(
            "demo",
            balls,
            possessions,
            shots,
            made_baskets=[],
            hoops=hoops,
            rebound_lookback_frames=10,
            rebound_near_hoop_px=30.0,
        )
        == []
    )


def test_merge_and_frame_projection_fill_no_action():
    candidates = [
        EventCandidate(
            video_id="demo",
            label="pass",
            start_frame=1,
            peak_frame=1,
            end_frame=2,
            actor_track_id=4,
            target_track_id=8,
            confidence=0.70,
            evidence=["owner_release"],
            source="pass_rule_v1",
        ),
        EventCandidate(
            video_id="demo",
            label="pass",
            start_frame=4,
            peak_frame=4,
            end_frame=5,
            actor_track_id=4,
            target_track_id=8,
            confidence=0.80,
            evidence=["new_owner_control"],
            source="pass_rule_v1",
        ),
    ]

    merged = merge_event_candidates(candidates, gap_frames=2)
    assert len(merged) == 1
    assert merged[0].start_frame == 1
    assert merged[0].end_frame == 5

    frames = build_event_frames("demo", [1, 2, 3, 4, 5, 6], merged, [])
    assert frames[0].events["pass"] == 1
    assert frames[2].events["pass"] == 1
    assert frames[2].events["no_action"] == 0
    assert frames[-1].events["no_action"] == 1


def test_build_event_frames_ignores_candidates_from_other_video():
    event_candidates = [
        EventCandidate(
            video_id="other",
            label="pass",
            start_frame=1,
            peak_frame=1,
            end_frame=2,
            actor_track_id=4,
            target_track_id=8,
            confidence=0.70,
            evidence=["owner_release"],
            source="pass_rule_v1",
        )
    ]
    aux_candidates = [
        EventCandidate(
            video_id="other",
            label="made_basket",
            start_frame=1,
            peak_frame=1,
            end_frame=2,
            actor_track_id=None,
            target_track_id=None,
            confidence=0.95,
            evidence=["ball_below_hoop"],
            source="scoring_fsm_v1",
        )
    ]

    frames = build_event_frames("demo", [1, 2], event_candidates, aux_candidates)

    assert frames[0].events["pass"] == 0
    assert frames[0].events["no_action"] == 1
    assert frames[0].aux["made_basket"] == 0
