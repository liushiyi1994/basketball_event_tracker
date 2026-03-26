from src.io.schema import BallObservation, FrameTracks, PlayerTrack


def test_estimate_possession_keeps_stable_owner_across_consecutive_frames():
    from src.state.possession import estimate_possession

    frames = [
        FrameTracks(video_id="demo", frame_idx=1, players=[PlayerTrack(track_id=4, bbox_xyxy=(0.0, 0.0, 20.0, 40.0))]),
        FrameTracks(video_id="demo", frame_idx=2, players=[PlayerTrack(track_id=4, bbox_xyxy=(0.0, 0.0, 20.0, 40.0))]),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=10.0, y=12.0, conf=0.99),
        BallObservation(video_id="demo", frame_idx=2, x=11.0, y=13.0, conf=0.99),
    ]

    states = estimate_possession(
        frames,
        balls,
        control_radius_px=20.0,
        ownership_min_conf=0.5,
        ownership_max_gap_frames=1,
    )

    assert [state.ball_owner_track_id for state in states] == [4, 4]
    assert [state.state for state in states] == ["controlled", "controlled"]
    assert [state.source for state in states] == ["heuristic", "heuristic"]


def test_estimate_possession_smooths_single_frame_ownership_gap():
    from src.state.possession import estimate_possession

    frames = [
        FrameTracks(video_id="demo", frame_idx=1, players=[PlayerTrack(track_id=4, bbox_xyxy=(0.0, 0.0, 20.0, 40.0))]),
        FrameTracks(video_id="demo", frame_idx=2, players=[PlayerTrack(track_id=4, bbox_xyxy=(0.0, 0.0, 20.0, 40.0))]),
        FrameTracks(video_id="demo", frame_idx=3, players=[PlayerTrack(track_id=4, bbox_xyxy=(0.0, 0.0, 20.0, 40.0))]),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=10.0, y=12.0, conf=0.99),
        BallObservation(video_id="demo", frame_idx=2, x=200.0, y=200.0, conf=0.99),
        BallObservation(video_id="demo", frame_idx=3, x=11.0, y=11.0, conf=0.99),
    ]

    states = estimate_possession(
        frames,
        balls,
        control_radius_px=20.0,
        ownership_min_conf=0.5,
        ownership_max_gap_frames=1,
    )

    assert [state.ball_owner_track_id for state in states] == [4, 4, 4]
    assert [state.state for state in states] == ["controlled", "controlled", "controlled"]
    assert states[1].source == "heuristic_smoothed"


def test_estimate_possession_keeps_missing_middle_frame_unknown():
    from src.state.possession import estimate_possession

    frames = [
        FrameTracks(video_id="demo", frame_idx=1, players=[PlayerTrack(track_id=4, bbox_xyxy=(0.0, 0.0, 20.0, 40.0))]),
        FrameTracks(video_id="demo", frame_idx=2, players=[PlayerTrack(track_id=4, bbox_xyxy=(0.0, 0.0, 20.0, 40.0))]),
        FrameTracks(video_id="demo", frame_idx=3, players=[PlayerTrack(track_id=4, bbox_xyxy=(0.0, 0.0, 20.0, 40.0))]),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=10.0, y=12.0, conf=0.99),
        BallObservation(video_id="demo", frame_idx=2, x=None, y=None, conf=0.99),
        BallObservation(video_id="demo", frame_idx=3, x=11.0, y=11.0, conf=0.99),
    ]

    states = estimate_possession(
        frames,
        balls,
        control_radius_px=20.0,
        ownership_min_conf=0.5,
        ownership_max_gap_frames=1,
    )

    assert states[1].ball_owner_track_id is None
    assert states[1].owner_conf == 0.0
    assert states[1].state == "unknown"
    assert states[1].source == "heuristic"


def test_estimate_possession_does_not_assign_tied_nearest_owner():
    from src.state.possession import estimate_possession

    left_first = [
        FrameTracks(
            video_id="demo",
            frame_idx=1,
            players=[
                PlayerTrack(track_id=1, bbox_xyxy=(0.0, 0.0, 10.0, 10.0)),
                PlayerTrack(track_id=2, bbox_xyxy=(20.0, 0.0, 30.0, 10.0)),
            ],
        )
    ]
    right_first = [
        FrameTracks(
            video_id="demo",
            frame_idx=1,
            players=[
                PlayerTrack(track_id=2, bbox_xyxy=(20.0, 0.0, 30.0, 10.0)),
                PlayerTrack(track_id=1, bbox_xyxy=(0.0, 0.0, 10.0, 10.0)),
            ],
        )
    ]
    balls = [BallObservation(video_id="demo", frame_idx=1, x=15.0, y=2.5, conf=0.99)]

    left_states = estimate_possession(
        left_first,
        balls,
        control_radius_px=20.0,
        ownership_min_conf=0.5,
        ownership_max_gap_frames=1,
    )
    right_states = estimate_possession(
        right_first,
        balls,
        control_radius_px=20.0,
        ownership_min_conf=0.5,
        ownership_max_gap_frames=1,
    )

    assert left_states[0].ball_owner_track_id is None
    assert right_states[0].ball_owner_track_id is None
    assert left_states[0].state == "loose"
    assert right_states[0].state == "loose"


def test_estimate_possession_does_not_smooth_tied_middle_frame():
    from src.state.possession import estimate_possession

    frames = [
        FrameTracks(video_id="demo", frame_idx=1, players=[PlayerTrack(track_id=1, bbox_xyxy=(0.0, 0.0, 10.0, 10.0)), PlayerTrack(track_id=2, bbox_xyxy=(20.0, 0.0, 30.0, 10.0))]),
        FrameTracks(video_id="demo", frame_idx=2, players=[PlayerTrack(track_id=1, bbox_xyxy=(0.0, 0.0, 10.0, 10.0)), PlayerTrack(track_id=2, bbox_xyxy=(20.0, 0.0, 30.0, 10.0))]),
        FrameTracks(video_id="demo", frame_idx=3, players=[PlayerTrack(track_id=1, bbox_xyxy=(0.0, 0.0, 10.0, 10.0)), PlayerTrack(track_id=2, bbox_xyxy=(20.0, 0.0, 30.0, 10.0))]),
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=5.0, y=2.5, conf=0.99),
        BallObservation(video_id="demo", frame_idx=2, x=15.0, y=2.5, conf=0.99),
        BallObservation(video_id="demo", frame_idx=3, x=5.0, y=2.5, conf=0.99),
    ]

    states = estimate_possession(
        frames,
        balls,
        control_radius_px=20.0,
        ownership_min_conf=0.5,
        ownership_max_gap_frames=1,
    )

    assert [state.ball_owner_track_id for state in states] == [1, None, 1]
    assert [state.state for state in states] == ["controlled", "loose", "controlled"]
    assert states[1].source == "heuristic"
