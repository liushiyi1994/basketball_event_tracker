from src.events.scoring_fsm import ScoringFSMConfig, detect_made_baskets
from src.io.schema import BallObservation, HoopObservation


def test_scoring_fsm_detects_valid_made_sequence():
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50.0, 100.0, 70.0, 110.0),
            conf=0.99,
            source="stub",
        )
        for frame_idx in range(1, 6)
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60.0, y=82.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=60.0, y=92.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=60.0, y=104.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=4, x=60.0, y=118.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=5, x=60.0, y=130.0, conf=0.95, source="stub"),
    ]

    segments = detect_made_baskets("demo", balls, hoops, ScoringFSMConfig(below_margin_px=8.0))

    assert len(segments) == 1
    assert segments[0].label == "made_basket"
    assert segments[0].start_frame == 1
    assert segments[0].peak_frame == 3
    assert segments[0].end_frame == 4


def test_scoring_fsm_honors_below_margin_before_made():
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50.0, 100.0, 70.0, 110.0),
            conf=0.99,
            source="stub",
        )
        for frame_idx in range(1, 6)
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60.0, y=82.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=60.0, y=92.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=60.0, y=104.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=4, x=60.0, y=118.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=5, x=60.0, y=130.0, conf=0.95, source="stub"),
    ]

    segments = detect_made_baskets("demo", balls, hoops, ScoringFSMConfig())

    assert len(segments) == 1
    assert segments[0].label == "made_basket"
    assert segments[0].start_frame == 1
    assert segments[0].peak_frame == 3
    assert segments[0].end_frame == 5


def test_scoring_fsm_rejects_near_hoop_false_positive():
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50.0, 100.0, 70.0, 110.0),
            conf=0.99,
            source="stub",
        )
        for frame_idx in range(1, 4)
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60.0, y=104.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=62.0, y=107.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=63.0, y=109.0, conf=0.95, source="stub"),
    ]

    assert detect_made_baskets("demo", balls, hoops, ScoringFSMConfig()) == []


def test_scoring_fsm_resets_when_sequence_is_interrupted():
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50.0, 100.0, 70.0, 110.0),
            conf=0.99,
            source="stub",
        )
        for frame_idx in (1, 2, 4, 5)
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60.0, y=82.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=60.0, y=104.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=60.0, y=118.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=4, x=60.0, y=130.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=5, x=60.0, y=145.0, conf=0.95, source="stub"),
    ]

    assert detect_made_baskets("demo", balls, hoops, ScoringFSMConfig()) == []


def test_scoring_fsm_resets_on_on_axis_reversal():
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50.0, 100.0, 70.0, 110.0),
            conf=0.99,
            source="stub",
        )
        for frame_idx in range(1, 6)
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60.0, y=82.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=60.0, y=104.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=60.0, y=96.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=4, x=60.0, y=118.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=5, x=60.0, y=130.0, conf=0.95, source="stub"),
    ]

    assert detect_made_baskets("demo", balls, hoops, ScoringFSMConfig()) == []


def test_scoring_fsm_resets_on_missing_ball_coordinates():
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50.0, 100.0, 70.0, 110.0),
            conf=0.99,
            source="stub",
        )
        for frame_idx in range(1, 6)
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60.0, y=82.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=60.0, y=104.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=60.0, y=None, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=4, x=60.0, y=118.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=5, x=60.0, y=130.0, conf=0.95, source="stub"),
    ]

    assert detect_made_baskets("demo", balls, hoops, ScoringFSMConfig()) == []


def test_scoring_fsm_resets_on_low_confidence_ball():
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50.0, 100.0, 70.0, 110.0),
            conf=0.99,
            source="stub",
        )
        for frame_idx in range(1, 6)
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60.0, y=82.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=60.0, y=104.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=60.0, y=118.0, conf=0.10, source="stub"),
        BallObservation(video_id="demo", frame_idx=4, x=60.0, y=118.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=5, x=60.0, y=130.0, conf=0.95, source="stub"),
    ]

    assert detect_made_baskets("demo", balls, hoops, ScoringFSMConfig()) == []


def test_scoring_fsm_resets_on_off_axis_exit():
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50.0, 100.0, 70.0, 110.0),
            conf=0.99,
            source="stub",
        )
        for frame_idx in range(1, 6)
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60.0, y=82.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=60.0, y=104.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=90.0, y=118.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=4, x=60.0, y=118.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=5, x=60.0, y=130.0, conf=0.95, source="stub"),
    ]

    assert detect_made_baskets("demo", balls, hoops, ScoringFSMConfig()) == []


def test_scoring_fsm_resets_when_below_hoop_reverses_to_rim_boundary():
    hoops = [
        HoopObservation(
            video_id="demo",
            frame_idx=frame_idx,
            bbox_xyxy=(50.0, 100.0, 70.0, 110.0),
            conf=0.99,
            source="stub",
        )
        for frame_idx in range(1, 6)
    ]
    balls = [
        BallObservation(video_id="demo", frame_idx=1, x=60.0, y=82.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=2, x=60.0, y=104.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=3, x=60.0, y=118.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=4, x=60.0, y=110.0, conf=0.95, source="stub"),
        BallObservation(video_id="demo", frame_idx=5, x=60.0, y=130.0, conf=0.95, source="stub"),
    ]

    assert detect_made_baskets("demo", balls, hoops, ScoringFSMConfig()) == []
