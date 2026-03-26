from src.eval.metrics import compute_segment_metrics
from src.eval.review_report import build_review_report
from src.io.schema import EventSegment


def _segment(
    *,
    event_id: str,
    video_id: str,
    label: str,
    start_frame: int,
    peak_frame: int,
    end_frame: int,
    actor_track_id: int | None,
    target_track_id: int | None = None,
) -> EventSegment:
    return EventSegment(
        event_id=event_id,
        video_id=video_id,
        label=label,
        start_frame=start_frame,
        peak_frame=peak_frame,
        end_frame=end_frame,
        actor_track_id=actor_track_id,
        target_track_id=target_track_id,
        confidence=1.0,
        source="unit_test",
        evidence=[],
    )


def test_compute_segment_metrics_counts_true_false_positive_and_negative():
    truth = [
        _segment(
            event_id="truth_pass",
            video_id="demo",
            label="pass",
            start_frame=1,
            peak_frame=2,
            end_frame=3,
            actor_track_id=4,
            target_track_id=8,
        ),
        _segment(
            event_id="truth_rebound",
            video_id="demo",
            label="rebound",
            start_frame=5,
            peak_frame=5,
            end_frame=5,
            actor_track_id=8,
        ),
    ]
    predicted = [
        _segment(
            event_id="pred_pass",
            video_id="demo",
            label="pass",
            start_frame=1,
            peak_frame=2,
            end_frame=3,
            actor_track_id=4,
            target_track_id=8,
        ),
        _segment(
            event_id="pred_shot",
            video_id="demo",
            label="shot_attempt",
            start_frame=7,
            peak_frame=7,
            end_frame=8,
            actor_track_id=4,
        ),
    ]

    metrics = compute_segment_metrics(predicted, truth)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5


def test_build_review_report_summarizes_error_buckets():
    truth = [
        _segment(
            event_id="truth_pass",
            video_id="demo",
            label="pass",
            start_frame=1,
            peak_frame=2,
            end_frame=3,
            actor_track_id=4,
            target_track_id=8,
        )
    ]
    predicted = [
        _segment(
            event_id="pred_shot",
            video_id="demo",
            label="shot_attempt",
            start_frame=7,
            peak_frame=7,
            end_frame=8,
            actor_track_id=4,
        )
    ]

    report = build_review_report(video_id="demo", predicted=predicted, truth=truth)

    assert report["video_id"] == "demo"
    assert report["counts"]["predicted"] == 1
    assert report["counts"]["truth"] == 1
    assert report["false_positives"][0]["label"] == "shot_attempt"
    assert report["false_negatives"][0]["label"] == "pass"
