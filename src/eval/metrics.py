from __future__ import annotations

from src.io.schema import EventSegment


def _segment_key(segment: EventSegment) -> tuple[object, ...]:
    return (
        segment.video_id,
        segment.label,
        segment.start_frame,
        segment.end_frame,
        segment.actor_track_id,
        segment.target_track_id,
    )


def compute_segment_metrics(predicted: list[EventSegment], truth: list[EventSegment]) -> dict[str, float]:
    predicted_keys = {_segment_key(segment) for segment in predicted}
    truth_keys = {_segment_key(segment) for segment in truth}

    true_positives = float(len(predicted_keys & truth_keys))
    false_positives = float(len(predicted_keys - truth_keys))
    false_negatives = float(len(truth_keys - predicted_keys))

    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives

    precision = true_positives / precision_denominator if precision_denominator else 0.0
    recall = true_positives / recall_denominator if recall_denominator else 0.0

    return {
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "precision": precision,
        "recall": recall,
    }
