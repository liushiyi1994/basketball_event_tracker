from __future__ import annotations

from src.eval.metrics import _segment_key
from src.io.schema import EventSegment


def build_review_report(*, video_id: str, predicted: list[EventSegment], truth: list[EventSegment]) -> dict[str, object]:
    predicted_by_key = {_segment_key(segment): segment for segment in predicted}
    truth_by_key = {_segment_key(segment): segment for segment in truth}

    false_positive_keys = set(predicted_by_key) - set(truth_by_key)
    false_negative_keys = set(truth_by_key) - set(predicted_by_key)

    return {
        "video_id": video_id,
        "counts": {
            "predicted": len(predicted_by_key),
            "truth": len(truth_by_key),
            "false_positive": len(false_positive_keys),
            "false_negative": len(false_negative_keys),
        },
        "false_positives": [
            segment.to_dict()
            for segment in predicted
            if _segment_key(segment) in false_positive_keys
        ],
        "false_negatives": [
            segment.to_dict()
            for segment in truth
            if _segment_key(segment) in false_negative_keys
        ],
    }
