from __future__ import annotations

from pathlib import Path

from src.io.jsonl import read_json
from src.io.schema import EventSegment


def load_truth_segments(path: str | Path) -> list[EventSegment]:
    payload = read_json(path)
    if not payload:
        return []
    return [
        EventSegment(
            event_id=row["event_id"],
            video_id=row["video_id"],
            label=row["label"],
            start_frame=row["start_frame"],
            peak_frame=row["peak_frame"],
            end_frame=row["end_frame"],
            actor_track_id=row["actor_track_id"],
            target_track_id=row["target_track_id"],
            confidence=row["confidence"],
            source=row["source"],
            evidence=row["evidence"],
        )
        for row in payload
    ]
