from __future__ import annotations

from src.io.schema import EventCandidate


def _sort_key(candidate: EventCandidate) -> tuple[str, int, int, int]:
    return (
        candidate.label,
        candidate.actor_track_id if candidate.actor_track_id is not None else -1,
        candidate.target_track_id if candidate.target_track_id is not None else -1,
        candidate.start_frame,
    )


def _same_identity(left: EventCandidate, right: EventCandidate) -> bool:
    return (
        left.video_id == right.video_id
        and left.label == right.label
        and left.actor_track_id == right.actor_track_id
        and left.target_track_id == right.target_track_id
    )


def merge_event_candidates(candidates: list[EventCandidate], *, gap_frames: int) -> list[EventCandidate]:
    if not candidates:
        return []

    ordered = sorted(candidates, key=_sort_key)
    merged: list[EventCandidate] = [ordered[0]]

    for candidate in ordered[1:]:
        previous = merged[-1]
        if not _same_identity(previous, candidate):
            merged.append(candidate)
            continue
        if candidate.start_frame - previous.end_frame > gap_frames:
            merged.append(candidate)
            continue

        merged[-1] = EventCandidate(
            video_id=previous.video_id,
            label=previous.label,
            start_frame=min(previous.start_frame, candidate.start_frame),
            peak_frame=candidate.peak_frame if candidate.confidence >= previous.confidence else previous.peak_frame,
            end_frame=max(previous.end_frame, candidate.end_frame),
            actor_track_id=previous.actor_track_id,
            target_track_id=previous.target_track_id,
            confidence=max(previous.confidence, candidate.confidence),
            evidence=sorted(set(previous.evidence) | set(candidate.evidence)),
            source=previous.source,
        )

    return merged
