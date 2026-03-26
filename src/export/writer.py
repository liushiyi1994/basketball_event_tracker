from __future__ import annotations

from pathlib import Path

from src.io.jsonl import write_json, write_jsonl
from src.io.schema import (
    AUX_LABELS,
    BallObservation,
    EventCandidate,
    EventFrame,
    EventSegment,
    HoopObservation,
    PossessionState,
    empty_aux_labels,
    empty_event_labels,
)


def ensure_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_ball_tracks(output_dir: str | Path, observations: list[BallObservation]) -> None:
    base = ensure_output_dir(output_dir)
    write_jsonl(base / "ball_tracks.jsonl", [item.to_dict() for item in observations])


def write_hoop_tracks(output_dir: str | Path, observations: list[HoopObservation]) -> None:
    base = ensure_output_dir(output_dir)
    write_jsonl(base / "hoop_tracks.jsonl", [item.to_dict() for item in observations])


def write_detector_diagnostics(output_dir: str | Path, payload: dict[str, object]) -> None:
    base = ensure_output_dir(output_dir)
    write_json(base / "detector_diagnostics.json", payload)


def write_possession_states(output_dir: str | Path, states: list[PossessionState]) -> None:
    base = ensure_output_dir(output_dir)
    write_jsonl(base / "possession.jsonl", [item.to_dict() for item in states])


def write_event_frames(output_dir: str | Path, frames: list[EventFrame]) -> None:
    base = ensure_output_dir(output_dir)
    write_jsonl(base / "events_frame.jsonl", [item.to_dict() for item in frames])


def write_event_segments(output_dir: str | Path, segments: list[EventSegment]) -> None:
    base = ensure_output_dir(output_dir)
    write_json(base / "events_segments.json", [item.to_dict() for item in segments])


def write_run_metadata(output_dir: str | Path, metadata: dict[str, object]) -> None:
    base = ensure_output_dir(output_dir)
    write_json(base / "run_metadata.json", metadata)


def build_event_frames(
    video_id: str,
    frame_indices: list[int],
    event_candidates: list[EventCandidate],
    aux_candidates: list[EventCandidate],
) -> list[EventFrame]:
    frames: list[EventFrame] = []
    for frame_idx in frame_indices:
        events = empty_event_labels(no_action=1)
        aux = empty_aux_labels()
        actor_track_id: int | None = None
        target_track_id: int | None = None
        confidence = 0.0
        evidence: list[str] = []
        source = ""

        for candidate in event_candidates:
            if candidate.video_id != video_id:
                continue
            if candidate.start_frame <= frame_idx <= candidate.end_frame and candidate.label in events:
                events[candidate.label] = 1
                events["no_action"] = 0
                evidence = sorted(set(evidence) | set(candidate.evidence))
                if candidate.confidence >= confidence:
                    actor_track_id = candidate.actor_track_id
                    target_track_id = candidate.target_track_id
                    confidence = candidate.confidence
                    source = candidate.source

        for candidate in aux_candidates:
            if candidate.video_id != video_id:
                continue
            if candidate.start_frame <= frame_idx <= candidate.end_frame and candidate.label in AUX_LABELS:
                aux[candidate.label] = 1

        frames.append(
            EventFrame(
                video_id=video_id,
                frame_idx=frame_idx,
                events=events,
                aux=aux,
                actor_track_id=actor_track_id,
                target_track_id=target_track_id,
                confidence=confidence,
                evidence=evidence,
                source=source,
            )
        )

    return frames


def build_event_segments(candidates: list[EventCandidate]) -> list[EventSegment]:
    ordered = sorted(
        candidates,
        key=lambda candidate: (
            candidate.video_id,
            candidate.label,
            candidate.actor_track_id if candidate.actor_track_id is not None else -1,
            candidate.target_track_id if candidate.target_track_id is not None else -1,
            candidate.start_frame,
        ),
    )

    counters: dict[tuple[str, str], int] = {}
    segments: list[EventSegment] = []
    for candidate in ordered:
        key = (candidate.video_id, candidate.label)
        counters[key] = counters.get(key, 0) + 1
        segments.append(
            EventSegment(
                event_id=f"{candidate.video_id}_{candidate.label}_{counters[key]:05d}",
                video_id=candidate.video_id,
                label=candidate.label,
                start_frame=candidate.start_frame,
                peak_frame=candidate.peak_frame,
                end_frame=candidate.end_frame,
                actor_track_id=candidate.actor_track_id,
                target_track_id=candidate.target_track_id,
                confidence=candidate.confidence,
                source=candidate.source,
                evidence=sorted(set(candidate.evidence)),
            )
        )

    return segments
