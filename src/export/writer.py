from __future__ import annotations

from pathlib import Path

from src.io.jsonl import write_json, write_jsonl
from src.io.schema import BallObservation, EventFrame, EventSegment, PossessionState


def ensure_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_ball_tracks(output_dir: str | Path, observations: list[BallObservation]) -> None:
    base = ensure_output_dir(output_dir)
    write_jsonl(base / "ball_tracks.jsonl", [item.to_dict() for item in observations])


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
