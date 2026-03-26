from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from src.io.schema import FrameTracks, PlayerTrack


def _parse_team_id(raw: list[str]) -> int | None:
    if len(raw) < 11:
        return None
    value = raw[10]
    if value in {"", "-1"}:
        return None
    return int(float(value))


def load_trackid3x3(
    path: str | Path,
    *,
    video_id: str,
    include_empty: bool = False,
) -> list[FrameTracks]:
    input_path = Path(path)
    frames: dict[int, list[PlayerTrack]] = defaultdict(list)

    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = [part.strip() for part in line.split(",")]
            frame_idx = int(float(raw[0]))
            track_id = int(float(raw[1]))
            x = float(raw[2])
            y = float(raw[3])
            w = float(raw[4])
            h = float(raw[5])
            frames[frame_idx].append(
                PlayerTrack(
                    track_id=track_id,
                    bbox_xyxy=(x, y, x + w, y + h),
                    team_id=_parse_team_id(raw),
                )
            )

    if not frames:
        return []

    frame_numbers = range(min(frames), max(frames) + 1) if include_empty else sorted(frames)
    results: list[FrameTracks] = []

    for frame_idx in frame_numbers:
        players = sorted(frames.get(frame_idx, []), key=lambda player: player.track_id)
        results.append(FrameTracks(video_id=video_id, frame_idx=frame_idx, players=players))

    return results
