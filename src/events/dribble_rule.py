from __future__ import annotations

from src.io.schema import BallObservation, EventCandidate, PossessionState


def _direction_changes(values: list[float]) -> int:
    changes = 0
    previous_sign: int | None = None

    for value in values:
        if value == 0:
            continue
        current_sign = 1 if value > 0 else -1
        if previous_sign is not None and current_sign != previous_sign:
            changes += 1
        previous_sign = current_sign

    return changes


def _overlaps_interval(start_frame: int, end_frame: int, candidate: EventCandidate) -> bool:
    return not (candidate.end_frame < start_frame or candidate.start_frame > end_frame)


def detect_dribbles(
    video_id: str,
    balls: list[BallObservation],
    possessions: list[PossessionState],
    *,
    blocked_events: list[EventCandidate],
    dribble_min_vertical_range_px: float,
    dribble_min_direction_changes: int,
) -> list[EventCandidate]:
    if not possessions or not balls:
        return []

    ball_by_frame = {ball.frame_idx: ball for ball in balls}
    results: list[EventCandidate] = []

    window: list[PossessionState] = []
    window_owner: int | None = None

    def flush_window() -> None:
        nonlocal window, window_owner
        if not window or window_owner is None:
            window = []
            window_owner = None
            return

        y_values: list[float] = []
        vy_values: list[float] = []
        for possession in window:
            ball = ball_by_frame.get(possession.frame_idx)
            if ball is None or ball.y is None or ball.vy is None:
                window = []
                window_owner = None
                return
            y_values.append(ball.y)
            vy_values.append(ball.vy)

        vertical_range = max(y_values) - min(y_values)
        direction_changes = _direction_changes(vy_values)
        if vertical_range < dribble_min_vertical_range_px:
            window = []
            window_owner = None
            return
        if direction_changes < dribble_min_direction_changes:
            window = []
            window_owner = None
            return

        start_frame = window[0].frame_idx
        end_frame = window[-1].frame_idx
        if any(
            blocked.video_id == video_id and _overlaps_interval(start_frame, end_frame, blocked)
            for blocked in blocked_events
        ):
            window = []
            window_owner = None
            return

        peak_index = len(window) // 2
        results.append(
            EventCandidate(
                video_id=video_id,
                label="dribble",
                start_frame=start_frame,
                peak_frame=window[peak_index].frame_idx,
                end_frame=end_frame,
                actor_track_id=window_owner,
                target_track_id=None,
                confidence=0.75,
                evidence=["same_owner_control", "vertical_oscillation"],
                source="dribble_rule_v1",
            )
        )
        window = []
        window_owner = None

    for possession in possessions:
        if possession.state == "controlled" and possession.ball_owner_track_id is not None:
            if window_owner is None or possession.ball_owner_track_id == window_owner:
                window.append(possession)
                window_owner = possession.ball_owner_track_id
                continue
        flush_window()
        if possession.state == "controlled" and possession.ball_owner_track_id is not None:
            window = [possession]
            window_owner = possession.ball_owner_track_id

    flush_window()
    return results
