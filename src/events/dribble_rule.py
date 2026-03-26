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


def detect_dribbles(
    video_id: str,
    balls: list[BallObservation],
    possessions: list[PossessionState],
    *,
    blocked_events: list[EventCandidate],
    dribble_min_vertical_range_px: float,
    dribble_min_direction_changes: int,
) -> list[EventCandidate]:
    _ = blocked_events

    if not possessions or not balls:
        return []

    owners = {state.ball_owner_track_id for state in possessions if state.ball_owner_track_id is not None}
    if len(owners) != 1:
        return []

    owner_track_id = next(iter(owners))
    ball_by_frame = {ball.frame_idx: ball for ball in balls}
    y_values: list[float] = []
    vy_values: list[float] = []

    for possession in possessions:
        ball = ball_by_frame.get(possession.frame_idx)
        if ball is None or ball.y is None or ball.vy is None:
            return []
        y_values.append(ball.y)
        vy_values.append(ball.vy)

    vertical_range = max(y_values) - min(y_values)
    direction_changes = _direction_changes(vy_values)
    if vertical_range < dribble_min_vertical_range_px:
        return []
    if direction_changes < dribble_min_direction_changes:
        return []

    peak_index = len(possessions) // 2
    return [
        EventCandidate(
            video_id=video_id,
            label="dribble",
            start_frame=possessions[0].frame_idx,
            peak_frame=possessions[peak_index].frame_idx,
            end_frame=possessions[-1].frame_idx,
            actor_track_id=owner_track_id,
            target_track_id=None,
            confidence=0.75,
            evidence=["same_owner_control", "vertical_oscillation"],
            source="dribble_rule_v1",
        )
    ]
