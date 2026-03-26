from __future__ import annotations

import math

from src.io.schema import BallObservation, FrameTracks, PossessionState
from src.state.ball_state import distance_to_player
from src.state.smoothing import smooth_single_frame_owner_gaps


def estimate_possession(
    frames: list[FrameTracks],
    balls: list[BallObservation],
    *,
    control_radius_px: float,
    ownership_min_conf: float,
    ownership_max_gap_frames: int,
) -> list[PossessionState]:
    ball_by_frame = {ball.frame_idx: ball for ball in balls}

    raw_owner_ids: list[int | None] = []
    raw_states: list[str] = []
    owner_confs: list[float] = []

    for frame in frames:
        ball = ball_by_frame.get(frame.frame_idx)
        if ball is None or ball.x is None or ball.y is None or not frame.players:
            raw_owner_ids.append(None)
            raw_states.append("unknown")
            owner_confs.append(0.0)
            continue

        player_distances = [(player, distance_to_player(ball, player)) for player in frame.players]
        nearest_player, nearest_distance = min(player_distances, key=lambda item: item[1])
        tied_for_nearest = any(
            other_player.track_id != nearest_player.track_id
            and math.isclose(other_distance, nearest_distance, rel_tol=1e-9, abs_tol=1e-9)
            for other_player, other_distance in player_distances
        )
        if control_radius_px > 0:
            owner_conf = max(0.0, 1.0 - (nearest_distance / control_radius_px))
        else:
            owner_conf = 1.0 if nearest_distance == 0 else 0.0

        if not tied_for_nearest and nearest_distance <= control_radius_px and owner_conf >= ownership_min_conf:
            raw_owner_ids.append(nearest_player.track_id)
            raw_states.append("controlled")
        else:
            raw_owner_ids.append(None)
            raw_states.append("loose")
        owner_confs.append(owner_conf)

    smoothed_owner_ids = smooth_single_frame_owner_gaps(raw_owner_ids, max_gap_frames=ownership_max_gap_frames)

    results: list[PossessionState] = []
    for frame, raw_owner_id, smoothed_owner_id, owner_conf, raw_state in zip(
        frames, raw_owner_ids, smoothed_owner_ids, owner_confs, raw_states
    ):
        if raw_state == "unknown":
            smoothed_owner_id = None
        source = "heuristic_smoothed" if smoothed_owner_id != raw_owner_id else "heuristic"
        state = "controlled" if smoothed_owner_id is not None else raw_state
        results.append(
            PossessionState(
                video_id=frame.video_id,
                frame_idx=frame.frame_idx,
                ball_owner_track_id=smoothed_owner_id,
                owner_conf=owner_conf,
                state=state,
                source=source,
            )
        )

    return results
