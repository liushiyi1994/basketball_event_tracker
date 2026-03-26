from __future__ import annotations

import math

from src.io.schema import BallObservation, PlayerTrack


def player_control_point(player: PlayerTrack) -> tuple[float, float]:
    x1, y1, x2, y2 = player.bbox_xyxy
    center_x = (x1 + x2) / 2.0
    control_y = y1 + 0.25 * (y2 - y1)
    return center_x, control_y


def distance_to_player(ball: BallObservation, player: PlayerTrack) -> float:
    if ball.x is None or ball.y is None:
        return math.inf

    control_x, control_y = player_control_point(player)
    return math.hypot(ball.x - control_x, ball.y - control_y)
