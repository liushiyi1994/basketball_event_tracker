from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.io.schema import BallObservation, EventCandidate, HoopObservation


class ScoringState(str, Enum):
    IDLE = "IDLE"
    BALL_ABOVE_HOOP = "BALL_ABOVE_HOOP"
    BALL_CROSSING_HOOP = "BALL_CROSSING_HOOP"
    BALL_BELOW_HOOP = "BALL_BELOW_HOOP"
    MADE = "MADE"


@dataclass(slots=True)
class ScoringFSMConfig:
    above_margin_px: float = 14.0
    crossing_margin_px: float = 10.0
    below_margin_px: float = 14.0
    min_ball_conf: float = 0.50


def detect_made_baskets(
    video_id: str,
    balls: list[BallObservation],
    hoops: list[HoopObservation],
    config: ScoringFSMConfig,
) -> list[EventCandidate]:
    hoop_by_frame = {item.frame_idx: item for item in hoops}
    state = ScoringState.IDLE
    start_frame: int | None = None
    peak_frame: int | None = None
    results: list[EventCandidate] = []

    def reset_sequence() -> tuple[ScoringState, None, None]:
        return ScoringState.IDLE, None, None

    for ball in balls:
        hoop = hoop_by_frame.get(ball.frame_idx)
        if hoop is None or ball.x is None or ball.y is None or ball.conf < config.min_ball_conf:
            state, start_frame, peak_frame = reset_sequence()
            continue

        x1, y1, x2, y2 = hoop.bbox_xyxy
        within_x = (x1 - config.crossing_margin_px) <= ball.x <= (x2 + config.crossing_margin_px)
        if not within_x:
            state, start_frame, peak_frame = reset_sequence()
            continue

        if state is ScoringState.IDLE and ball.y < (y1 - config.above_margin_px):
            state = ScoringState.BALL_ABOVE_HOOP
            start_frame = ball.frame_idx
            continue

        if state is ScoringState.BALL_CROSSING_HOOP and ball.y < y1:
            state, start_frame, peak_frame = reset_sequence()
            continue

        if state is ScoringState.BALL_BELOW_HOOP and ball.y <= y2:
            state, start_frame, peak_frame = reset_sequence()
            continue

        if state is ScoringState.BALL_ABOVE_HOOP and y1 <= ball.y <= y2:
            state = ScoringState.BALL_CROSSING_HOOP
            peak_frame = ball.frame_idx

        if state is ScoringState.BALL_CROSSING_HOOP and ball.y > y2:
            state = ScoringState.BALL_BELOW_HOOP

        if state is ScoringState.BALL_BELOW_HOOP and ball.y >= (y2 + config.below_margin_px):
            state = ScoringState.MADE
            results.append(
                EventCandidate(
                    video_id=video_id,
                    label="made_basket",
                    start_frame=start_frame if start_frame is not None else ball.frame_idx,
                    peak_frame=peak_frame if peak_frame is not None else ball.frame_idx,
                    end_frame=ball.frame_idx,
                    actor_track_id=None,
                    target_track_id=None,
                    confidence=ball.conf,
                    evidence=["ball_above_hoop", "ball_crossing_hoop", "ball_below_hoop"],
                    source="scoring_fsm_v1",
                )
            )
            state, start_frame, peak_frame = reset_sequence()

    return results
