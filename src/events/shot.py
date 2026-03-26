from __future__ import annotations

from src.io.schema import BallObservation, EventCandidate, HoopObservation, PossessionState


def detect_shot_attempts(
    video_id: str,
    balls: list[BallObservation],
    possessions: list[PossessionState],
    hoops: list[HoopObservation],
    *,
    shot_upward_velocity_threshold: float,
    shot_hoop_alignment_px: float,
    shot_max_duration_frames: int,
) -> list[EventCandidate]:
    ball_by_frame = {ball.frame_idx: ball for ball in balls}
    hoop_by_frame = {hoop.frame_idx: hoop for hoop in hoops}
    results: list[EventCandidate] = []
    last_ball_frame = max(ball_by_frame) if ball_by_frame else 0

    for index, possession in enumerate(possessions[:-1]):
        if possession.ball_owner_track_id is None:
            continue

        next_possession = possessions[index + 1]
        if next_possession.state == "controlled":
            continue

        ball = ball_by_frame.get(possession.frame_idx)
        hoop = hoop_by_frame.get(possession.frame_idx)
        if ball is None or hoop is None or ball.x is None or ball.vy is None:
            continue

        hoop_x1, _, hoop_x2, _ = hoop.bbox_xyxy
        hoop_center_x = (hoop_x1 + hoop_x2) / 2.0
        aligned = abs(ball.x - hoop_center_x) <= shot_hoop_alignment_px
        upward = ball.vy <= shot_upward_velocity_threshold
        if not aligned or not upward:
            continue

        results.append(
            EventCandidate(
                video_id=video_id,
                label="shot_attempt",
                start_frame=possession.frame_idx,
                peak_frame=possession.frame_idx,
                end_frame=min(possession.frame_idx + shot_max_duration_frames, last_ball_frame),
                actor_track_id=possession.ball_owner_track_id,
                target_track_id=None,
                confidence=0.85,
                evidence=["owner_release", "upward_velocity", "hoop_directed_trajectory"],
                source="shot_rule_v1",
            )
        )

    return results
