from __future__ import annotations

from src.io.schema import BallObservation, EventCandidate, HoopObservation, PossessionState


def detect_rebounds(
    video_id: str,
    balls: list[BallObservation],
    possessions: list[PossessionState],
    shot_attempts: list[EventCandidate],
    *,
    made_baskets: list[EventCandidate],
    hoops: list[HoopObservation],
    rebound_lookback_frames: int,
    rebound_near_hoop_px: float,
) -> list[EventCandidate]:
    if not shot_attempts:
        return []

    last_shot = shot_attempts[-1]
    has_relevant_made_basket = any(
        basket.video_id == video_id
        and basket.start_frame <= last_shot.end_frame
        and basket.end_frame >= last_shot.start_frame
        for basket in made_baskets
    )
    if has_relevant_made_basket:
        return []

    ball_by_frame = {ball.frame_idx: ball for ball in balls}
    hoop_by_frame = {hoop.frame_idx: hoop for hoop in hoops}

    results: list[EventCandidate] = []
    for index, possession in enumerate(possessions):
        if possession.ball_owner_track_id is None or possession.state != "controlled":
            continue
        if possession.frame_idx <= last_shot.end_frame:
            continue
        if possession.frame_idx - last_shot.end_frame > rebound_lookback_frames:
            continue
        if index > 0:
            previous = possessions[index - 1]
            if (
                previous.state == "controlled"
                and previous.ball_owner_track_id == possession.ball_owner_track_id
            ):
                continue

        ball = ball_by_frame.get(possession.frame_idx)
        hoop = hoop_by_frame.get(possession.frame_idx)
        if ball is None or hoop is None or ball.x is None or ball.y is None or ball.vy is None:
            continue

        hoop_x1, hoop_y1, hoop_x2, hoop_y2 = hoop.bbox_xyxy
        hoop_center_x = (hoop_x1 + hoop_x2) / 2.0
        hoop_center_y = (hoop_y1 + hoop_y2) / 2.0

        if abs(ball.x - hoop_center_x) > rebound_near_hoop_px:
            continue
        if abs(ball.y - hoop_center_y) > rebound_near_hoop_px:
            continue
        if ball.vy <= 0:
            continue

        results.append(
            EventCandidate(
                video_id=video_id,
                label="rebound",
                start_frame=last_shot.end_frame,
                peak_frame=possession.frame_idx,
                end_frame=possession.frame_idx,
                actor_track_id=possession.ball_owner_track_id,
                target_track_id=None,
                confidence=0.82,
                evidence=["recent_shot_attempt", "descending_ball", "new_owner_control"],
                source="rebound_rule_v1",
            )
        )
        break

    return results
