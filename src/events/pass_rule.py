from __future__ import annotations

from src.io.schema import BallObservation, EventCandidate, PossessionState


def _overlaps_shot(frame_idx: int, shot_attempts: list[EventCandidate]) -> bool:
    return any(shot.start_frame <= frame_idx <= shot.end_frame for shot in shot_attempts)


def detect_passes(
    video_id: str,
    balls: list[BallObservation],
    possessions: list[PossessionState],
    *,
    shot_attempts: list[EventCandidate],
    pass_min_flight_frames: int,
    pass_max_flight_frames: int,
) -> list[EventCandidate]:
    _ = balls
    results: list[EventCandidate] = []

    for index, possession in enumerate(possessions):
        if possession.ball_owner_track_id is None or possession.state != "controlled":
            continue
        if _overlaps_shot(possession.frame_idx, shot_attempts):
            continue

        loose_frames = 0
        for look_ahead in range(index + 1, len(possessions)):
            candidate = possessions[look_ahead]
            if candidate.state == "loose":
                loose_frames += 1
                continue

            if candidate.state == "unknown":
                break

            if candidate.ball_owner_track_id == possession.ball_owner_track_id:
                break

            if pass_min_flight_frames <= loose_frames <= pass_max_flight_frames:
                results.append(
                    EventCandidate(
                        video_id=video_id,
                        label="pass",
                        start_frame=possession.frame_idx,
                        peak_frame=possession.frame_idx + loose_frames,
                        end_frame=candidate.frame_idx,
                        actor_track_id=possession.ball_owner_track_id,
                        target_track_id=candidate.ball_owner_track_id,
                        confidence=0.80,
                        evidence=["owner_release", "free_flight", "new_owner_control"],
                        source="pass_rule_v1",
                    )
                )
            break

    return results
