from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from src.adapters.trackid3x3 import load_trackid3x3
from src.detectors.court import StubCourtKeypointDetector
from src.detectors.registry import build_ball_detector, build_hoop_detector
from src.events.dribble_rule import detect_dribbles
from src.events.merge import merge_event_candidates
from src.events.pass_rule import detect_passes
from src.events.rebound_rule import detect_rebounds
from src.events.scoring_fsm import ScoringFSMConfig, detect_made_baskets
from src.events.shot import detect_shot_attempts
from src.export.writer import (
    build_event_frames,
    build_event_segments,
    write_ball_tracks,
    write_detector_diagnostics,
    write_event_frames,
    write_event_segments,
    write_hoop_tracks,
    write_possession_states,
    write_run_metadata,
)
from src.io.config import load_config
from src.io.video import load_video_info
from src.state.possession import estimate_possession


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Derive basketball events from video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--tracking", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    video_info = load_video_info(args.video)
    frame_tracks = load_trackid3x3(args.tracking, video_id=video_info.video_id, include_empty=True)

    ball_backend = build_ball_detector(config)
    hoop_backend = build_hoop_detector(config)
    court_backend = StubCourtKeypointDetector()

    balls = ball_backend.track(args.video, video_info, config)
    hoops = hoop_backend.detect(args.video, video_info, config)
    _ = court_backend.detect(args.video, video_info, config)

    possessions = estimate_possession(
        frame_tracks,
        balls,
        control_radius_px=float(config["control_radius_px"]),
        ownership_min_conf=float(config["ownership_min_conf"]),
        ownership_max_gap_frames=int(config["ownership_max_gap_frames"]),
    )

    scoring_config = ScoringFSMConfig(**config["scoring"])  # type: ignore[arg-type]
    made_baskets = detect_made_baskets(video_info.video_id, balls, hoops, scoring_config)
    shot_attempts = detect_shot_attempts(
        video_info.video_id,
        balls,
        possessions,
        hoops,
        shot_upward_velocity_threshold=float(config["shot_upward_velocity_threshold"]),
        shot_hoop_alignment_px=float(config["shot_hoop_alignment_px"]),
        shot_max_duration_frames=int(config["shot_max_duration_frames"]),
    )
    passes = detect_passes(
        video_info.video_id,
        balls,
        possessions,
        shot_attempts=shot_attempts,
        pass_min_flight_frames=int(config["pass_min_flight_frames"]),
        pass_max_flight_frames=int(config["pass_max_flight_frames"]),
    )
    dribbles = detect_dribbles(
        video_info.video_id,
        balls,
        possessions,
        blocked_events=shot_attempts + passes,
        dribble_min_vertical_range_px=float(config["dribble_min_vertical_range_px"]),
        dribble_min_direction_changes=int(config["dribble_min_direction_changes"]),
    )
    rebounds = detect_rebounds(
        video_info.video_id,
        balls,
        possessions,
        shot_attempts,
        made_baskets=made_baskets,
        hoops=hoops,
        rebound_lookback_frames=int(config["rebound_lookback_frames"]),
        rebound_near_hoop_px=float(config["rebound_near_hoop_px"]),
    )

    merged_candidates = merge_event_candidates(
        shot_attempts + passes + dribbles + rebounds,
        gap_frames=int(config["merge_gap_frames"]),
    )
    frame_indices = [frame.frame_idx for frame in frame_tracks]
    event_frames = build_event_frames(
        video_id=video_info.video_id,
        frame_indices=frame_indices,
        event_candidates=merged_candidates,
        aux_candidates=made_baskets,
    )
    event_segments = build_event_segments(merged_candidates)

    output_dir = Path(args.output)
    write_ball_tracks(output_dir, balls)
    write_hoop_tracks(output_dir, hoops)
    write_detector_diagnostics(
        output_dir,
        {
            "ball": {
                "backend_name": getattr(ball_backend, "name", "unknown"),
                "status": "ok",
                "proposal_count": 0,
                "accepted_count": len(balls),
                "gap_count": 0,
            },
            "hoop": {
                "backend_name": getattr(hoop_backend, "name", "unknown"),
                "status": "ok",
                "proposal_count": 0,
                "accepted_count": len(hoops),
                "gap_count": 0,
            },
        },
    )
    write_possession_states(output_dir, possessions)
    write_event_frames(output_dir, event_frames)
    write_event_segments(output_dir, event_segments)
    write_run_metadata(
        output_dir,
        {
            "video_id": video_info.video_id,
            "config_path": str(Path(args.config)),
            "backend_names": {
                "ball": getattr(ball_backend, "name", "unknown"),
                "hoop": getattr(hoop_backend, "name", "unknown"),
                "court": court_backend.name,
                "pose": "null_pose",
            },
            "frame_count_from_tracking": len(frame_tracks),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
