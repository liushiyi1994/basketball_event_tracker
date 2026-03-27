from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

from src.detectors.external import run_detector_command
from src.detectors.frame_source import extract_frames
from src.detectors.temporal import build_ball_track, stabilize_hoop_track
from src.eval.detector_metrics import score_ball_run, score_hoop_run
from src.eval.detector_report import choose_winners, write_selection_config
from src.eval.detector_visualization import write_review_images
from src.io.config import load_config
from src.io.jsonl import write_json
from src.io.video import load_video_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate off-the-shelf basketball detectors")
    parser.add_argument("--video", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser


def _load_manifest(path: str | Path) -> list[int]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    frame_indices: list[int] = []
    for item in payload["slices"]:
        frame_indices.extend(int(frame_idx) for frame_idx in item["frame_indices"])
    return sorted(set(frame_indices))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    video_info = load_video_info(args.video)
    frame_indices = _load_manifest(args.manifest)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = extract_frames(args.video, output_dir / "frames", frame_indices)

    ball_runs: list[dict[str, object]] = []
    hoop_runs: list[dict[str, object]] = []
    candidate_map: dict[str, dict[str, dict[str, object]]] = {"ball": {}, "hoop": {}}
    ball_proposals_by_candidate: dict[str, list[object]] = {}
    hoop_rows_by_candidate: dict[str, list[object]] = {}

    for candidate in config["detectors"]["candidates"]["ball"]:  # type: ignore[index]
        started = time.perf_counter()
        proposals = run_detector_command(
            runner=list(candidate["runner"]),  # type: ignore[arg-type]
            model_path=str(candidate["model_path"]),
            frame_paths=frame_paths,
            class_names=[str(item) for item in candidate["class_names"]],  # type: ignore[index]
            device=str(config["detectors"]["device"]),
        )
        rows = build_ball_track(video_info.video_id, proposals, config["detectors"]["ball"])  # type: ignore[index]
        score = score_ball_run(rows, runtime_seconds=time.perf_counter() - started)
        candidate_map["ball"][str(candidate["name"])] = dict(candidate)
        ball_proposals_by_candidate[str(candidate["name"])] = proposals
        ball_runs.append({"name": candidate["name"], "score": score})

    for candidate in config["detectors"]["candidates"]["hoop"]:  # type: ignore[index]
        started = time.perf_counter()
        proposals = run_detector_command(
            runner=list(candidate["runner"]),  # type: ignore[arg-type]
            model_path=str(candidate["model_path"]),
            frame_paths=frame_paths,
            class_names=[str(item) for item in candidate["class_names"]],  # type: ignore[index]
            device=str(config["detectors"]["device"]),
        )
        hoop_config = dict(config["detectors"]["hoop"])  # type: ignore[arg-type]
        hoop_config.update(candidate.get("track_config", {}))  # type: ignore[union-attr]
        rows = stabilize_hoop_track(
            video_info.video_id,
            proposals,
            hoop_config,
            frame_indices=frame_indices,
        )
        score = score_hoop_run(rows, runtime_seconds=time.perf_counter() - started)
        candidate_map["hoop"][str(candidate["name"])] = dict(candidate)
        hoop_rows_by_candidate[str(candidate["name"])] = rows
        hoop_runs.append({"name": candidate["name"], "score": score})

    summary = {
        "ball": sorted(ball_runs, key=lambda item: item["score"]["weighted_score"], reverse=True),
        "hoop": sorted(hoop_runs, key=lambda item: item["score"]["weighted_score"], reverse=True),
    }
    write_json(output_dir / "summary.json", summary)

    winners = choose_winners(ball_runs=summary["ball"], hoop_runs=summary["hoop"])
    write_selection_config(
        output_dir / "detector_selected.json",
        winners,
        {
            "ball": candidate_map["ball"][winners["ball"]],
            "hoop": candidate_map["hoop"][winners["hoop"]],
        },
        config["detectors"],
    )
    review_dir = output_dir / "review"
    winning_ball_name = winners["ball"]
    for hoop_run in summary["hoop"]:
        hoop_name = str(hoop_run["name"])
        write_review_images(
            frame_paths=frame_paths,
            ball_proposals=ball_proposals_by_candidate[winning_ball_name],  # type: ignore[arg-type]
            hoop_rows=hoop_rows_by_candidate[hoop_name],  # type: ignore[arg-type]
            output_dir=review_dir / hoop_name,
        )
    write_json(
        review_dir / "index.json",
        {
            "selected_ball": winning_ball_name,
            "selected_hoop": winners["hoop"],
            "hoop_candidates": [str(item["name"]) for item in summary["hoop"]],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
