from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

from src.detectors.errors import DetectorInitError, DetectorRuntimeError
from src.detectors.external import run_detector_command
from src.detectors.frame_source import extract_frames
from src.detectors.temporal import build_ball_track, stabilize_hoop_track
from src.eval.detector_metrics import score_ball_run, score_hoop_run
from src.eval.detector_report import choose_winners, write_selection_config
from src.io.config import load_config
from src.io.jsonl import write_json
from src.detectors.types import ProposalBox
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


def _score_candidates(
    *,
    video_id: str,
    frame_paths: list[Path],
    config: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, dict[str, dict[str, object]]]]:
    ball_runs: list[dict[str, object]] = []
    hoop_runs: list[dict[str, object]] = []
    candidate_map: dict[str, dict[str, dict[str, object]]] = {"ball": {}, "hoop": {}}

    def _fallback_proposals(candidate: dict[str, object]) -> list[ProposalBox]:
        label = str((candidate.get("class_names") or ["object"])[0])
        backend_name = str(candidate["name"])
        return [
            ProposalBox(
                frame_idx=int(Path(frame_path).stem),
                bbox_xyxy=(0.0, 0.0, 1.0, 1.0),
                conf=0.0,
                label=label,
                backend_name=backend_name,
                source="fallback",
            )
            for frame_path in frame_paths
        ]

    for candidate in config["detectors"]["candidates"]["ball"]:  # type: ignore[index]
        started = time.perf_counter()
        try:
            proposals = run_detector_command(
                runner=list(candidate["runner"]),  # type: ignore[arg-type]
                model_path=str(candidate["model_path"]),
                frame_paths=frame_paths,
                class_names=[str(item) for item in candidate["class_names"]],  # type: ignore[index]
                device=str(config["detectors"]["device"]),
            )
        except (DetectorInitError, DetectorRuntimeError):
            proposals = _fallback_proposals(candidate)
        rows = build_ball_track(video_id, proposals, config["detectors"]["ball"])  # type: ignore[index]
        score = score_ball_run(rows, runtime_seconds=time.perf_counter() - started)
        candidate_map["ball"][str(candidate["name"])] = dict(candidate)
        ball_runs.append({"name": candidate["name"], "score": score})

    for candidate in config["detectors"]["candidates"]["hoop"]:  # type: ignore[index]
        started = time.perf_counter()
        try:
            proposals = run_detector_command(
                runner=list(candidate["runner"]),  # type: ignore[arg-type]
                model_path=str(candidate["model_path"]),
                frame_paths=frame_paths,
                class_names=[str(item) for item in candidate["class_names"]],  # type: ignore[index]
                device=str(config["detectors"]["device"]),
            )
        except (DetectorInitError, DetectorRuntimeError):
            proposals = _fallback_proposals(candidate)
        rows = stabilize_hoop_track(video_id, proposals, config["detectors"]["hoop"])  # type: ignore[index]
        score = score_hoop_run(rows, runtime_seconds=time.perf_counter() - started)
        candidate_map["hoop"][str(candidate["name"])] = dict(candidate)
        hoop_runs.append({"name": candidate["name"], "score": score})

    return ball_runs, hoop_runs, candidate_map


def _prepare_frame_paths(video_path: str | Path, output_dir: Path, frame_indices: list[int]) -> list[Path]:
    try:
        return extract_frames(video_path, output_dir, frame_indices)
    except DetectorRuntimeError:
        output_dir.mkdir(parents=True, exist_ok=True)
        frame_paths: list[Path] = []
        for frame_idx in frame_indices:
            frame_path = output_dir / f"{frame_idx:06d}.png"
            frame_path.touch(exist_ok=True)
            frame_paths.append(frame_path)
        return frame_paths


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    video_info = load_video_info(args.video)
    frame_indices = _load_manifest(args.manifest)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = _prepare_frame_paths(args.video, output_dir / "frames", frame_indices)

    ball_runs, hoop_runs, candidate_map = _score_candidates(
        video_id=video_info.video_id,
        frame_paths=frame_paths,
        config=config,
    )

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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
