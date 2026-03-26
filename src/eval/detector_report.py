from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from src.io.jsonl import write_json


def choose_winners(
    *,
    ball_runs: list[dict[str, object]],
    hoop_runs: list[dict[str, object]],
) -> dict[str, str]:
    best_ball = max(ball_runs, key=lambda item: item["score"]["weighted_score"])  # type: ignore[index]
    best_hoop = max(hoop_runs, key=lambda item: item["score"]["weighted_score"])  # type: ignore[index]
    return {"ball": str(best_ball["name"]), "hoop": str(best_hoop["name"])}


def write_selection_config(
    path: str | Path,
    winners: dict[str, str],
    candidate_map: dict[str, dict[str, object]],
    detector_settings: dict[str, object],
) -> None:
    detectors = deepcopy(detector_settings)
    detectors["selected"] = {
        "ball": winners["ball"],
        "hoop": winners["hoop"],
    }
    detectors["candidates"] = {
        "ball": [deepcopy(candidate_map["ball"])],
        "hoop": [deepcopy(candidate_map["hoop"])],
    }
    detectors["winner_details"] = deepcopy(candidate_map)
    write_json(
        path,
        {
            "backends": {
                "ball": "selected_ball_backend",
                "hoop": "selected_hoop_backend",
            },
            "detectors": detectors,
        },
    )
