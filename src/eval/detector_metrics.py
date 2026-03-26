from __future__ import annotations

from src.io.schema import BallObservation, HoopObservation


def score_ball_run(rows: list[BallObservation], *, runtime_seconds: float) -> dict[str, float]:
    total = len(rows) or 1
    visible = sum(1 for row in rows if row.x is not None and row.y is not None)
    missing = sum(1 for row in rows if row.source == "missing")
    continuity = 1.0 - (missing / total)
    coverage = visible / total
    speed_score = 1.0 / max(runtime_seconds, 1e-6)
    weighted = (coverage * 0.5) + (continuity * 0.3) + (min(speed_score, 10.0) / 10.0 * 0.2)
    return {
        "coverage": coverage,
        "continuity": continuity,
        "runtime_seconds": runtime_seconds,
        "weighted_score": weighted,
    }


def score_hoop_run(rows: list[HoopObservation], *, runtime_seconds: float) -> dict[str, float]:
    total = len(rows) or 1
    avg_left = sum(item.bbox_xyxy[0] for item in rows) / total
    jitter = sum(abs(item.bbox_xyxy[0] - avg_left) for item in rows) / total
    coverage = len(rows) / total
    speed_score = 1.0 / max(runtime_seconds, 1e-6)
    weighted = (coverage * 0.6) + (max(0.0, 1.0 - jitter / 10.0) * 0.2) + (min(speed_score, 10.0) / 10.0 * 0.2)
    return {
        "coverage": coverage,
        "jitter": jitter,
        "runtime_seconds": runtime_seconds,
        "weighted_score": weighted,
    }
