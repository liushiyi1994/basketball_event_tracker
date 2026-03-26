from __future__ import annotations

from collections import defaultdict

from src.detectors.types import ProposalBox
from src.io.schema import BallObservation, HoopObservation


def _bbox_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def stabilize_hoop_track(
    video_id: str,
    proposals: list[ProposalBox],
    config: dict[str, object],
) -> list[HoopObservation]:
    grouped: dict[int, list[ProposalBox]] = defaultdict(list)
    for proposal in proposals:
        if proposal.conf >= float(config["min_conf"]):
            grouped[proposal.frame_idx].append(proposal)

    if not grouped:
        return []

    dominant = min(
        (
            proposal
            for proposal in proposals
            if proposal.conf >= float(config["min_conf"])
        ),
        key=lambda item: (_bbox_center(item.bbox_xyxy)[0], _bbox_center(item.bbox_xyxy)[1]),
    )
    dominant_center = _bbox_center(dominant.bbox_xyxy)

    track: list[HoopObservation] = []
    for frame_idx in sorted(grouped):
        candidates = sorted(
            grouped[frame_idx],
            key=lambda item: (
                abs(_bbox_center(item.bbox_xyxy)[0] - dominant_center[0])
                + abs(_bbox_center(item.bbox_xyxy)[1] - dominant_center[1]),
                -item.conf,
            ),
        )
        chosen = candidates[0]
        track.append(
            HoopObservation(
                video_id=video_id,
                frame_idx=frame_idx,
                bbox_xyxy=chosen.bbox_xyxy,
                conf=chosen.conf,
                source="stabilized",
            )
        )
    return track


def build_ball_track(
    video_id: str,
    proposals: list[ProposalBox],
    config: dict[str, object],
) -> list[BallObservation]:
    proposals_by_frame: dict[int, ProposalBox] = {}
    for proposal in sorted(proposals, key=lambda item: (item.frame_idx, -item.conf)):
        proposals_by_frame.setdefault(proposal.frame_idx, proposal)

    if not proposals_by_frame:
        return []

    first_frame = min(proposals_by_frame)
    last_frame = max(proposals_by_frame)
    observations: list[BallObservation] = []
    max_gap_frames = int(config["max_gap_frames"])
    previous_center: tuple[float, float] | None = None

    for frame_idx in range(first_frame, last_frame + 1):
        proposal = proposals_by_frame.get(frame_idx)
        if proposal is None:
            if previous_center is None or not observations or frame_idx - observations[-1].frame_idx > max_gap_frames:
                observations.append(
                    BallObservation(video_id=video_id, frame_idx=frame_idx, x=None, y=None, conf=0.0, source="missing")
                )
                previous_center = None
                continue
            next_proposal = proposals_by_frame.get(frame_idx + 1)
            if next_proposal is None:
                observations.append(
                    BallObservation(video_id=video_id, frame_idx=frame_idx, x=None, y=None, conf=0.0, source="missing")
                )
                previous_center = None
                continue
            next_center = _bbox_center(next_proposal.bbox_xyxy)
            x = (previous_center[0] + next_center[0]) / 2.0
            y = (previous_center[1] + next_center[1]) / 2.0
            observations.append(BallObservation(video_id=video_id, frame_idx=frame_idx, x=x, y=y, conf=0.5, source="interpolated"))
            previous_center = (x, y)
            continue

        center_x, center_y = _bbox_center(proposal.bbox_xyxy)
        vx = None if previous_center is None else center_x - previous_center[0]
        vy = None if previous_center is None else center_y - previous_center[1]
        observations.append(
            BallObservation(
                video_id=video_id,
                frame_idx=frame_idx,
                x=center_x,
                y=center_y,
                conf=proposal.conf,
                vx=vx,
                vy=vy,
                source="detected" if previous_center is None else "linked",
            )
        )
        previous_center = (center_x, center_y)

    return observations
