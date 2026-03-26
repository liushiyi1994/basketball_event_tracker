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

    max_gap_frames = int(config["max_gap_frames"])
    detected_frames = sorted(proposals_by_frame)
    observations: list[BallObservation] = []

    first_proposal = proposals_by_frame[detected_frames[0]]
    previous_center = _bbox_center(first_proposal.bbox_xyxy)
    observations.append(
        BallObservation(
            video_id=video_id,
            frame_idx=first_proposal.frame_idx,
            x=previous_center[0],
            y=previous_center[1],
            conf=first_proposal.conf,
            source="detected",
        )
    )

    for previous_frame_idx, next_frame_idx in zip(detected_frames, detected_frames[1:], strict=False):
        next_proposal = proposals_by_frame[next_frame_idx]
        next_center = _bbox_center(next_proposal.bbox_xyxy)
        gap_frames = next_frame_idx - previous_frame_idx - 1

        if gap_frames > 0:
            if gap_frames <= max_gap_frames:
                start_center = _bbox_center(proposals_by_frame[previous_frame_idx].bbox_xyxy)
                for step in range(1, gap_frames + 1):
                    fraction = step / (gap_frames + 1)
                    interpolated_x = start_center[0] + (next_center[0] - start_center[0]) * fraction
                    interpolated_y = start_center[1] + (next_center[1] - start_center[1]) * fraction
                    observations.append(
                        BallObservation(
                            video_id=video_id,
                            frame_idx=previous_frame_idx + step,
                            x=interpolated_x,
                            y=interpolated_y,
                            conf=0.5,
                            source="interpolated",
                        )
                    )
                previous_center = (interpolated_x, interpolated_y)
            else:
                for missing_frame_idx in range(previous_frame_idx + 1, next_frame_idx):
                    observations.append(
                        BallObservation(
                            video_id=video_id,
                            frame_idx=missing_frame_idx,
                            x=None,
                            y=None,
                            conf=0.0,
                            source="missing",
                        )
                    )
                previous_center = None

        vx = None if previous_center is None else next_center[0] - previous_center[0]
        vy = None if previous_center is None else next_center[1] - previous_center[1]
        observations.append(
            BallObservation(
                video_id=video_id,
                frame_idx=next_frame_idx,
                x=next_center[0],
                y=next_center[1],
                conf=next_proposal.conf,
                vx=vx,
                vy=vy,
                source="detected" if previous_center is None else "linked",
            )
        )
        previous_center = next_center

    return observations
