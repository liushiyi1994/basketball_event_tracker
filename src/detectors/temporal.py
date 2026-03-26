from __future__ import annotations

from collections import defaultdict
from math import hypot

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
    filtered: list[ProposalBox] = []
    for proposal in proposals:
        if proposal.conf >= float(config["min_conf"]):
            grouped[proposal.frame_idx].append(proposal)
            filtered.append(proposal)

    if not filtered:
        return []

    cluster_radius = max(
        max(proposal.bbox_xyxy[2] - proposal.bbox_xyxy[0], proposal.bbox_xyxy[3] - proposal.bbox_xyxy[1])
        for proposal in filtered
    ) * 2.0

    clusters: list[dict[str, object]] = []
    for proposal in sorted(filtered, key=lambda item: (item.frame_idx, -item.conf)):
        center = _bbox_center(proposal.bbox_xyxy)
        best_cluster: dict[str, object] | None = None
        best_distance: float | None = None
        for cluster in clusters:
            cluster_center = cluster["center"]  # type: ignore[assignment]
            distance = hypot(center[0] - cluster_center[0], center[1] - cluster_center[1])
            if distance <= cluster_radius and (best_distance is None or distance < best_distance):
                best_cluster = cluster
                best_distance = distance
        if best_cluster is None:
            clusters.append(
                {
                    "members": [proposal],
                    "center": center,
                    "count": 1,
                    "conf_sum": proposal.conf,
                    "first_frame": proposal.frame_idx,
                }
            )
            continue

        members = best_cluster["members"]  # type: ignore[assignment]
        members.append(proposal)
        count = best_cluster["count"] + 1  # type: ignore[operator]
        conf_sum = best_cluster["conf_sum"] + proposal.conf  # type: ignore[operator]
        first_frame = min(best_cluster["first_frame"], proposal.frame_idx)  # type: ignore[arg-type]
        center_sum_x = sum(_bbox_center(item.bbox_xyxy)[0] for item in members)
        center_sum_y = sum(_bbox_center(item.bbox_xyxy)[1] for item in members)
        best_cluster["count"] = count
        best_cluster["conf_sum"] = conf_sum
        best_cluster["first_frame"] = first_frame
        best_cluster["center"] = (center_sum_x / count, center_sum_y / count)

    dominant_cluster = max(
        clusters,
        key=lambda cluster: (
            cluster["count"],  # type: ignore[index]
            cluster["conf_sum"],  # type: ignore[index]
            -cluster["first_frame"],  # type: ignore[index]
        ),
    )
    dominant_members = dominant_cluster["members"]  # type: ignore[assignment]
    dominant_center = dominant_cluster["center"]  # type: ignore[assignment]
    dominant_by_frame: dict[int, list[ProposalBox]] = defaultdict(list)
    for proposal in dominant_members:
        dominant_by_frame[proposal.frame_idx].append(proposal)

    track: list[HoopObservation] = []
    for frame_idx in sorted(grouped):
        candidates = dominant_by_frame.get(frame_idx) or grouped[frame_idx]
        chosen = min(
            candidates,
            key=lambda item: (
                abs(_bbox_center(item.bbox_xyxy)[0] - dominant_center[0])
                + abs(_bbox_center(item.bbox_xyxy)[1] - dominant_center[1]),
                -item.conf,
            ),
        )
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

    observations: list[BallObservation] = []
    max_gap_frames = int(config["max_gap_frames"])
    sorted_frames = sorted(proposals_by_frame)
    first_frame = sorted_frames[0]
    first_proposal = proposals_by_frame[first_frame]
    first_center = _bbox_center(first_proposal.bbox_xyxy)
    observations.append(
        BallObservation(
            video_id=video_id,
            frame_idx=first_frame,
            x=first_center[0],
            y=first_center[1],
            conf=first_proposal.conf,
            source="detected",
        )
    )
    previous_frame = first_frame
    previous_center: tuple[float, float] | None = first_center

    for frame_idx in sorted_frames[1:]:
        proposal = proposals_by_frame[frame_idx]
        center_x, center_y = _bbox_center(proposal.bbox_xyxy)
        gap = frame_idx - previous_frame - 1

        if gap > 0:
            if gap <= max_gap_frames and previous_center is not None:
                for step in range(1, gap + 1):
                    t = step / (gap + 1)
                    x = previous_center[0] + (center_x - previous_center[0]) * t
                    y = previous_center[1] + (center_y - previous_center[1]) * t
                    observations.append(
                        BallObservation(
                            video_id=video_id,
                            frame_idx=previous_frame + step,
                            x=x,
                            y=y,
                            conf=0.5,
                            source="interpolated",
                        )
                    )
                previous_center = (x, y)
            else:
                for missing_frame in range(previous_frame + 1, frame_idx):
                    observations.append(
                        BallObservation(
                            video_id=video_id,
                            frame_idx=missing_frame,
                            x=None,
                            y=None,
                            conf=0.0,
                            source="missing",
                        )
                    )
                previous_center = None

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
        previous_frame = frame_idx

    return observations
