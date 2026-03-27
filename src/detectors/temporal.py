from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from src.detectors.types import ProposalBox
from src.io.schema import BallObservation, HoopObservation


def _bbox_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass(slots=True)
class _HoopCluster:
    proposals: list[ProposalBox]
    center_x: float
    center_y: float
    frame_indices: set[int]
    total_conf: float


def _cluster_distance_threshold(proposals: list[ProposalBox]) -> float:
    extents = [
        max(proposal.bbox_xyxy[2] - proposal.bbox_xyxy[0], proposal.bbox_xyxy[3] - proposal.bbox_xyxy[1])
        for proposal in proposals
    ]
    return max(48.0, median(extents) * 4.0)


def _build_hoop_clusters(proposals: list[ProposalBox]) -> list[_HoopCluster]:
    if not proposals:
        return []

    clusters: list[_HoopCluster] = []
    threshold = _cluster_distance_threshold(proposals)

    for proposal in sorted(proposals, key=lambda item: (-item.conf, item.frame_idx)):
        center_x, center_y = _bbox_center(proposal.bbox_xyxy)
        if not clusters:
            clusters.append(
                _HoopCluster(
                    proposals=[proposal],
                    center_x=center_x,
                    center_y=center_y,
                    frame_indices={proposal.frame_idx},
                    total_conf=proposal.conf,
                )
            )
            continue

        distances = [
            abs(center_x - cluster.center_x) + abs(center_y - cluster.center_y)
            for cluster in clusters
        ]
        nearest_idx, nearest_distance = min(enumerate(distances), key=lambda item: item[1])
        if nearest_distance > threshold:
            clusters.append(
                _HoopCluster(
                    proposals=[proposal],
                    center_x=center_x,
                    center_y=center_y,
                    frame_indices={proposal.frame_idx},
                    total_conf=proposal.conf,
                )
            )
            continue

        cluster = clusters[nearest_idx]
        proposal_count = len(cluster.proposals)
        cluster.proposals.append(proposal)
        cluster.frame_indices.add(proposal.frame_idx)
        cluster.total_conf += proposal.conf
        cluster.center_x = ((cluster.center_x * proposal_count) + center_x) / (proposal_count + 1)
        cluster.center_y = ((cluster.center_y * proposal_count) + center_y) / (proposal_count + 1)

    return clusters


def _select_dominant_hoop_proposals(proposals: list[ProposalBox]) -> list[ProposalBox]:
    clusters = _build_hoop_clusters(proposals)
    if not clusters:
        return []

    dominant = max(
        clusters,
        key=lambda cluster: (
            len(cluster.frame_indices),
            cluster.total_conf,
            len(cluster.proposals),
        ),
    )
    return dominant.proposals


def stabilize_hoop_track(
    video_id: str,
    proposals: list[ProposalBox],
    config: dict[str, object],
    *,
    frame_indices: list[int] | None = None,
    total_frames: int | None = None,
) -> list[HoopObservation]:
    grouped: dict[int, list[ProposalBox]] = defaultdict(list)
    for proposal in proposals:
        if proposal.conf >= float(config["min_conf"]):
            grouped[proposal.frame_idx].append(proposal)

    if not grouped:
        return []

    dominant_proposals = _select_dominant_hoop_proposals(
        [proposal for proposal in proposals if proposal.conf >= float(config["min_conf"])]
    )
    dominant = max(dominant_proposals, key=lambda item: item.conf)
    dominant_center = _bbox_center(dominant.bbox_xyxy)

    selected_by_frame: dict[int, ProposalBox] = {}
    dominant_grouped: dict[int, list[ProposalBox]] = defaultdict(list)
    for proposal in dominant_proposals:
        dominant_grouped[proposal.frame_idx].append(proposal)

    for frame_idx in sorted(dominant_grouped):
        candidates = sorted(
            dominant_grouped[frame_idx],
            key=lambda item: (
                abs(_bbox_center(item.bbox_xyxy)[0] - dominant_center[0])
                + abs(_bbox_center(item.bbox_xyxy)[1] - dominant_center[1]),
                -item.conf,
            ),
        )
        chosen = candidates[0]
        selected_by_frame[frame_idx] = chosen

    observed_frames = sorted(selected_by_frame)
    target_frames = sorted(set(frame_indices)) if frame_indices else None
    if target_frames is None:
        frame_start = 1 if total_frames is not None else observed_frames[0]
        frame_end = max(observed_frames[-1], total_frames if total_frames is not None else observed_frames[-1])
        target_frames = list(range(frame_start, frame_end + 1))
    track: list[HoopObservation] = []

    for frame_idx in target_frames:
        previous_frames = [observed_frame for observed_frame in observed_frames if observed_frame <= frame_idx]
        next_frames = [observed_frame for observed_frame in observed_frames if observed_frame >= frame_idx]
        previous_frame = previous_frames[-1] if previous_frames else None
        next_frame = next_frames[0] if next_frames else None

        if previous_frame is None and next_frame is None:
            continue
        if previous_frame is None:
            chosen_bbox = selected_by_frame[next_frame].bbox_xyxy  # type: ignore[index]
            chosen_conf = selected_by_frame[next_frame].conf  # type: ignore[index]
        elif next_frame is None or previous_frame == next_frame:
            chosen_bbox = selected_by_frame[previous_frame].bbox_xyxy
            chosen_conf = selected_by_frame[previous_frame].conf
        else:
            previous_box = selected_by_frame[previous_frame]
            next_box = selected_by_frame[next_frame]
            fraction = (frame_idx - previous_frame) / (next_frame - previous_frame)
            chosen_bbox = tuple(
                previous_value + (next_value - previous_value) * fraction
                for previous_value, next_value in zip(previous_box.bbox_xyxy, next_box.bbox_xyxy, strict=False)
            )
            chosen_conf = previous_box.conf + (next_box.conf - previous_box.conf) * fraction

        track.append(
            HoopObservation(
                video_id=video_id,
                frame_idx=frame_idx,
                bbox_xyxy=chosen_bbox,
                conf=chosen_conf,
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
