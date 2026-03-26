from __future__ import annotations

from dataclasses import dataclass

EVENT_LABELS = (
    "shot_attempt",
    "pass",
    "dribble",
    "rebound",
    "free_throw",
    "deflection",
    "block",
    "steal",
    "no_action",
)

AUX_LABELS = (
    "made_basket",
    "shot_missed",
    "possession_change",
)


def empty_event_labels(*, no_action: int = 0) -> dict[str, int]:
    labels = {label: 0 for label in EVENT_LABELS}
    labels["no_action"] = no_action
    return labels


def empty_aux_labels() -> dict[str, int]:
    return {label: 0 for label in AUX_LABELS}


@dataclass(slots=True)
class PlayerTrack:
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    team_id: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "track_id": self.track_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "team_id": self.team_id,
        }


@dataclass(slots=True)
class FrameTracks:
    video_id: str
    frame_idx: int
    players: list[PlayerTrack]

    def to_dict(self) -> dict[str, object]:
        return {
            "video_id": self.video_id,
            "frame_idx": self.frame_idx,
            "players": [player.to_dict() for player in self.players],
        }


@dataclass(slots=True)
class BallObservation:
    video_id: str
    frame_idx: int
    x: float | None
    y: float | None
    conf: float
    vx: float | None = None
    vy: float | None = None
    source: str = "unknown"

    def to_dict(self) -> dict[str, object]:
        return {
            "video_id": self.video_id,
            "frame_idx": self.frame_idx,
            "x": self.x,
            "y": self.y,
            "conf": self.conf,
            "vx": self.vx,
            "vy": self.vy,
            "source": self.source,
        }


@dataclass(slots=True)
class HoopObservation:
    video_id: str
    frame_idx: int
    bbox_xyxy: tuple[float, float, float, float]
    conf: float
    source: str = "unknown"

    def to_dict(self) -> dict[str, object]:
        return {
            "video_id": self.video_id,
            "frame_idx": self.frame_idx,
            "bbox_xyxy": list(self.bbox_xyxy),
            "conf": self.conf,
            "source": self.source,
        }


@dataclass(slots=True)
class PossessionState:
    video_id: str
    frame_idx: int
    ball_owner_track_id: int | None
    owner_conf: float
    state: str
    source: str = "unknown"

    def to_dict(self) -> dict[str, object]:
        return {
            "video_id": self.video_id,
            "frame_idx": self.frame_idx,
            "ball_owner_track_id": self.ball_owner_track_id,
            "owner_conf": self.owner_conf,
            "state": self.state,
            "source": self.source,
        }


@dataclass(slots=True)
class EventCandidate:
    video_id: str
    label: str
    start_frame: int
    peak_frame: int
    end_frame: int
    actor_track_id: int | None
    target_track_id: int | None
    confidence: float
    evidence: list[str]
    source: str


@dataclass(slots=True)
class EventFrame:
    video_id: str
    frame_idx: int
    events: dict[str, int]
    aux: dict[str, int]
    actor_track_id: int | None
    target_track_id: int | None
    confidence: float
    evidence: list[str]
    source: str

    def to_dict(self) -> dict[str, object]:
        ordered_events = {label: self.events.get(label, 0) for label in EVENT_LABELS}
        ordered_aux = {label: self.aux.get(label, 0) for label in AUX_LABELS}
        return {
            "video_id": self.video_id,
            "frame_idx": self.frame_idx,
            "events": ordered_events,
            "aux": ordered_aux,
            "actor_track_id": self.actor_track_id,
            "target_track_id": self.target_track_id,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
            "source": self.source,
        }


@dataclass(slots=True)
class EventSegment:
    event_id: str
    video_id: str
    label: str
    start_frame: int
    peak_frame: int
    end_frame: int
    actor_track_id: int | None
    target_track_id: int | None
    confidence: float
    source: str
    evidence: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "video_id": self.video_id,
            "label": self.label,
            "start_frame": self.start_frame,
            "peak_frame": self.peak_frame,
            "end_frame": self.end_frame,
            "actor_track_id": self.actor_track_id,
            "target_track_id": self.target_track_id,
            "confidence": self.confidence,
            "source": self.source,
            "evidence": list(self.evidence),
        }
