from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ProposalBox:
    frame_idx: int
    bbox_xyxy: tuple[float, float, float, float]
    conf: float
    label: str
    backend_name: str
    source: str

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_idx": self.frame_idx,
            "bbox_xyxy": list(self.bbox_xyxy),
            "conf": self.conf,
            "label": self.label,
            "backend_name": self.backend_name,
            "source": self.source,
        }


@dataclass(slots=True)
class DetectorDiagnostics:
    stage: str
    backend_name: str
    status: str
    model_path: str
    device: str
    proposal_count: int
    accepted_count: int
    gap_count: int
    rejection_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "backend_name": self.backend_name,
            "status": self.status,
            "model_path": self.model_path,
            "device": self.device,
            "proposal_count": self.proposal_count,
            "accepted_count": self.accepted_count,
            "gap_count": self.gap_count,
            "rejection_counts": dict(sorted(self.rejection_counts.items())),
            "notes": list(self.notes),
        }
