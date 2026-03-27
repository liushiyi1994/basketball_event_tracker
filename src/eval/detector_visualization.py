from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.detectors.types import ProposalBox
from src.io.schema import HoopObservation

BALL_COLOR = (255, 80, 80)
HOOP_COLOR = (64, 220, 96)
TEXT_COLOR = (255, 255, 0)


def _frame_idx_from_path(frame_path: str | Path) -> int:
    return int(Path(frame_path).stem)


def _best_ball_boxes_by_frame(ball_proposals: list[ProposalBox]) -> dict[int, ProposalBox]:
    best_by_frame: dict[int, ProposalBox] = {}
    for proposal in sorted(ball_proposals, key=lambda item: (item.frame_idx, -item.conf)):
        best_by_frame.setdefault(proposal.frame_idx, proposal)
    return best_by_frame


def _hoops_by_frame(hoop_rows: list[HoopObservation]) -> dict[int, HoopObservation]:
    return {row.frame_idx: row for row in hoop_rows}


def _draw_labeled_box(
    *,
    draw: ImageDraw.ImageDraw,
    bbox_xyxy: tuple[float, float, float, float],
    color: tuple[int, int, int],
    label: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    x1, y1, x2, y2 = bbox_xyxy
    draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
    text_position = (max(0.0, x1), max(0.0, y1 - 12.0))
    draw.text(text_position, label, fill=color, font=font)


def write_review_images(
    *,
    frame_paths: list[str | Path],
    ball_proposals: list[ProposalBox],
    hoop_rows: list[HoopObservation],
    output_dir: str | Path,
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ball_by_frame = _best_ball_boxes_by_frame(ball_proposals)
    hoop_by_frame = _hoops_by_frame(hoop_rows)
    font = ImageFont.load_default()
    written_paths: list[Path] = []

    for frame_path in frame_paths:
        frame_path = Path(frame_path)
        frame_idx = _frame_idx_from_path(frame_path)
        image = Image.open(frame_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        ball = ball_by_frame.get(frame_idx)
        hoop = hoop_by_frame.get(frame_idx)
        if hoop is not None:
            _draw_labeled_box(
                draw=draw,
                bbox_xyxy=hoop.bbox_xyxy,
                color=HOOP_COLOR,
                label=f"hoop {hoop.conf:.2f}",
                font=font,
            )
        if ball is not None:
            _draw_labeled_box(
                draw=draw,
                bbox_xyxy=ball.bbox_xyxy,
                color=BALL_COLOR,
                label=f"ball {ball.conf:.2f}",
                font=font,
            )

        status = f"frame {frame_idx} hoop={'ok' if hoop is not None else 'none'} ball={'ok' if ball is not None else 'none'}"
        draw.text((8, 8), status, fill=TEXT_COLOR, font=font)

        output_path = output_dir / f"{frame_idx:06d}.png"
        image.save(output_path)
        written_paths.append(output_path)

    return written_paths
