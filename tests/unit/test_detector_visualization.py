from pathlib import Path

from PIL import Image

from src.detectors.types import ProposalBox
from src.eval.detector_visualization import write_review_images
from src.io.schema import HoopObservation


def test_write_review_images_draws_ball_and_hoop_boxes(tmp_path):
    frame_path = tmp_path / "000001.png"
    Image.new("RGB", (64, 64), "white").save(frame_path)
    output_dir = tmp_path / "review"

    written = write_review_images(
        frame_paths=[frame_path],
        ball_proposals=[
            ProposalBox(
                frame_idx=1,
                bbox_xyxy=(5.0, 5.0, 20.0, 20.0),
                conf=0.9,
                label="ball",
                backend_name="mock_ball",
                source="mock",
            )
        ],
        hoop_rows=[
            HoopObservation(
                video_id="demo",
                frame_idx=1,
                bbox_xyxy=(30.0, 10.0, 50.0, 30.0),
                conf=0.8,
                source="stabilized",
            )
        ],
        output_dir=output_dir,
    )

    assert written == [output_dir / "000001.png"]
    rendered = Image.open(written[0])
    assert rendered.getpixel((5, 5)) != (255, 255, 255)
    assert rendered.getpixel((30, 10)) != (255, 255, 255)
