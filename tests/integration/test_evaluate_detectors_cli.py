from pathlib import Path

from src.cli.evaluate_detectors import main
from src.io.jsonl import read_json


FIXTURE_VIDEO = Path("tests/fixtures/synthetic/video_stub.mp4")
FIXTURE_CONFIG = Path("configs/detector_bakeoff.yaml")
FIXTURE_MANIFEST = Path("tests/fixtures/detectors/bakeoff_manifest.json")


def test_evaluate_detectors_cli_writes_summary_and_selection():
    output_dir = Path("tmp_evaluate_detectors_cli")

    exit_code = main(
        [
            "--video",
            str(FIXTURE_VIDEO),
            "--config",
            str(FIXTURE_CONFIG),
            "--manifest",
            str(FIXTURE_MANIFEST),
            "--output",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "detector_selected.json").exists()

    summary = read_json(output_dir / "summary.json")
    assert "ball" in summary
    assert "hoop" in summary
    assert summary["ball"][0]["name"] in {"yolo26_s", "rtdetrv2_s"}
