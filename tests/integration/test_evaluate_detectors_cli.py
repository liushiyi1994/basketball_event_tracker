from src.cli.evaluate_detectors import main
from src.io.jsonl import read_json


def test_evaluate_detectors_cli_writes_summary_and_selection(tmp_path):
    output_dir = tmp_path / "bakeoff"

    exit_code = main(
        [
            "--video",
            "tests/fixtures/synthetic/video_stub.mp4",
            "--config",
            "configs/detector_bakeoff.yaml",
            "--manifest",
            "tests/fixtures/detectors/bakeoff_manifest.json",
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
