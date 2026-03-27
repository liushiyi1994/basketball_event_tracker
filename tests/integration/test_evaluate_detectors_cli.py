import yaml

from src.cli.evaluate_detectors import main
from src.detectors.registry import build_ball_detector, build_hoop_detector
from src.io.config import load_config
from src.io.jsonl import read_json


def test_evaluate_detectors_cli_writes_summary_and_selection(tmp_path):
    output_dir = tmp_path / "bakeoff"
    config_path = tmp_path / "detector_bakeoff.yaml"
    config = load_config("configs/detector_bakeoff.yaml")

    for label, candidates in [
        ("sports ball", config["detectors"]["candidates"]["ball"]),  # type: ignore[index]
        ("sports ball", config["detectors"]["candidates"]["hoop"]),  # type: ignore[index]
    ]:
        for candidate in candidates:
            candidate["runner"] = ["python", "tests/fixtures/detectors/mock_runner.py", "--label", label]
            candidate["model_path"] = "tests/fixtures/synthetic/video_stub.mp4"

    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    exit_code = main(
        [
            "--video",
            "tests/fixtures/synthetic/video_stub.mp4",
            "--config",
            str(config_path),
            "--manifest",
            "tests/fixtures/detectors/bakeoff_manifest.json",
            "--output",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "detector_selected.json").exists()
    assert (output_dir / "review" / "yolo26_s_control" / "000001.png").exists()
    assert (output_dir / "review" / "yoloe26_s_hoop" / "000001.png").exists()
    assert (output_dir / "review" / "roboflow_basketball_hoop_jsf_2" / "000001.png").exists()
    assert (output_dir / "review" / "roboflow_basketball_players_fy4c2_25" / "000001.png").exists()

    summary = read_json(output_dir / "summary.json")
    assert "ball" in summary
    assert "hoop" in summary
    assert {item["name"] for item in summary["ball"]} == {"yolo26_s", "rtdetrv2_s"}
    assert {item["name"] for item in summary["hoop"]} == {
        "yolo26_s_control",
        "yoloe26_s_hoop",
        "roboflow_basketball_hoop_jsf_2",
        "roboflow_basketball_players_fy4c2_25",
    }
    assert summary["ball"][0]["name"] in {"yolo26_s", "rtdetrv2_s"}

    selected_config = load_config(output_dir / "detector_selected.json")
    assert build_ball_detector(selected_config).name == summary["ball"][0]["name"]
    assert build_hoop_detector(selected_config).name == summary["hoop"][0]["name"]
