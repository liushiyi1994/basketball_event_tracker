from pathlib import Path

from src.detectors.types import DetectorDiagnostics
from src.export.writer import write_detector_diagnostics, write_hoop_tracks
from src.io.config import load_config
from src.io.jsonl import read_json, read_jsonl
from src.io.schema import HoopObservation


def test_detector_config_and_artifact_writers_round_trip(tmp_path):
    config = load_config(Path("configs/detector_bakeoff.yaml"))

    assert config["detectors"]["mode"] == "off_the_shelf"
    assert config["detectors"]["device"] == "cuda"
    assert config["detectors"]["evaluation"]["manifest_path"] == "tests/fixtures/detectors/bakeoff_manifest.json"

    hoops = [
        HoopObservation(video_id="demo", frame_idx=1, bbox_xyxy=(10.0, 20.0, 30.0, 40.0), conf=0.9, source="stabilized"),
        HoopObservation(video_id="demo", frame_idx=2, bbox_xyxy=(10.0, 20.0, 30.0, 40.0), conf=0.9, source="stabilized"),
    ]
    diagnostics = DetectorDiagnostics(
        stage="hoop",
        backend_name="mock_hoop",
        status="ok",
        model_path="models/hoop/mock.pt",
        device="cuda",
        proposal_count=6,
        accepted_count=2,
        gap_count=0,
        rejection_counts={"low_conf": 4},
        notes=["dominant cluster selected"],
    )

    output_dir = tmp_path / "run"
    write_hoop_tracks(output_dir, hoops)
    write_detector_diagnostics(output_dir, diagnostics.to_dict())

    assert read_jsonl(output_dir / "hoop_tracks.jsonl")[0]["source"] == "stabilized"
    saved = read_json(output_dir / "detector_diagnostics.json")
    assert saved["backend_name"] == "mock_hoop"
    assert saved["rejection_counts"]["low_conf"] == 4
