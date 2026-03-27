from pathlib import Path

from src.detectors.errors import DetectorError, DetectorInitError, DetectorRuntimeError, DetectorSelectionError
from src.detectors.types import DetectorDiagnostics, ProposalBox
from src.export.writer import write_detector_diagnostics, write_hoop_tracks
from src.io.config import load_config
from src.io.jsonl import read_json, read_jsonl
from src.io.schema import HoopObservation


def test_detector_config_and_artifact_writers_round_trip(tmp_path):
    default_config = load_config(Path("configs/default.yaml"))
    config = load_config(Path("configs/detector_bakeoff.yaml"))

    assert default_config["detectors"]["mode"] == "synthetic"
    assert default_config["detectors"]["device"] == "cpu"
    assert config["detectors"]["mode"] == "off_the_shelf"
    assert config["detectors"]["device"] == "cuda"
    assert config["detectors"]["evaluation"]["manifest_path"] == "tests/fixtures/detectors/bakeoff_manifest.json"
    assert config["detectors"]["candidates"]["ball"][0]["name"] == "yolo26_s"
    assert config["detectors"]["candidates"]["hoop"][0]["name"] == "yolo26_s_control"
    assert config["detectors"]["candidates"]["hoop"][0]["class_names"] == ["sports ball"]
    assert config["detectors"]["candidates"]["hoop"][1]["name"] == "yoloe26_s_hoop"
    assert config["detectors"]["candidates"]["hoop"][1]["class_names"] == ["ring"]
    assert config["detectors"]["candidates"]["hoop"][2]["name"] == "roboflow_basketball_hoop_jsf_2"
    assert config["detectors"]["candidates"]["hoop"][2]["class_names"] == ["hoop"]
    assert config["detectors"]["candidates"]["hoop"][3]["name"] == "roboflow_basketball_players_fy4c2_25"
    assert config["detectors"]["candidates"]["hoop"][3]["class_names"] == ["Hoop"]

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


def test_detector_types_and_error_contracts_exist():
    proposal = ProposalBox(
        frame_idx=7,
        bbox_xyxy=(11.0, 21.0, 31.0, 41.0),
        conf=0.85,
        label="hoop",
        backend_name="mock_backend",
        source="mock_source",
    )

    assert proposal.to_dict() == {
        "frame_idx": 7,
        "bbox_xyxy": [11.0, 21.0, 31.0, 41.0],
        "conf": 0.85,
        "label": "hoop",
        "backend_name": "mock_backend",
        "source": "mock_source",
    }

    init_error = DetectorInitError("init failed")
    runtime_error = DetectorRuntimeError("runtime failed")
    selection_error = DetectorSelectionError("selection failed")

    assert isinstance(init_error, DetectorError)
    assert isinstance(runtime_error, DetectorError)
    assert isinstance(selection_error, DetectorError)
    assert str(init_error) == "init failed"
    assert str(runtime_error) == "runtime failed"
    assert str(selection_error) == "selection failed"
