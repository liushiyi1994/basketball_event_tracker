from src.eval.detector_metrics import score_ball_run, score_hoop_run
from src.eval.detector_report import choose_winners, write_selection_config
from src.io.config import load_config
from src.io.jsonl import read_json
from src.io.schema import BallObservation, HoopObservation


def test_detector_scores_and_selection_config(tmp_path):
    ball_rows = [
        BallObservation(video_id="demo", frame_idx=1, x=10.0, y=10.0, conf=0.9, source="detected"),
        BallObservation(video_id="demo", frame_idx=2, x=14.0, y=12.0, conf=0.9, source="linked"),
        BallObservation(video_id="demo", frame_idx=3, x=None, y=None, conf=0.0, source="missing"),
    ]
    hoop_rows = [
        HoopObservation(video_id="demo", frame_idx=1, bbox_xyxy=(50.0, 100.0, 70.0, 110.0), conf=0.9, source="stabilized"),
        HoopObservation(video_id="demo", frame_idx=2, bbox_xyxy=(51.0, 100.0, 71.0, 110.0), conf=0.9, source="stabilized"),
    ]

    ball_score = score_ball_run(ball_rows, runtime_seconds=0.25)
    hoop_score = score_hoop_run(hoop_rows, runtime_seconds=0.10)
    winners = choose_winners(
        ball_runs=[{"name": "yolo26_s", "score": ball_score}],
        hoop_runs=[{"name": "yolo26_s_control", "score": hoop_score}],
    )

    selection_path = tmp_path / "detector_selected.json"
    write_selection_config(
        selection_path,
        winners,
        {
            "ball": {
                "name": "yolo26_s",
                "runner": ["python", "tools/detectors/run_ultralytics_predict.py"],
                "model_path": "models/ball/candidate_yolo26_s.pt",
                "class_names": ["sports ball"],
            },
            "hoop": {
                "name": "yolo26_s_control",
                "runner": ["python", "tools/detectors/run_ultralytics_predict.py"],
                "model_path": "models/hoop/candidate_yolo26_s.pt",
                "class_names": ["sports ball"],
            },
        },
        load_config("configs/detector_bakeoff.yaml")["detectors"],
    )

    saved = read_json(selection_path)
    assert winners["ball"] == "yolo26_s"
    assert winners["hoop"] == "yolo26_s_control"
    assert saved["detectors"]["selected"]["ball"] == "yolo26_s"
    assert saved["detectors"]["candidates"]["ball"][0]["name"] == "yolo26_s"
    assert saved["detectors"]["ball"]["max_gap_frames"] == 3
