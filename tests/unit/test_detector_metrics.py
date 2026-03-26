from math import isclose
from pathlib import Path

from src.eval.detector_metrics import score_ball_run, score_hoop_run
from src.eval.detector_report import choose_winners, write_selection_config
from src.io.jsonl import read_json
from src.io.schema import BallObservation, HoopObservation


def test_detector_scores_and_selection_config():
    ball_rows = [
        BallObservation(video_id="demo", frame_idx=1, x=10.0, y=10.0, conf=0.9, source="detected"),
        BallObservation(video_id="demo", frame_idx=2, x=14.0, y=12.0, conf=0.9, source="linked"),
        BallObservation(video_id="demo", frame_idx=3, x=None, y=None, conf=0.1, source="missing"),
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

    selection_path = Path(".detector_selected_test.json")
    try:
        write_selection_config(
            selection_path,
            winners,
            {
                "ball": {
                    "name": "yolo26_s",
                    "runner": ["python", "tools/detectors/run_ultralytics_predict.py"],
                    "model_path": "models/ball/candidate_yolo26_s.pt",
                },
                "hoop": {
                    "name": "yolo26_s_control",
                    "runner": ["python", "tools/detectors/run_ultralytics_predict.py"],
                    "model_path": "models/hoop/candidate_yolo26_s.pt",
                },
            },
        )

        assert isclose(ball_score["coverage"], 2 / 3)
        assert isclose(ball_score["continuity"], 2 / 3)
        assert ball_score["runtime_seconds"] == 0.25
        assert isclose(ball_score["weighted_score"], 0.6133333333333333)
        assert hoop_score["coverage"] == 1.0
        assert isclose(hoop_score["jitter"], 0.5)
        assert hoop_score["runtime_seconds"] == 0.10
        assert isclose(hoop_score["weighted_score"], 0.99)
        assert winners == {"ball": "yolo26_s", "hoop": "yolo26_s_control"}

        saved = read_json(selection_path)
        assert saved["backends"] == {"ball": "selected_ball_backend", "hoop": "selected_hoop_backend"}
        assert saved["detectors"]["selected"]["ball"] == "yolo26_s"
        assert saved["detectors"]["selected"]["hoop"] == "yolo26_s_control"
        assert saved["detectors"]["winner_details"]["ball"]["model_path"] == "models/ball/candidate_yolo26_s.pt"
        assert saved["detectors"]["winner_details"]["hoop"]["runner"] == [
            "python",
            "tools/detectors/run_ultralytics_predict.py",
        ]
    finally:
        if selection_path.exists():
            selection_path.unlink()
