from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from pathlib import Path

for env_name in (
    "PALIGEMMA_ENABLED",
    "FLORENCE2_ENABLED",
    "QWEN_2_5_ENABLED",
    "QWEN_3_ENABLED",
    "CORE_MODEL_SAM_ENABLED",
    "CORE_MODEL_SAM2_ENABLED",
    "CORE_MODEL_SAM3_ENABLED",
    "CORE_MODEL_GAZE_ENABLED",
    "SMOLVLM2_ENABLED",
    "DEPTH_ESTIMATION_ENABLED",
    "MOONDREAM2_ENABLED",
    "CORE_MODEL_TROCR_ENABLED",
    "CORE_MODEL_GROUNDINGDINO_ENABLED",
    "CORE_MODEL_YOLO_WORLD_ENABLED",
    "CORE_MODEL_PE_ENABLED",
):
    os.environ.setdefault(env_name, "false")

from inference import get_model


def _frame_idx_from_path(frame_path: str) -> int:
    return int(Path(frame_path).stem)


def _prediction_bbox_xyxy(prediction) -> list[float]:
    half_width = float(prediction.width) / 2.0
    half_height = float(prediction.height) / 2.0
    center_x = float(prediction.x)
    center_y = float(prediction.y)
    return [
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    ]


def main() -> int:
    payload = json.load(sys.stdin)
    model_id = str(payload["model_path"])
    allowed_labels = set(payload["class_names"])
    backend_name = model_id.replace("/", "_")
    source = f"roboflow:{model_id}"
    with contextlib.redirect_stdout(io.StringIO()):
        model = get_model(model_id=model_id, api_key=os.environ.get("ROBOFLOW_API_KEY", "offline-cache"))
    rows = []
    for frame_path in payload["frame_paths"]:
        frame_idx = _frame_idx_from_path(frame_path)
        normalized_frame_path = Path(frame_path).resolve().as_posix()
        with contextlib.redirect_stdout(io.StringIO()):
            responses = model.infer(normalized_frame_path, confidence=0.0)
        if not isinstance(responses, list):
            responses = [responses]
        for response in responses:
            for prediction in response.predictions:
                label = str(prediction.class_name)
                if label not in allowed_labels:
                    continue
                rows.append(
                    {
                        "frame_idx": frame_idx,
                        "bbox_xyxy": _prediction_bbox_xyxy(prediction),
                        "conf": float(prediction.confidence),
                        "label": label,
                        "backend_name": backend_name,
                        "source": source,
                    }
                )
    json.dump(rows, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
