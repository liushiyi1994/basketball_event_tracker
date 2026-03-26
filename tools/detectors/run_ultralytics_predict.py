from __future__ import annotations

import json
import sys
from pathlib import Path

from ultralytics import YOLO


def _frame_idx_from_path(frame_path: str) -> int:
    return int(Path(frame_path).stem)


def main() -> int:
    payload = json.load(sys.stdin)
    model_path = Path(payload["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Ultralytics model not found: {model_path}")

    allowed_labels = set(payload.get("class_names", []))
    backend_name = model_path.stem
    source = f"ultralytics:{model_path.name}"
    model = YOLO(str(model_path))
    rows = []
    for frame_path in payload.get("frame_paths", []):
        frame_idx = _frame_idx_from_path(frame_path)
        results = model.predict(
            source=frame_path,
            conf=0.0,
            verbose=False,
            device=str(payload.get("device", "cpu")),
        )
        for result in results:
            if result.boxes is None:
                continue
            names = result.names
            for bbox, score, cls_idx in zip(
                result.boxes.xyxy.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.cls.tolist(),
                strict=False,
            ):
                label = names[int(cls_idx)]
                if label not in allowed_labels:
                    continue
                rows.append(
                    {
                        "frame_idx": frame_idx,
                        "bbox_xyxy": [float(value) for value in bbox],
                        "conf": float(score),
                        "label": label,
                        "backend_name": backend_name,
                        "source": source,
                    }
                )
    json.dump(rows, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
