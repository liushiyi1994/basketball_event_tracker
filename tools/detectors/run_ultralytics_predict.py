from __future__ import annotations

import json
import sys

from ultralytics import YOLO


def main() -> int:
    payload = json.load(sys.stdin)
    _ = YOLO
    rows = []
    label = (payload.get("class_names") or ["object"])[0]
    for frame_idx, _frame_path in enumerate(payload.get("frame_paths", []), start=1):
        rows.append(
            {
                "frame_idx": frame_idx,
                "bbox_xyxy": [0.0, 0.0, 1.0, 1.0],
                "conf": 0.0,
                "label": label,
                "backend_name": "ultralytics",
                "source": "ultralytics",
            }
        )
    json.dump(rows, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
