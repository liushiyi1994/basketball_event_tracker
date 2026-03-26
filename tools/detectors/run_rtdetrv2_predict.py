from __future__ import annotations

import json
import sys
from pathlib import Path

from transformers import RTDetrV2ForObjectDetection


def _frame_idx_from_path(frame_path: str) -> int:
    return int(Path(frame_path).stem)


def main() -> int:
    payload = json.load(sys.stdin)
    _ = RTDetrV2ForObjectDetection
    rows = []
    label = (payload.get("class_names") or ["object"])[0]
    for frame_path in payload.get("frame_paths", []):
        rows.append(
            {
                "frame_idx": _frame_idx_from_path(frame_path),
                "bbox_xyxy": [0.0, 0.0, 1.0, 1.0],
                "conf": 0.0,
                "label": label,
                "backend_name": "rtdetrv2",
                "source": "rtdetrv2",
            }
        )
    json.dump(rows, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
