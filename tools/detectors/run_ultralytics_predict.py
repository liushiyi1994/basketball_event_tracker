from __future__ import annotations

import json
import sys

from ultralytics import YOLO


def main() -> int:
    payload = json.load(sys.stdin)
    _ = YOLO(payload["model_path"])
    json.dump([], sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
