from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    return parser


def _frame_idx_from_path(frame_path: str) -> int:
    return int(Path(frame_path).stem)


def main() -> int:
    args = build_parser().parse_args()
    payload = json.load(sys.stdin)
    rows = []
    for frame_path in payload.get("frame_paths", []):
        rows.append(
            {
                "frame_idx": _frame_idx_from_path(frame_path),
                "bbox_xyxy": [10.0, 20.0, 30.0, 40.0],
                "conf": 0.9,
                "label": args.label,
                "backend_name": "mock_runner",
                "source": "mock",
            }
        )
    json.dump(rows, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
