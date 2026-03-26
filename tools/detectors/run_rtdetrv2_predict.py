from __future__ import annotations

import json
import sys

from transformers import RTDetrV2ForObjectDetection


def main() -> int:
    payload = json.load(sys.stdin)
    _ = RTDetrV2ForObjectDetection.from_pretrained(payload["model_path"])
    json.dump([], sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
