from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection


def _frame_idx_from_path(frame_path: str) -> int:
    return int(Path(frame_path).stem)


def main() -> int:
    payload = json.load(sys.stdin)
    model_path = Path(payload["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"RT-DETRv2 model not found: {model_path}")

    device = str(payload.get("device", "cpu"))
    allowed_labels = set(payload.get("class_names", []))
    backend_name = model_path.stem
    source = f"rtdetrv2:{model_path.name}"
    processor = AutoImageProcessor.from_pretrained(str(model_path), local_files_only=True)
    model = RTDetrV2ForObjectDetection.from_pretrained(str(model_path), local_files_only=True).to(device)
    model.eval()
    rows = []
    for frame_path in payload.get("frame_paths", []):
        frame_idx = _frame_idx_from_path(frame_path)
        with Image.open(frame_path) as image_handle:
            image = image_handle.convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        detections = processor.post_process_object_detection(
            outputs,
            threshold=0.0,
            target_sizes=torch.tensor([image.size[::-1]]),
        )[0]
        for bbox, score, label_id in zip(
            detections["boxes"].tolist(),
            detections["scores"].tolist(),
            detections["labels"].tolist(),
            strict=False,
        ):
            label = str(model.config.id2label[int(label_id)])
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
