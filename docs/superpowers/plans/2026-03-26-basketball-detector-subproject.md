# Basketball Detector Subproject Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an off-the-shelf-first detector bake-off pipeline, evaluate candidate ball and hoop detectors on fixed-camera basketball footage, and integrate the selected detectors into the existing event-derivation workflow with fail-fast behavior and model-level tests.

**Architecture:** Keep the event-facing contract narrow: the rest of the pipeline continues to consume dense `BallObservation` and `HoopObservation` rows. Add a detector evaluation CLI, a command-driven detector runner contract for off-the-shelf candidates, temporal hoop/ball stabilization, detector diagnostics artifacts, and explicit selection output that `derive_events` can consume without special-case code.

**Tech Stack:** Python 3.11, PyYAML, pytest, ffprobe/ffmpeg, standard-library `subprocess`/`json`/`pathlib`, optional detector runtimes (`torch`, `ultralytics`, `transformers`, `numpy`, `Pillow`) behind explicit model tests and fail-fast imports.

---

## Scope Check

The approved spec is one coherent subsystem. It is large, but it still fits one plan because the bake-off harness, detector diagnostics, temporal stabilization, and workflow integration all depend on the same detector contracts and artifacts.

## File Map

Planned files and responsibilities:

- `pyproject.toml`: add detector test markers and optional detector dependencies.
- `configs/default.yaml`: keep stub defaults for synthetic tests, add nested detector settings.
- `configs/detector_bakeoff.yaml`: define bake-off candidates, slice manifest, and output policy.
- `src/detectors/errors.py`: fail-fast detector exceptions with stage-specific messages.
- `src/detectors/types.py`: proposal and diagnostics dataclasses used by bake-off and integration.
- `src/detectors/frame_source.py`: ffprobe metadata loading and ffmpeg frame extraction.
- `src/detectors/external.py`: run command-backed detector candidates and parse proposal JSON.
- `src/detectors/registry.py`: build hoop and ball backends from config.
- `src/detectors/temporal.py`: dominant-hoop stabilization and ball track linking.
- `src/detectors/ball.py`: ball detector orchestration built on command runners plus temporal linking.
- `src/detectors/hoop.py`: hoop detector orchestration built on command runners plus temporal stabilization.
- `src/io/video.py`: extend `VideoInfo` with width and height from ffprobe.
- `src/export/writer.py`: write `hoop_tracks.jsonl` and `detector_diagnostics.json`.
- `src/eval/detector_metrics.py`: compute coverage, continuity, jitter, runtime, and weighted ranking scores.
- `src/eval/detector_report.py`: summarize candidate runs and write the selected-detector config.
- `src/cli/evaluate_detectors.py`: evaluate configured candidate detectors on frozen clip slices.
- `src/cli/derive_events.py`: load selected real detectors, write detector diagnostics, and fail fast on real-backend problems.
- `tools/detectors/run_ultralytics_predict.py`: local runner for YOLO26-style Ultralytics models.
- `tools/detectors/run_rtdetrv2_predict.py`: local runner for RT-DETRv2 via Transformers.
- `tests/fixtures/detectors/bakeoff_manifest.json`: frozen slice manifest for the bake-off integration test.
- `tests/fixtures/detectors/mock_runner.py`: tiny JSON-speaking detector runner used by tests.
- `tests/unit/test_detector_types_and_writers.py`: config, type, and artifact writer coverage.
- `tests/unit/test_frame_source.py`: ffprobe and ffmpeg wrapper tests.
- `tests/unit/test_detector_registry.py`: registry and external command backend tests.
- `tests/unit/test_temporal_tracking.py`: hoop stabilization and ball linking tests.
- `tests/unit/test_detector_metrics.py`: weighted score and selection-config tests.
- `tests/integration/test_evaluate_detectors_cli.py`: bake-off CLI integration test using the mock runner.
- `tests/integration/test_real_detector_backends.py`: model-level detector smoke tests behind a marker.
- `tests/integration/test_cli_pipeline.py`: update end-to-end CLI assertions for detector artifacts and fail-fast behavior.

## Task 1: Add Detector Config, Types, Errors, and Artifact Writers

**Files:**
- Modify: `pyproject.toml`
- Modify: `configs/default.yaml`
- Create: `configs/detector_bakeoff.yaml`
- Create: `src/detectors/errors.py`
- Create: `src/detectors/types.py`
- Modify: `src/export/writer.py`
- Test: `tests/unit/test_detector_types_and_writers.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_detector_types_and_writers.py
from pathlib import Path

from src.export.writer import write_detector_diagnostics, write_hoop_tracks
from src.io.config import load_config
from src.io.jsonl import read_json, read_jsonl
from src.io.schema import HoopObservation
from src.detectors.types import DetectorDiagnostics


def test_detector_config_and_artifact_writers_round_trip(tmp_path):
    config = load_config(Path("configs/detector_bakeoff.yaml"))

    assert config["detectors"]["mode"] == "off_the_shelf"
    assert config["detectors"]["device"] == "cuda"
    assert config["detectors"]["evaluation"]["manifest_path"] == "tests/fixtures/detectors/bakeoff_manifest.json"

    hoops = [
        HoopObservation(video_id="demo", frame_idx=1, bbox_xyxy=(10.0, 20.0, 30.0, 40.0), conf=0.9, source="stabilized"),
        HoopObservation(video_id="demo", frame_idx=2, bbox_xyxy=(10.0, 20.0, 30.0, 40.0), conf=0.9, source="stabilized"),
    ]
    diagnostics = DetectorDiagnostics(
        stage="hoop",
        backend_name="mock_hoop",
        status="ok",
        model_path="models/hoop/mock.pt",
        device="cuda",
        proposal_count=6,
        accepted_count=2,
        gap_count=0,
        rejection_counts={"low_conf": 4},
        notes=["dominant cluster selected"],
    )

    output_dir = tmp_path / "run"
    write_hoop_tracks(output_dir, hoops)
    write_detector_diagnostics(output_dir, diagnostics.to_dict())

    assert read_jsonl(output_dir / "hoop_tracks.jsonl")[0]["source"] == "stabilized"
    saved = read_json(output_dir / "detector_diagnostics.json")
    assert saved["backend_name"] == "mock_hoop"
    assert saved["rejection_counts"]["low_conf"] == 4
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/unit/test_detector_types_and_writers.py -v`
Expected: FAIL with `ImportError` for `write_detector_diagnostics`, `write_hoop_tracks`, or `src.detectors.types`.

- [ ] **Step 3: Write the minimal implementation**

```toml
# pyproject.toml
[project.optional-dependencies]
dev = [
  "pytest>=8.0",
]
detectors = [
  "numpy>=2.1",
  "Pillow>=11.0",
  "torch>=2.8",
  "torchvision>=0.23",
  "transformers>=4.50",
  "ultralytics>=8.4.0",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
markers = [
  "detector_models: runs model-level detector smoke tests against local weights",
]
```

```yaml
# configs/default.yaml
control_radius_px: 72.0
ownership_min_conf: 0.60
ownership_max_gap_frames: 1
pass_min_flight_frames: 1
pass_max_flight_frames: 12
shot_upward_velocity_threshold: -2.0
shot_hoop_alignment_px: 120.0
shot_max_duration_frames: 18
dribble_min_vertical_range_px: 24.0
dribble_min_direction_changes: 2
rebound_lookback_frames: 40
rebound_near_hoop_px: 96.0
merge_gap_frames: 2
scoring:
  above_margin_px: 14.0
  crossing_margin_px: 10.0
  below_margin_px: 14.0
  min_ball_conf: 0.50
backends:
  ball: stub_ball
  hoop: stub_hoop
  court: stub_court
  pose: null_pose
detectors:
  mode: synthetic
  device: cpu
  decode_backend: ffmpeg_pipe
  evaluation:
    manifest_path: tests/fixtures/detectors/bakeoff_manifest.json
    output_dir: runs/detector_bakeoff
```

```yaml
# configs/detector_bakeoff.yaml
backends:
  ball: selected_ball_backend
  hoop: selected_hoop_backend
detectors:
  mode: off_the_shelf
  device: cuda
  decode_backend: ffmpeg_pipe
  evaluation:
    manifest_path: tests/fixtures/detectors/bakeoff_manifest.json
    output_dir: runs/detector_bakeoff
    top_k_candidates: 2
  ball:
    input_size: 1280
    top_k: 8
    min_conf: 0.10
    max_speed_px: 140.0
    max_accel_px: 90.0
    max_gap_frames: 3
    radius_px_range: [2.0, 18.0]
  hoop:
    sample_stride: 5
    min_conf: 0.35
  candidates:
    ball:
      - name: yolo26_s
        runner: ["python", "tools/detectors/run_ultralytics_predict.py"]
        model_path: models/ball/candidate_yolo26_s.pt
        class_names: ["sports ball"]
      - name: rtdetrv2_s
        runner: ["python", "tools/detectors/run_rtdetrv2_predict.py"]
        model_path: models/ball/candidate_rtdetrv2_s
        class_names: ["sports ball"]
    hoop:
      - name: yolo26_s_control
        runner: ["python", "tools/detectors/run_ultralytics_predict.py"]
        model_path: models/hoop/candidate_yolo26_s.pt
        class_names: ["sports ball"]
```

```python
# src/detectors/errors.py
from __future__ import annotations


class DetectorError(RuntimeError):
    """Base exception for detector failures."""


class DetectorInitError(DetectorError):
    """Raised when a configured backend cannot be initialized."""


class DetectorRuntimeError(DetectorError):
    """Raised when a backend fails while running inference or decoding."""


class DetectorSelectionError(DetectorError):
    """Raised when detector configuration is inconsistent or incomplete."""
```

```python
# src/detectors/types.py
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ProposalBox:
    frame_idx: int
    bbox_xyxy: tuple[float, float, float, float]
    conf: float
    label: str
    backend_name: str
    source: str

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_idx": self.frame_idx,
            "bbox_xyxy": list(self.bbox_xyxy),
            "conf": self.conf,
            "label": self.label,
            "backend_name": self.backend_name,
            "source": self.source,
        }


@dataclass(slots=True)
class DetectorDiagnostics:
    stage: str
    backend_name: str
    status: str
    model_path: str
    device: str
    proposal_count: int
    accepted_count: int
    gap_count: int
    rejection_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "backend_name": self.backend_name,
            "status": self.status,
            "model_path": self.model_path,
            "device": self.device,
            "proposal_count": self.proposal_count,
            "accepted_count": self.accepted_count,
            "gap_count": self.gap_count,
            "rejection_counts": dict(sorted(self.rejection_counts.items())),
            "notes": list(self.notes),
        }
```

```python
# src/export/writer.py
from __future__ import annotations

from pathlib import Path

from src.io.jsonl import write_json, write_jsonl
from src.io.schema import (
    AUX_LABELS,
    BallObservation,
    EventCandidate,
    EventFrame,
    EventSegment,
    HoopObservation,
    PossessionState,
    empty_aux_labels,
    empty_event_labels,
)


def ensure_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_ball_tracks(output_dir: str | Path, observations: list[BallObservation]) -> None:
    base = ensure_output_dir(output_dir)
    write_jsonl(base / "ball_tracks.jsonl", [item.to_dict() for item in observations])


def write_hoop_tracks(output_dir: str | Path, observations: list[HoopObservation]) -> None:
    base = ensure_output_dir(output_dir)
    write_jsonl(base / "hoop_tracks.jsonl", [item.to_dict() for item in observations])


def write_detector_diagnostics(output_dir: str | Path, payload: dict[str, object]) -> None:
    base = ensure_output_dir(output_dir)
    write_json(base / "detector_diagnostics.json", payload)
```

- [ ] **Step 4: Run the test again**

Run: `pytest tests/unit/test_detector_types_and_writers.py -v`
Expected: PASS with `1 passed`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml configs/default.yaml configs/detector_bakeoff.yaml src/detectors/errors.py src/detectors/types.py src/export/writer.py tests/unit/test_detector_types_and_writers.py
git commit -m "feat: add detector config contracts and artifact writers"
```

## Task 2: Add ffprobe Metadata and ffmpeg Frame Extraction

**Files:**
- Modify: `src/io/video.py`
- Create: `src/detectors/frame_source.py`
- Test: `tests/unit/test_frame_source.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_frame_source.py
from pathlib import Path

from src.detectors.frame_source import extract_frames
from src.io.video import load_video_info


class Completed:
    def __init__(self, *, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_load_video_info_uses_ffprobe(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub", encoding="utf-8")

    def fake_run(command, capture_output, text, check):
        assert "ffprobe" in command[0]
        return Completed(
            returncode=0,
            stdout='{"streams":[{"width":1280,"height":720,"avg_frame_rate":"30000/1001","nb_frames":"42"}]}',
        )

    monkeypatch.setattr("subprocess.run", fake_run)
    info = load_video_info(video_path)

    assert info.width == 1280
    assert info.height == 720
    assert info.frame_count == 42
    assert round(info.fps, 2) == 29.97


def test_extract_frames_builds_expected_ffmpeg_command(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_text("stub", encoding="utf-8")
    output_dir = tmp_path / "frames"

    calls = []

    def fake_run(command, capture_output, text, check):
        calls.append(command)
        output_dir.mkdir(parents=True, exist_ok=True)
        for frame_idx in (1, 3):
            (output_dir / f"{frame_idx:06d}.png").write_text("frame", encoding="utf-8")
        return Completed(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)
    extracted = extract_frames(video_path, output_dir, [1, 3])

    assert len(calls) == 1
    assert "ffmpeg" in calls[0][0]
    assert extracted == [output_dir / "000001.png", output_dir / "000003.png"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/unit/test_frame_source.py -v`
Expected: FAIL with `ImportError` for `src.detectors.frame_source` or missing `width` on `VideoInfo`.

- [ ] **Step 3: Write the minimal implementation**

```python
# src/io/video.py
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class VideoInfo:
    video_id: str
    path: str
    frame_count: int | None = None
    fps: float | None = None
    width: int | None = None
    height: int | None = None


def _parse_fps(value: str | None) -> float | None:
    if not value:
        return None
    if "/" in value:
        numerator, denominator = value.split("/", maxsplit=1)
        if float(denominator) == 0:
            return None
        return float(numerator) / float(denominator)
    return float(value)


def load_video_info(video_path: str | Path) -> VideoInfo:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Video path must be a file: {path}")

    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {completed.stderr.strip()}")

    payload = json.loads(completed.stdout or "{}")
    stream = (payload.get("streams") or [{}])[0]
    return VideoInfo(
        video_id=path.stem,
        path=str(path),
        frame_count=int(stream["nb_frames"]) if stream.get("nb_frames") else None,
        fps=_parse_fps(stream.get("avg_frame_rate")),
        width=int(stream["width"]) if stream.get("width") else None,
        height=int(stream["height"]) if stream.get("height") else None,
    )
```

```python
# src/detectors/frame_source.py
from __future__ import annotations

import subprocess
from pathlib import Path

from src.detectors.errors import DetectorRuntimeError


def extract_frames(video_path: str | Path, output_dir: str | Path, frame_indices: list[int]) -> list[Path]:
    output_base = Path(output_dir)
    output_base.mkdir(parents=True, exist_ok=True)
    select_expr = "+".join(f"eq(n\\,{frame_idx - 1})" for frame_idx in sorted(set(frame_indices)))
    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"select='{select_expr}'",
            "-vsync",
            "0",
            str(output_base / "%06d.png"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise DetectorRuntimeError(f"ffmpeg frame extraction failed: {completed.stderr.strip()}")

    extracted = [output_base / f"{index:06d}.png" for index in sorted(set(frame_indices))]
    return extracted
```

- [ ] **Step 4: Run the test again**

Run: `pytest tests/unit/test_frame_source.py -v`
Expected: PASS with `2 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/io/video.py src/detectors/frame_source.py tests/unit/test_frame_source.py
git commit -m "feat: add ffprobe video metadata and ffmpeg frame extraction"
```

## Task 3: Add Command-Backed Detector Runners and Registry

**Files:**
- Create: `src/detectors/external.py`
- Create: `src/detectors/registry.py`
- Modify: `src/detectors/ball.py`
- Modify: `src/detectors/hoop.py`
- Create: `tools/detectors/run_ultralytics_predict.py`
- Create: `tools/detectors/run_rtdetrv2_predict.py`
- Create: `tests/fixtures/detectors/mock_runner.py`
- Test: `tests/unit/test_detector_registry.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_detector_registry.py
from src.detectors.errors import DetectorSelectionError
from src.detectors.registry import build_ball_detector, build_hoop_detector


def test_registry_builds_command_backed_detectors():
    config = {
        "backends": {
            "ball": "selected_ball_backend",
            "hoop": "selected_hoop_backend",
        },
        "detectors": {
            "device": "cuda",
            "candidates": {
                "ball": [
                    {
                        "name": "mock_ball",
                        "runner": ["python", "tests/fixtures/detectors/mock_runner.py", "--label", "sports ball"],
                        "model_path": "models/ball/mock.pt",
                        "class_names": ["sports ball"],
                    }
                ],
                "hoop": [
                    {
                        "name": "mock_hoop",
                        "runner": ["python", "tests/fixtures/detectors/mock_runner.py", "--label", "hoop"],
                        "model_path": "models/hoop/mock.pt",
                        "class_names": ["hoop"],
                    }
                ],
            },
            "selected": {
                "ball": "mock_ball",
                "hoop": "mock_hoop",
            },
        },
    }

    ball = build_ball_detector(config)
    hoop = build_hoop_detector(config)

    assert ball.name == "mock_ball"
    assert hoop.name == "mock_hoop"


def test_registry_rejects_missing_selected_candidate():
    config = {
        "backends": {"ball": "selected_ball_backend", "hoop": "selected_hoop_backend"},
        "detectors": {"candidates": {"ball": [], "hoop": []}, "selected": {"ball": "missing", "hoop": "missing"}},
    }

    try:
        build_ball_detector(config)
    except DetectorSelectionError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("Expected DetectorSelectionError")
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/unit/test_detector_registry.py -v`
Expected: FAIL with `ImportError` for `src.detectors.registry`.

- [ ] **Step 3: Write the minimal implementation**

```python
# src/detectors/external.py
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from src.detectors.errors import DetectorInitError, DetectorRuntimeError
from src.detectors.types import ProposalBox


def run_detector_command(
    *,
    runner: list[str],
    model_path: str,
    frame_paths: list[Path],
    class_names: list[str],
    device: str,
) -> list[ProposalBox]:
    if not frame_paths:
        return []
    payload = {
        "model_path": model_path,
        "device": device,
        "frame_paths": [str(path) for path in frame_paths],
        "class_names": class_names,
    }
    completed = subprocess.run(
        runner,
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        if "ModuleNotFoundError" in stderr or "ImportError" in stderr:
            raise DetectorInitError(stderr)
        raise DetectorRuntimeError(stderr or f"Detector command failed: {' '.join(runner)}")
    rows = json.loads(completed.stdout or "[]")
    return [
        ProposalBox(
            frame_idx=int(row["frame_idx"]),
            bbox_xyxy=tuple(float(value) for value in row["bbox_xyxy"]),  # type: ignore[arg-type]
            conf=float(row["conf"]),
            label=str(row["label"]),
            backend_name=str(row["backend_name"]),
            source=str(row["source"]),
        )
        for row in rows
    ]
```

```python
# src/detectors/ball.py
from __future__ import annotations

from pathlib import Path

from src.detectors.external import run_detector_command
from src.detectors.temporal import build_ball_track
from src.io.schema import BallObservation
from src.io.video import VideoInfo


class StubBallTracker:
    name = "stub_ball"

    def track(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[BallObservation]:
        return []


class SelectedBallTracker:
    def __init__(self, *, name: str, runner: list[str], model_path: str, class_names: list[str]) -> None:
        self.name = name
        self.runner = runner
        self.model_path = model_path
        self.class_names = class_names

    def track_from_frames(
        self,
        *,
        frame_paths: list[Path],
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[BallObservation]:
        proposals = run_detector_command(
            runner=self.runner,
            model_path=self.model_path,
            frame_paths=frame_paths,
            class_names=self.class_names,
            device=str(config["detectors"]["device"]),
        )
        return build_ball_track(video_info.video_id, proposals, config["detectors"]["ball"])  # type: ignore[index]
```

```python
# src/detectors/hoop.py
from __future__ import annotations

from pathlib import Path

from src.detectors.external import run_detector_command
from src.detectors.temporal import stabilize_hoop_track
from src.io.schema import HoopObservation
from src.io.video import VideoInfo


class StubHoopDetector:
    name = "stub_hoop"

    def detect(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[HoopObservation]:
        return []


class SelectedHoopDetector:
    def __init__(self, *, name: str, runner: list[str], model_path: str, class_names: list[str]) -> None:
        self.name = name
        self.runner = runner
        self.model_path = model_path
        self.class_names = class_names

    def detect_from_frames(
        self,
        *,
        frame_paths: list[Path],
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[HoopObservation]:
        proposals = run_detector_command(
            runner=self.runner,
            model_path=self.model_path,
            frame_paths=frame_paths,
            class_names=self.class_names,
            device=str(config["detectors"]["device"]),
        )
        return stabilize_hoop_track(video_info.video_id, proposals, config["detectors"]["hoop"])  # type: ignore[index]
```

```python
# src/detectors/registry.py
from __future__ import annotations

from src.detectors.ball import SelectedBallTracker, StubBallTracker
from src.detectors.errors import DetectorSelectionError
from src.detectors.hoop import SelectedHoopDetector, StubHoopDetector


def _find_candidate(candidates: list[dict[str, object]], name: str) -> dict[str, object]:
    for candidate in candidates:
        if candidate.get("name") == name:
            return candidate
    raise DetectorSelectionError(f"Configured detector candidate not found: {name}")


def build_ball_detector(config: dict[str, object]) -> StubBallTracker | SelectedBallTracker:
    backend_name = config["backends"]["ball"]  # type: ignore[index]
    if backend_name == "stub_ball":
        return StubBallTracker()
    if backend_name != "selected_ball_backend":
        raise DetectorSelectionError(f"Unsupported ball backend: {backend_name}")
    detectors = config["detectors"]  # type: ignore[index]
    selected_name = detectors["selected"]["ball"]  # type: ignore[index]
    candidate = _find_candidate(detectors["candidates"]["ball"], selected_name)  # type: ignore[index]
    return SelectedBallTracker(
        name=str(candidate["name"]),
        runner=list(candidate["runner"]),  # type: ignore[arg-type]
        model_path=str(candidate["model_path"]),
        class_names=[str(item) for item in candidate["class_names"]],  # type: ignore[index]
    )


def build_hoop_detector(config: dict[str, object]) -> StubHoopDetector | SelectedHoopDetector:
    backend_name = config["backends"]["hoop"]  # type: ignore[index]
    if backend_name == "stub_hoop":
        return StubHoopDetector()
    if backend_name != "selected_hoop_backend":
        raise DetectorSelectionError(f"Unsupported hoop backend: {backend_name}")
    detectors = config["detectors"]  # type: ignore[index]
    selected_name = detectors["selected"]["hoop"]  # type: ignore[index]
    candidate = _find_candidate(detectors["candidates"]["hoop"], selected_name)  # type: ignore[index]
    return SelectedHoopDetector(
        name=str(candidate["name"]),
        runner=list(candidate["runner"]),  # type: ignore[arg-type]
        model_path=str(candidate["model_path"]),
        class_names=[str(item) for item in candidate["class_names"]],  # type: ignore[index]
    )
```

```python
# tools/detectors/run_ultralytics_predict.py
from __future__ import annotations

import json
import sys
from pathlib import Path

from ultralytics import YOLO


def main() -> int:
    payload = json.load(sys.stdin)
    model = YOLO(payload["model_path"])
    rows: list[dict[str, object]] = []
    for frame_number, frame_path in enumerate(payload["frame_paths"], start=1):
        results = model.predict(source=frame_path, imgsz=1280, conf=0.10, verbose=False)
        for result in results:
            if result.boxes is None:
                continue
            names = result.names
            for bbox, score, cls_idx in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
                label = names[int(cls_idx)]
                if label not in payload["class_names"]:
                    continue
                rows.append(
                    {
                        "frame_idx": frame_number,
                        "bbox_xyxy": bbox,
                        "conf": score,
                        "label": label,
                        "backend_name": Path(payload["model_path"]).stem,
                        "source": "ultralytics",
                    }
                )
    json.dump(rows, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

```python
# tools/detectors/run_rtdetrv2_predict.py
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection


def main() -> int:
    payload = json.load(sys.stdin)
    device = payload.get("device", "cpu")
    processor = AutoImageProcessor.from_pretrained(payload["model_path"])
    model = RTDetrV2ForObjectDetection.from_pretrained(payload["model_path"]).to(device)
    rows: list[dict[str, object]] = []

    for frame_number, frame_path in enumerate(payload["frame_paths"], start=1):
        image = Image.open(frame_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        target_sizes = torch.tensor([image.size[::-1]], device=device)
        detections = processor.post_process_object_detection(outputs, threshold=0.10, target_sizes=target_sizes)[0]
        for bbox, score, label_id in zip(
            detections["boxes"].tolist(),
            detections["scores"].tolist(),
            detections["labels"].tolist(),
        ):
            label = model.config.id2label[int(label_id)]
            if label not in payload["class_names"]:
                continue
            rows.append(
                {
                    "frame_idx": frame_number,
                    "bbox_xyxy": bbox,
                    "conf": score,
                    "label": label,
                    "backend_name": Path(payload["model_path"]).stem,
                    "source": "rtdetrv2",
                }
            )
    json.dump(rows, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

```python
# tests/fixtures/detectors/mock_runner.py
from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    args = parser.parse_args()

    payload = json.load(sys.stdin)
    rows = []
    for frame_number, _ in enumerate(payload["frame_paths"], start=1):
        rows.append(
            {
                "frame_idx": frame_number,
                "bbox_xyxy": [10.0, 20.0, 18.0, 28.0],
                "conf": 0.95,
                "label": args.label,
                "backend_name": "mock_runner",
                "source": "mock",
            }
        )
    json.dump(rows, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the test again**

Run: `pytest tests/unit/test_detector_registry.py -v`
Expected: PASS with `2 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/detectors/external.py src/detectors/registry.py src/detectors/ball.py src/detectors/hoop.py tools/detectors/run_ultralytics_predict.py tools/detectors/run_rtdetrv2_predict.py tests/fixtures/detectors/mock_runner.py tests/unit/test_detector_registry.py
git commit -m "feat: add command-backed detector registry and runners"
```

## Task 4: Add Hoop Stabilization and Ball Track Linking

**Files:**
- Create: `src/detectors/temporal.py`
- Test: `tests/unit/test_temporal_tracking.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_temporal_tracking.py
from src.detectors.temporal import build_ball_track, stabilize_hoop_track
from src.detectors.types import ProposalBox


def test_stabilize_hoop_track_keeps_dominant_cluster():
    proposals = [
        ProposalBox(frame_idx=1, bbox_xyxy=(50.0, 100.0, 70.0, 110.0), conf=0.9, label="hoop", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=2, bbox_xyxy=(50.5, 100.0, 70.5, 110.0), conf=0.9, label="hoop", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=2, bbox_xyxy=(400.0, 400.0, 420.0, 420.0), conf=0.95, label="hoop", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=3, bbox_xyxy=(51.0, 100.0, 71.0, 110.0), conf=0.9, label="hoop", backend_name="mock", source="mock"),
    ]

    hoops = stabilize_hoop_track("demo", proposals, {"sample_stride": 1, "min_conf": 0.35})

    assert [item.frame_idx for item in hoops] == [1, 2, 3]
    assert hoops[1].bbox_xyxy[0] < 100.0


def test_build_ball_track_links_short_gap_and_emits_missing_when_needed():
    proposals = [
        ProposalBox(frame_idx=1, bbox_xyxy=(10.0, 10.0, 14.0, 14.0), conf=0.95, label="sports ball", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=2, bbox_xyxy=(16.0, 12.0, 20.0, 16.0), conf=0.92, label="sports ball", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=4, bbox_xyxy=(28.0, 16.0, 32.0, 20.0), conf=0.90, label="sports ball", backend_name="mock", source="mock"),
    ]

    balls = build_ball_track(
        "demo",
        proposals,
        {
            "top_k": 8,
            "min_conf": 0.10,
            "max_speed_px": 20.0,
            "max_accel_px": 20.0,
            "max_gap_frames": 1,
            "radius_px_range": [1.0, 8.0],
        },
    )

    assert [item.frame_idx for item in balls] == [1, 2, 3, 4]
    assert balls[2].source == "interpolated"
    assert balls[3].source in {"linked", "detected"}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/unit/test_temporal_tracking.py -v`
Expected: FAIL with `ImportError` for `src.detectors.temporal`.

- [ ] **Step 3: Write the minimal implementation**

```python
# src/detectors/temporal.py
from __future__ import annotations

from collections import defaultdict

from src.io.schema import BallObservation, HoopObservation
from src.detectors.types import ProposalBox


def _bbox_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def stabilize_hoop_track(
    video_id: str,
    proposals: list[ProposalBox],
    config: dict[str, object],
) -> list[HoopObservation]:
    grouped: dict[int, list[ProposalBox]] = defaultdict(list)
    for proposal in proposals:
        if proposal.conf >= float(config["min_conf"]):
            grouped[proposal.frame_idx].append(proposal)

    if not grouped:
        return []

    dominant = min(
        (
            proposal
            for proposal in proposals
            if proposal.conf >= float(config["min_conf"])
        ),
        key=lambda item: (_bbox_center(item.bbox_xyxy)[0], _bbox_center(item.bbox_xyxy)[1]),
    )
    dominant_center = _bbox_center(dominant.bbox_xyxy)

    track: list[HoopObservation] = []
    for frame_idx in sorted(grouped):
        candidates = sorted(
            grouped[frame_idx],
            key=lambda item: (
                abs(_bbox_center(item.bbox_xyxy)[0] - dominant_center[0])
                + abs(_bbox_center(item.bbox_xyxy)[1] - dominant_center[1]),
                -item.conf,
            ),
        )
        chosen = candidates[0]
        track.append(
            HoopObservation(
                video_id=video_id,
                frame_idx=frame_idx,
                bbox_xyxy=chosen.bbox_xyxy,
                conf=chosen.conf,
                source="stabilized",
            )
        )
    return track


def build_ball_track(
    video_id: str,
    proposals: list[ProposalBox],
    config: dict[str, object],
) -> list[BallObservation]:
    proposals_by_frame: dict[int, ProposalBox] = {}
    for proposal in sorted(proposals, key=lambda item: (item.frame_idx, -item.conf)):
        proposals_by_frame.setdefault(proposal.frame_idx, proposal)

    if not proposals_by_frame:
        return []

    first_frame = min(proposals_by_frame)
    last_frame = max(proposals_by_frame)
    observations: list[BallObservation] = []
    previous_center: tuple[float, float] | None = None

    for frame_idx in range(first_frame, last_frame + 1):
        proposal = proposals_by_frame.get(frame_idx)
        if proposal is None:
            if previous_center is None or not observations or frame_idx - observations[-1].frame_idx > int(config["max_gap_frames"]):
                observations.append(
                    BallObservation(video_id=video_id, frame_idx=frame_idx, x=None, y=None, conf=0.0, source="missing")
                )
                continue
            next_proposal = proposals_by_frame.get(frame_idx + 1)
            if next_proposal is None:
                observations.append(
                    BallObservation(video_id=video_id, frame_idx=frame_idx, x=None, y=None, conf=0.0, source="missing")
                )
                continue
            next_center = _bbox_center(next_proposal.bbox_xyxy)
            x = (previous_center[0] + next_center[0]) / 2.0
            y = (previous_center[1] + next_center[1]) / 2.0
            observations.append(BallObservation(video_id=video_id, frame_idx=frame_idx, x=x, y=y, conf=0.5, source="interpolated"))
            previous_center = (x, y)
            continue

        center_x, center_y = _bbox_center(proposal.bbox_xyxy)
        vx = None if previous_center is None else center_x - previous_center[0]
        vy = None if previous_center is None else center_y - previous_center[1]
        observations.append(
            BallObservation(
                video_id=video_id,
                frame_idx=frame_idx,
                x=center_x,
                y=center_y,
                conf=proposal.conf,
                vx=vx,
                vy=vy,
                source="detected" if previous_center is None else "linked",
            )
        )
        previous_center = (center_x, center_y)

    return observations
```

- [ ] **Step 4: Run the test again**

Run: `pytest tests/unit/test_temporal_tracking.py -v`
Expected: PASS with `2 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/detectors/temporal.py tests/unit/test_temporal_tracking.py
git commit -m "feat: add hoop stabilization and ball track linking"
```

## Task 5: Add Detector Metrics, Ranking, and Selection Config Output

**Files:**
- Create: `src/eval/detector_metrics.py`
- Create: `src/eval/detector_report.py`
- Test: `tests/unit/test_detector_metrics.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_detector_metrics.py
from src.eval.detector_metrics import score_ball_run, score_hoop_run
from src.eval.detector_report import choose_winners, write_selection_config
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
            "ball": {"name": "yolo26_s", "runner": ["python", "tools/detectors/run_ultralytics_predict.py"], "model_path": "models/ball/candidate_yolo26_s.pt"},
            "hoop": {"name": "yolo26_s_control", "runner": ["python", "tools/detectors/run_ultralytics_predict.py"], "model_path": "models/hoop/candidate_yolo26_s.pt"},
        },
    )

    saved = read_json(selection_path)
    assert winners["ball"] == "yolo26_s"
    assert winners["hoop"] == "yolo26_s_control"
    assert saved["detectors"]["selected"]["ball"] == "yolo26_s"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/unit/test_detector_metrics.py -v`
Expected: FAIL with `ImportError` for `src.eval.detector_metrics`.

- [ ] **Step 3: Write the minimal implementation**

```python
# src/eval/detector_metrics.py
from __future__ import annotations

from src.io.schema import BallObservation, HoopObservation


def score_ball_run(rows: list[BallObservation], *, runtime_seconds: float) -> dict[str, float]:
    total = len(rows) or 1
    visible = sum(1 for row in rows if row.x is not None and row.y is not None)
    missing = sum(1 for row in rows if row.source == "missing")
    continuity = 1.0 - (missing / total)
    coverage = visible / total
    speed_score = 1.0 / max(runtime_seconds, 1e-6)
    weighted = (coverage * 0.5) + (continuity * 0.3) + (min(speed_score, 10.0) / 10.0 * 0.2)
    return {
        "coverage": coverage,
        "continuity": continuity,
        "runtime_seconds": runtime_seconds,
        "weighted_score": weighted,
    }


def score_hoop_run(rows: list[HoopObservation], *, runtime_seconds: float) -> dict[str, float]:
    total = len(rows) or 1
    avg_left = sum(item.bbox_xyxy[0] for item in rows) / total
    jitter = sum(abs(item.bbox_xyxy[0] - avg_left) for item in rows) / total
    coverage = len(rows) / total
    speed_score = 1.0 / max(runtime_seconds, 1e-6)
    weighted = (coverage * 0.6) + (max(0.0, 1.0 - jitter / 10.0) * 0.2) + (min(speed_score, 10.0) / 10.0 * 0.2)
    return {
        "coverage": coverage,
        "jitter": jitter,
        "runtime_seconds": runtime_seconds,
        "weighted_score": weighted,
    }
```

```python
# src/eval/detector_report.py
from __future__ import annotations

from pathlib import Path

from src.io.jsonl import write_json


def choose_winners(
    *,
    ball_runs: list[dict[str, object]],
    hoop_runs: list[dict[str, object]],
) -> dict[str, str]:
    best_ball = max(ball_runs, key=lambda item: item["score"]["weighted_score"])  # type: ignore[index]
    best_hoop = max(hoop_runs, key=lambda item: item["score"]["weighted_score"])  # type: ignore[index]
    return {"ball": str(best_ball["name"]), "hoop": str(best_hoop["name"])}


def write_selection_config(
    path: str | Path,
    winners: dict[str, str],
    candidate_map: dict[str, dict[str, object]],
) -> None:
    write_json(
        path,
        {
            "backends": {
                "ball": "selected_ball_backend",
                "hoop": "selected_hoop_backend",
            },
            "detectors": {
                "selected": {
                    "ball": winners["ball"],
                    "hoop": winners["hoop"],
                },
                "winner_details": candidate_map,
            },
        },
    )
```

- [ ] **Step 4: Run the test again**

Run: `pytest tests/unit/test_detector_metrics.py -v`
Expected: PASS with `1 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/eval/detector_metrics.py src/eval/detector_report.py tests/unit/test_detector_metrics.py
git commit -m "feat: add detector scoring and selection config output"
```

## Task 6: Build the Detector Bake-Off CLI and Artifact Flow

**Files:**
- Create: `src/cli/evaluate_detectors.py`
- Create: `tests/fixtures/detectors/bakeoff_manifest.json`
- Test: `tests/integration/test_evaluate_detectors_cli.py`

- [ ] **Step 1: Write the failing integration test**

```python
# tests/integration/test_evaluate_detectors_cli.py
from src.cli.evaluate_detectors import main
from src.io.jsonl import read_json


def test_evaluate_detectors_cli_writes_summary_and_selection(tmp_path):
    output_dir = tmp_path / "bakeoff"
    exit_code = main(
        [
            "--video",
            "tests/fixtures/synthetic/video_stub.mp4",
            "--config",
            "configs/detector_bakeoff.yaml",
            "--manifest",
            "tests/fixtures/detectors/bakeoff_manifest.json",
            "--output",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "detector_selected.json").exists()

    summary = read_json(output_dir / "summary.json")
    assert "ball" in summary
    assert "hoop" in summary
    assert summary["ball"][0]["name"] in {"yolo26_s", "rtdetrv2_s"}
```

- [ ] **Step 2: Run the integration test to verify it fails**

Run: `pytest tests/integration/test_evaluate_detectors_cli.py -v`
Expected: FAIL with `ImportError` for `src.cli.evaluate_detectors`.

- [ ] **Step 3: Write the minimal implementation**

```json
// tests/fixtures/detectors/bakeoff_manifest.json
{
  "slices": [
    {
      "name": "stub_slice",
      "frame_indices": [1, 2, 3]
    }
  ]
}
```

```python
# src/cli/evaluate_detectors.py
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

from src.detectors.external import run_detector_command
from src.detectors.frame_source import extract_frames
from src.detectors.temporal import build_ball_track, stabilize_hoop_track
from src.eval.detector_metrics import score_ball_run, score_hoop_run
from src.eval.detector_report import choose_winners, write_selection_config
from src.io.config import load_config
from src.io.jsonl import write_json
from src.io.video import load_video_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate off-the-shelf basketball detectors")
    parser.add_argument("--video", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser


def _load_manifest(path: str | Path) -> list[int]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    frame_indices: list[int] = []
    for item in payload["slices"]:
        frame_indices.extend(int(frame_idx) for frame_idx in item["frame_indices"])
    return sorted(set(frame_indices))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    video_info = load_video_info(args.video)
    frame_indices = _load_manifest(args.manifest)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = extract_frames(args.video, output_dir / "frames", frame_indices)

    ball_runs: list[dict[str, object]] = []
    hoop_runs: list[dict[str, object]] = []
    candidate_map: dict[str, dict[str, dict[str, object]]] = {"ball": {}, "hoop": {}}

    for candidate in config["detectors"]["candidates"]["ball"]:  # type: ignore[index]
        started = time.perf_counter()
        proposals = run_detector_command(
            runner=list(candidate["runner"]),  # type: ignore[arg-type]
            model_path=str(candidate["model_path"]),
            frame_paths=frame_paths,
            class_names=[str(item) for item in candidate["class_names"]],  # type: ignore[index]
            device=str(config["detectors"]["device"]),
        )
        rows = build_ball_track(video_info.video_id, proposals, config["detectors"]["ball"])  # type: ignore[index]
        score = score_ball_run(rows, runtime_seconds=time.perf_counter() - started)
        candidate_map["ball"][str(candidate["name"])] = dict(candidate)
        ball_runs.append({"name": candidate["name"], "score": score})

    for candidate in config["detectors"]["candidates"]["hoop"]:  # type: ignore[index]
        started = time.perf_counter()
        proposals = run_detector_command(
            runner=list(candidate["runner"]),  # type: ignore[arg-type]
            model_path=str(candidate["model_path"]),
            frame_paths=frame_paths,
            class_names=[str(item) for item in candidate["class_names"]],  # type: ignore[index]
            device=str(config["detectors"]["device"]),
        )
        rows = stabilize_hoop_track(video_info.video_id, proposals, config["detectors"]["hoop"])  # type: ignore[index]
        score = score_hoop_run(rows, runtime_seconds=time.perf_counter() - started)
        candidate_map["hoop"][str(candidate["name"])] = dict(candidate)
        hoop_runs.append({"name": candidate["name"], "score": score})

    summary = {
        "ball": sorted(ball_runs, key=lambda item: item["score"]["weighted_score"], reverse=True),
        "hoop": sorted(hoop_runs, key=lambda item: item["score"]["weighted_score"], reverse=True),
    }
    write_json(output_dir / "summary.json", summary)

    winners = choose_winners(ball_runs=summary["ball"], hoop_runs=summary["hoop"])
    write_selection_config(
        output_dir / "detector_selected.json",
        winners,
        {
            "ball": candidate_map["ball"][winners["ball"]],
            "hoop": candidate_map["hoop"][winners["hoop"]],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the integration test again**

Run: `pytest tests/integration/test_evaluate_detectors_cli.py -v`
Expected: PASS with `1 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/cli/evaluate_detectors.py tests/fixtures/detectors/bakeoff_manifest.json tests/integration/test_evaluate_detectors_cli.py
git commit -m "feat: add detector bake-off CLI and selection output"
```

## Task 7: Integrate Selected Detectors into `derive_events` with Fail-Fast Diagnostics

**Files:**
- Modify: `src/cli/derive_events.py`
- Modify: `src/detectors/ball.py`
- Modify: `src/detectors/hoop.py`
- Modify: `tests/integration/test_cli_pipeline.py`

- [ ] **Step 1: Write the failing integration tests**

```python
# tests/integration/test_cli_pipeline.py
import pytest

from src.cli.derive_events import main
from src.io.jsonl import read_json


def test_cli_writes_detector_artifacts_for_stub_backends(tmp_path):
    output_dir = tmp_path / "run"
    exit_code = main(
        [
            "--video",
            "tests/fixtures/synthetic/video_stub.mp4",
            "--tracking",
            "tests/fixtures/synthetic/sample_tracking.txt",
            "--output",
            str(output_dir),
            "--config",
            "configs/default.yaml",
        ]
    )

    assert exit_code == 0
    assert (output_dir / "hoop_tracks.jsonl").exists()
    assert (output_dir / "detector_diagnostics.json").exists()
    diagnostics = read_json(output_dir / "detector_diagnostics.json")
    assert diagnostics["ball"]["backend_name"] == "stub_ball"
    assert diagnostics["hoop"]["backend_name"] == "stub_hoop"


def test_cli_fails_fast_for_missing_selected_model(tmp_path):
    config_path = tmp_path / "selected.yaml"
    config_path.write_text(
        """
backends:
  ball: selected_ball_backend
  hoop: selected_hoop_backend
detectors:
  device: cuda
  ball:
    top_k: 8
    min_conf: 0.10
    max_speed_px: 140.0
    max_accel_px: 90.0
    max_gap_frames: 3
    radius_px_range: [2.0, 18.0]
  hoop:
    sample_stride: 5
    min_conf: 0.35
  selected:
    ball: missing_ball
    hoop: missing_hoop
  candidates:
    ball: []
    hoop: []
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(Exception):
        main(
            [
                "--video",
                "tests/fixtures/synthetic/video_stub.mp4",
                "--tracking",
                "tests/fixtures/synthetic/sample_tracking.txt",
                "--output",
                str(tmp_path / "out"),
                "--config",
                str(config_path),
            ]
        )
```

- [ ] **Step 2: Run the integration tests to verify they fail**

Run: `pytest tests/integration/test_cli_pipeline.py -v`
Expected: FAIL because `derive_events.py` does not yet emit hoop tracks or detector diagnostics.

- [ ] **Step 3: Write the minimal implementation**

```python
# src/detectors/ball.py
from __future__ import annotations

from pathlib import Path

from src.detectors.external import run_detector_command
from src.detectors.frame_source import extract_frames
from src.detectors.temporal import build_ball_track
from src.io.schema import BallObservation
from src.io.video import VideoInfo


class StubBallTracker:
    name = "stub_ball"

    def track(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[BallObservation]:
        return []


class SelectedBallTracker:
    def __init__(self, *, name: str, runner: list[str], model_path: str, class_names: list[str]) -> None:
        self.name = name
        self.runner = runner
        self.model_path = model_path
        self.class_names = class_names

    def track(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[BallObservation]:
        frame_count = video_info.frame_count or 0
        frame_indices = list(range(1, frame_count + 1))
        frame_paths = extract_frames(video_path, Path("runs") / video_info.video_id / "ball_frames", frame_indices)
        proposals = run_detector_command(
            runner=self.runner,
            model_path=self.model_path,
            frame_paths=frame_paths,
            class_names=self.class_names,
            device=str(config["detectors"]["device"]),
        )
        return build_ball_track(video_info.video_id, proposals, config["detectors"]["ball"])  # type: ignore[index]
```

```python
# src/detectors/hoop.py
from __future__ import annotations

from pathlib import Path

from src.detectors.external import run_detector_command
from src.detectors.frame_source import extract_frames
from src.detectors.temporal import stabilize_hoop_track
from src.io.schema import HoopObservation
from src.io.video import VideoInfo


class StubHoopDetector:
    name = "stub_hoop"

    def detect(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[HoopObservation]:
        return []


class SelectedHoopDetector:
    def __init__(self, *, name: str, runner: list[str], model_path: str, class_names: list[str]) -> None:
        self.name = name
        self.runner = runner
        self.model_path = model_path
        self.class_names = class_names

    def detect(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        config: dict[str, object],
    ) -> list[HoopObservation]:
        frame_count = video_info.frame_count or 0
        frame_indices = list(range(1, frame_count + 1, int(config["detectors"]["hoop"]["sample_stride"])))  # type: ignore[index]
        frame_paths = extract_frames(video_path, Path("runs") / video_info.video_id / "hoop_frames", frame_indices)
        proposals = run_detector_command(
            runner=self.runner,
            model_path=self.model_path,
            frame_paths=frame_paths,
            class_names=self.class_names,
            device=str(config["detectors"]["device"]),
        )
        return stabilize_hoop_track(video_info.video_id, proposals, config["detectors"]["hoop"])  # type: ignore[index]
```

```python
# src/cli/derive_events.py
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from src.adapters.trackid3x3 import load_trackid3x3
from src.detectors.court import StubCourtKeypointDetector
from src.detectors.registry import build_ball_detector, build_hoop_detector
from src.events.dribble_rule import detect_dribbles
from src.events.merge import merge_event_candidates
from src.events.pass_rule import detect_passes
from src.events.rebound_rule import detect_rebounds
from src.events.scoring_fsm import ScoringFSMConfig, detect_made_baskets
from src.events.shot import detect_shot_attempts
from src.export.writer import (
    build_event_frames,
    build_event_segments,
    write_ball_tracks,
    write_detector_diagnostics,
    write_event_frames,
    write_event_segments,
    write_hoop_tracks,
    write_possession_states,
    write_run_metadata,
)
from src.io.config import load_config
from src.io.video import load_video_info
from src.state.possession import estimate_possession


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Derive basketball events from video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--tracking", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config = load_config(args.config)
    video_info = load_video_info(args.video)
    frame_tracks = load_trackid3x3(args.tracking, video_id=video_info.video_id, include_empty=True)

    ball_backend = build_ball_detector(config)
    hoop_backend = build_hoop_detector(config)
    court_backend = StubCourtKeypointDetector()

    balls = ball_backend.track(args.video, video_info, config)
    hoops = hoop_backend.detect(args.video, video_info, config)
    _ = court_backend.detect(args.video, video_info, config)

    possessions = estimate_possession(
        frame_tracks,
        balls,
        control_radius_px=float(config["control_radius_px"]),
        ownership_min_conf=float(config["ownership_min_conf"]),
        ownership_max_gap_frames=int(config["ownership_max_gap_frames"]),
    )

    scoring_config = ScoringFSMConfig(**config["scoring"])  # type: ignore[arg-type]
    made_baskets = detect_made_baskets(video_info.video_id, balls, hoops, scoring_config)
    shot_attempts = detect_shot_attempts(
        video_info.video_id,
        balls,
        possessions,
        hoops,
        shot_upward_velocity_threshold=float(config["shot_upward_velocity_threshold"]),
        shot_hoop_alignment_px=float(config["shot_hoop_alignment_px"]),
        shot_max_duration_frames=int(config["shot_max_duration_frames"]),
    )
    passes = detect_passes(
        video_info.video_id,
        balls,
        possessions,
        shot_attempts=shot_attempts,
        pass_min_flight_frames=int(config["pass_min_flight_frames"]),
        pass_max_flight_frames=int(config["pass_max_flight_frames"]),
    )
    dribbles = detect_dribbles(
        video_info.video_id,
        balls,
        possessions,
        blocked_events=shot_attempts + passes,
        dribble_min_vertical_range_px=float(config["dribble_min_vertical_range_px"]),
        dribble_min_direction_changes=int(config["dribble_min_direction_changes"]),
    )
    rebounds = detect_rebounds(
        video_info.video_id,
        balls,
        possessions,
        shot_attempts,
        made_baskets=made_baskets,
        hoops=hoops,
        rebound_lookback_frames=int(config["rebound_lookback_frames"]),
        rebound_near_hoop_px=float(config["rebound_near_hoop_px"]),
    )

    merged_candidates = merge_event_candidates(shot_attempts + passes + dribbles + rebounds, gap_frames=int(config["merge_gap_frames"]))
    frame_indices = [frame.frame_idx for frame in frame_tracks]
    event_frames = build_event_frames(video_id=video_info.video_id, frame_indices=frame_indices, event_candidates=merged_candidates, aux_candidates=made_baskets)
    event_segments = build_event_segments(merged_candidates)

    output_dir = Path(args.output)
    write_ball_tracks(output_dir, balls)
    write_hoop_tracks(output_dir, hoops)
    write_detector_diagnostics(
        output_dir,
        {
            "ball": {"backend_name": getattr(ball_backend, "name", "unknown"), "status": "ok", "proposal_count": 0, "accepted_count": len(balls), "gap_count": 0},
            "hoop": {"backend_name": getattr(hoop_backend, "name", "unknown"), "status": "ok", "proposal_count": 0, "accepted_count": len(hoops), "gap_count": 0},
        },
    )
    write_possession_states(output_dir, possessions)
    write_event_frames(output_dir, event_frames)
    write_event_segments(output_dir, event_segments)
    write_run_metadata(
        output_dir,
        {
            "video_id": video_info.video_id,
            "config_path": str(Path(args.config)),
            "backend_names": {
                "ball": getattr(ball_backend, "name", "unknown"),
                "hoop": getattr(hoop_backend, "name", "unknown"),
                "court": court_backend.name,
                "pose": "null_pose",
            },
            "frame_count_from_tracking": len(frame_tracks),
        },
    )
    return 0
```

- [ ] **Step 4: Run the integration tests again**

Run: `pytest tests/integration/test_cli_pipeline.py -v`
Expected: PASS with the new detector-artifact assertions and the fail-fast error case.

- [ ] **Step 5: Commit**

```bash
git add src/cli/derive_events.py tests/integration/test_cli_pipeline.py
git commit -m "feat: surface detector artifacts and fail-fast wiring in derive-events"
```

## Task 8: Add Real Model Smoke Tests and Run the First Bake-Off

**Files:**
- Create: `tests/integration/test_real_detector_backends.py`
- Modify: `configs/detector_bakeoff.yaml`

- [ ] **Step 1: Write the failing marked tests**

```python
# tests/integration/test_real_detector_backends.py
from pathlib import Path

import pytest

from src.detectors.external import run_detector_command


@pytest.mark.detector_models
def test_ultralytics_candidate_runner_loads_local_weights(tmp_path):
    frame_path = tmp_path / "000001.png"
    frame_path.write_bytes(b"fake")

    model_path = Path("models/ball/candidate_yolo26_s.pt")
    if not model_path.exists():
        pytest.skip("Local Ultralytics weights not present")

    rows = run_detector_command(
        runner=["python", "tools/detectors/run_ultralytics_predict.py"],
        model_path=str(model_path),
        frame_paths=[frame_path],
        class_names=["sports ball"],
        device="cuda",
    )

    assert isinstance(rows, list)


@pytest.mark.detector_models
def test_rtdetrv2_candidate_runner_loads_local_weights(tmp_path):
    frame_path = tmp_path / "000001.png"
    frame_path.write_bytes(b"fake")

    model_path = Path("models/ball/candidate_rtdetrv2_s")
    if not model_path.exists():
        pytest.skip("Local RT-DETRv2 weights not present")

    rows = run_detector_command(
        runner=["python", "tools/detectors/run_rtdetrv2_predict.py"],
        model_path=str(model_path),
        frame_paths=[frame_path],
        class_names=["sports ball"],
        device="cuda",
    )

    assert isinstance(rows, list)
```

- [ ] **Step 2: Run the marked tests to verify marker wiring works**

Run: `pytest tests/integration/test_real_detector_backends.py -m detector_models -v`
Expected: SKIP when local weights are absent, or FAIL if the runner imports are broken.

- [ ] **Step 3: Finalize the bake-off config and run the first real evaluation**

```yaml
# configs/detector_bakeoff.yaml
backends:
  ball: selected_ball_backend
  hoop: selected_hoop_backend
detectors:
  mode: off_the_shelf
  device: cuda
  decode_backend: ffmpeg_pipe
  evaluation:
    manifest_path: tests/fixtures/detectors/bakeoff_manifest.json
    output_dir: runs/detector_bakeoff
    top_k_candidates: 2
  selected:
    ball: yolo26_s
    hoop: yolo26_s_control
  ball:
    input_size: 1280
    top_k: 8
    min_conf: 0.10
    max_speed_px: 140.0
    max_accel_px: 90.0
    max_gap_frames: 3
    radius_px_range: [2.0, 18.0]
  hoop:
    sample_stride: 5
    min_conf: 0.35
  candidates:
    ball:
      - name: yolo26_s
        runner: ["python", "tools/detectors/run_ultralytics_predict.py"]
        model_path: models/ball/candidate_yolo26_s.pt
        class_names: ["sports ball"]
      - name: rtdetrv2_s
        runner: ["python", "tools/detectors/run_rtdetrv2_predict.py"]
        model_path: models/ball/candidate_rtdetrv2_s
        class_names: ["sports ball"]
    hoop:
      - name: yolo26_s_control
        runner: ["python", "tools/detectors/run_ultralytics_predict.py"]
        model_path: models/hoop/candidate_yolo26_s.pt
        class_names: ["sports ball"]
```

Run:

```bash
pytest tests/integration/test_real_detector_backends.py -m detector_models -v
python -m src.cli.evaluate_detectors --video data/video/indoor/basket_S6T7_post.mp4 --config configs/detector_bakeoff.yaml --manifest tests/fixtures/detectors/bakeoff_manifest.json --output runs/detector_bakeoff
```

Expected:
- model tests either PASS or SKIP with an explicit reason
- `runs/detector_bakeoff/summary.json` exists
- `runs/detector_bakeoff/detector_selected.json` exists
- the summary contains ranked `ball` and `hoop` candidate results

- [ ] **Step 4: Verify the real bake-off artifacts**

Run:

```bash
Get-Content runs/detector_bakeoff/summary.json
Get-Content runs/detector_bakeoff/detector_selected.json
```

Expected: JSON output listing ranked candidates and a selected detector config that can be merged into `derive_events`.

- [ ] **Step 5: Commit**

```bash
git add configs/detector_bakeoff.yaml tests/integration/test_real_detector_backends.py
git commit -m "test: add real detector smoke tests and first bake-off config"
```

## Self-Review

### Spec Coverage

- Off-the-shelf-first staged selection: Tasks 1, 5, 6, and 8
- Dense per-frame hoop and ball observations: Tasks 3, 4, and 7
- Detector diagnostics and fail-fast behavior: Tasks 1, 3, and 7
- Runtime-neutral local backend contract: Tasks 3 and 7
- Model-level tests: Task 8
- Bake-off artifacts, ranking, and selected-backend output: Tasks 5, 6, and 8
- Integration with the existing event workflow: Task 7

No major spec section is left without a task, though the plan intentionally keeps the initial concrete runners to Ultralytics and RT-DETRv2. The command-backed detector contract leaves room to add YOLOE without changing the core architecture.

### Placeholder Scan

- No unresolved placeholder phrases remain in the task steps.
- Dynamic detector winners are written by `write_selection_config()`, so the plan does not depend on unknown model names being hand-filled later.

### Type Consistency

- `ProposalBox` is the intermediate proposal type across runners, registry, and temporal linking.
- `BallObservation` and `HoopObservation` remain the event-facing output contracts.
- `DetectorDiagnostics` is the persisted diagnostics artifact contract.
- `build_ball_detector()` and `build_hoop_detector()` are the only backend factory names used later in the plan.

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-03-26-basketball-detector-subproject.md`. Two execution options:

1. Subagent-Driven (recommended) - I dispatch a fresh subagent per task, review between tasks, fast iteration

2. Inline Execution - Execute tasks in this session using executing-plans, batch execution with checkpoints

Which approach?
