# Basketball Detector Subproject Design

Date: 2026-03-26
Topic: basketball-detector-subproject
Status: approved-for-planning pending user review of written spec

## 1. Goal

Design the next subproject for the basketball event-derivation pipeline: replace the current stub ball and hoop detectors with a real, raw-video-first detector stack that works on mixed fixed-camera basketball footage.

Given:
- a video
- aligned TrackID3x3-style player tracking
- local pretrained detector models
- GPU availability when configured

The detector subproject should produce:
- dense per-frame hoop observations
- dense per-frame ball observations
- detector diagnostics that make failures inspectable

This design starts from the current repo state, not from scratch:
- MVP event derivation already exists
- CLI, exports, and evaluation already exist
- real tracking input already works
- the current failure mode is that `StubBallTracker` and `StubHoopDetector` return empty outputs, so downstream possession stays `unknown` and no events are emitted

## 2. Confirmed Scope and Constraints

Approved constraints for detector V1:
- raw-video-first remains the primary path
- no sidecar-first path for now
- mixed fixed-camera basketball footage is the target, not one clip-specific heuristic stack
- only one relevant hoop must be supported in V1
- higher precision and diagnosability are preferred over aggressive recall
- local pretrained models are allowed
- GPU use is allowed and should be supported
- failure must be fail-fast, not silent

Implications:
- the design should use weaker scene priors than a single-clip solution
- the one-hoop assumption can still simplify track selection and event compatibility
- no automatic fallback to stub backends, alternate detectors, or CPU when a requested backend or device path is unavailable
- the detector layer must make it obvious whether failure came from initialization, decoding, hoop stabilization, ball tracking, or downstream event rules

## 3. Recommended Approach

The approved direction is a temporal-constrained hybrid detector design.

Why this approach:
- a detection-only ball path is too fragile for a small fast object in mixed footage
- a classical-only ball path is too brittle across lighting, clutter, and player motion
- the repo already has a narrow event-facing detector contract, so the best place to recover precision is inside detector-specific temporal tracking rather than in the event layer

High-level strategy:
- use a pretrained hoop detector as a sparse proposal source
- stabilize those proposals into one dominant hoop track for the clip
- use a permissive ball proposal stage that may over-detect
- recover precision in a dedicated temporal tracker that enforces continuity, motion plausibility, and short-gap repair

## 4. Architecture Boundary

The rest of the pipeline should continue to consume only typed per-frame `HoopObservation` and `BallObservation` values. `src/state` and `src/events` should not know or care whether the detector backend is implemented with PyTorch, ONNX Runtime, or another local runtime.

The detector subproject should be split into four responsibilities inside `src/detectors`:

### 4.1 Decode and frame access

Responsibilities:
- video frame access
- metadata access
- optional sparse frame sampling

This layer should isolate the choice of decode backend so model code is not coupled to OpenCV, ffmpeg subprocesses, or future decode libraries.

### 4.2 Proposal backends

Responsibilities:
- frame-level hoop proposals
- frame-level ball proposals

Interfaces:
- `HoopProposalBackend`
- `BallProposalBackend`

These backends are allowed to over-propose. They should emit proposal-level confidence and geometry, not event semantics.

### 4.3 Temporal stabilization and track building

Responsibilities:
- `HoopStabilizer` to cluster sparse hoop detections and produce one stable clip-level hoop track
- `BallTrackBuilder` to link noisy ball proposals into one best ball trajectory with explicit gap handling and rejection logic

This is the core of detector V1. Precision is recovered here, not by making the frame-level proposal thresholds overly strict.

### 4.4 Detector orchestration

Responsibilities:
- coordinate decode, proposals, stabilization, track building, and artifact writing
- surface stage-specific diagnostics and metadata

The orchestration layer should stay thin. It wires the steps together but does not own the model logic or the temporal logic.

## 5. Detector Data Flow

Both the hoop and ball detector APIs should return dense per-frame outputs, even if their internal proposal stages are sparse. That matches the current downstream event code, which already reasons frame-by-frame.

### 5.1 Hoop flow

Recommended sequence:
1. run the pretrained hoop detector on a sparse cadence
2. collect candidate hoop boxes with frame index and confidence
3. cluster candidate boxes over time using center distance and overlap consistency
4. select the dominant one-hoop cluster for the clip
5. interpolate and smooth that cluster into dense per-frame `HoopObservation` values
6. reject the result if support is too weak instead of hallucinating a hoop

Because camera views are fixed, the stabilized hoop track should usually be nearly constant. The implementation should still allow small bbox jitter correction rather than hard-coding a single fixed box forever.

### 5.2 Ball flow

Recommended sequence:
1. run a permissive ball proposal stage on every frame
2. keep the top-K surviving proposals per frame after broad filtering
3. link proposals across adjacent frames using:
   - max speed constraints
   - max acceleration constraints
   - size consistency
   - direction smoothness
   - optional weak tie-breaking from player tracking
4. solve for the best trajectory globally or in local windows
5. fill short gaps only when endpoint motion is physically plausible
6. emit dense per-frame ball observations with explicit missing frames when tracking cannot be justified

Key rule:
- player tracking can help break ties, but it must not fabricate ball detections that do not exist in the raw video path

### 5.3 Detector confidence

Detector confidence should be treated as two layers internally:
- proposal confidence
- track confidence

The exported `BallObservation.conf` is the collapsed output confidence, but the richer internal distinction should remain available for debugging and future tuning.

## 6. Data Contracts and Artifacts

The existing event-facing contracts stay in place:
- `BallObservation(video_id, frame_idx, x, y, conf, vx, vy, source)`
- `HoopObservation(video_id, frame_idx, bbox_xyxy, conf, source)`

Recommended source values for ball output:
- `detected`
- `linked`
- `interpolated`
- `missing`

Recommended additional detector artifacts:
- `hoop_tracks.jsonl`
- `detector_diagnostics.json`

`detector_diagnostics.json` should contain at least:
- configured backend names
- configured model paths
- resolved device
- decode backend
- sampling stride
- input resolution
- proposal counts
- accepted-track coverage
- gap counts
- rejection reason counts
- stage status for hoop and ball processing

The purpose of these artifacts is to make "why did this run produce nothing useful?" answerable without reading code.

## 7. Runtime and Configuration Contract

The detector subproject should treat runtime and model loading as explicit configuration, not implicit environment magic.

Recommended configuration shape:
- `backends.ball = temporal_hybrid_v1`
- `backends.hoop = pretrained_hoop_v1`
- `detectors.device = cuda`
- `detectors.decode_backend = ffmpeg_pipe`
- `detectors.hoop.model_path = models/hoop/pretrained_hoop_v1.onnx`
- `detectors.hoop.sample_stride = 5`
- `detectors.hoop.min_conf = 0.35`
- `detectors.ball.model_path = models/ball/temporal_hybrid_v1.onnx`
- `detectors.ball.input_size = 1280`
- `detectors.ball.top_k = 8`
- `detectors.ball.min_conf = 0.10`
- `detectors.ball.max_speed_px = 140.0`
- `detectors.ball.max_accel_px = 90.0`
- `detectors.ball.max_gap_frames = 3`
- `detectors.ball.radius_px_range = [2.0, 18.0]`

Runtime design rules:
- backend selection is explicit
- model paths are explicit local paths
- model weights are not auto-downloaded
- requested `cuda` should be honored or fail clearly
- no silent fallback to stubs
- no silent fallback to another backend
- no silent device downgrade

Each real backend should report metadata into `run_metadata.json`, including:
- backend name
- model identifier or local path
- device
- input size
- thresholds
- sampling stride

The detector orchestration layer should stay runtime-neutral enough to support either PyTorch or ONNX Runtime implementations in future revisions, but it should not know backend-specific internals.

## 8. Fail-Fast Behavior

The detector system should stop immediately with a stage-specific error when any configured requirement is not met.

V1 should fail fast for at least these cases:
- backend dependency missing
- model file missing
- model file incompatible with backend
- requested device unavailable
- video decode failed
- hoop backend ran but no valid dominant hoop track could be established
- ball backend ran but no plausible trajectory could be established

This is a deliberate policy choice. The current problem is that a run can technically succeed while producing empty perception outputs. Detector V1 should instead surface failure at the point where the system actually broke.

## 9. Testing Strategy

Every real detector backend must be tested at the model level when implemented.

### 9.1 Contract unit tests

Use synthetic proposal data to test pure logic:
- hoop clustering and smoothing
- ball link scoring
- gap-fill acceptance and rejection
- deterministic output ordering and scoring

These tests should not need real models.

### 9.2 Model-level unit tests

Every implemented real backend must have a model-level test that loads the actual local model and runs on a tiny fixed fixture.

Purpose:
- verify the model file is loadable
- verify the selected runtime and device path works
- verify inference emits schema-valid proposals
- verify backend metadata is populated
- verify outputs are stable enough on fixed input

Expected examples:
- 1 to 4 extracted frames for hoop detection
- a short 8 to 16 frame clip for ball proposals

These tests may be gated by marker or environment requirements if model assets are large or machine-specific, but they must exist for every real backend and be part of the expected validation path before considering the backend implemented.

### 9.3 Detector integration tests

Short known-positive fixture slices should test the full detector pipeline:
- non-empty stabilized hoop output
- minimum ball-track coverage
- deterministic rerun behavior
- clear fail-fast errors for broken config or missing model paths

The goal is not to prove final event quality in detector tests. The goal is to prove that the detector stack is real, usable, and diagnosable.

## 10. V1 Deliverables

Detector V1 should deliver:
- one real `pretrained_hoop_v1` backend
- one real `temporal_hybrid_v1` ball backend
- dense per-frame stabilized hoop output
- dense per-frame ball output with explicit missing frames where justified
- detector diagnostics artifact
- config and CLI support for real backends and local model paths
- model-level tests for each real backend
- short detector integration fixtures and tests

## 11. Acceptance Criteria

Acceptance for this subproject should be detector-centered.

Required acceptance behavior:
- a configured real backend that cannot initialize causes an immediate error
- a hoop backend that cannot establish a valid single-hoop track causes an immediate detector-stage error
- a ball backend that cannot establish a plausible trajectory causes an immediate detector-stage error
- on `data/video/indoor/basket_S6T7_post.mp4`, the detector path produces non-empty hoop observations
- on `data/video/indoor/basket_S6T7_post.mp4`, the detector path produces non-empty ball observations
- on `data/video/indoor/basket_S6T7_post.mp4`, possession is no longer uniformly `unknown` across all 206 frames
- if final events remain sparse after detector success, the resulting artifacts make it clear that the remaining issue is rule logic or thresholding rather than missing perception

Success for this subproject means:
- real detector backends are in place
- detector failures are explicit
- detector outputs are inspectable
- the rest of the event pipeline can finally operate on real dense observations

It does not yet mean:
- event quality is solved
- multi-hoop support exists
- sidecar-first workflows exist
- final detector accuracy is production-ready

## 12. Non-Goals

Detector V1 does not attempt:
- multi-hoop arbitration
- full-court active-hoop switching
- broadcast-video support
- automatic model download
- silent runtime fallback
- pose-driven detector refinement
- learned end-to-end event classification

## 13. Planned Next Step

After user review of this written spec, the next action is to use the `writing-plans` skill to produce a concrete implementation plan for the detector subproject.
