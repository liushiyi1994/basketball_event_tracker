# Basketball Detector Subproject Design

Date: 2026-03-26
Topic: basketball-detector-subproject
Status: approved-for-planning pending user review of written spec

## 1. Goal

Design the next subproject for the basketball event-derivation pipeline: select real ball and hoop detector models, evaluate them, and replace the current stubs with a real, raw-video-first detector stack that works on mixed fixed-camera basketball footage.

Given:
- a video
- aligned TrackID3x3-style player tracking
- candidate local pretrained detector models
- GPU availability when configured

The detector subproject should produce:
- an off-the-shelf detector bake-off result for `ball` and `hoop`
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
- off-the-shelf models should be tried first
- fine-tuning should only happen if the off-the-shelf phase misses the integration bar
- higher precision and diagnosability are preferred over aggressive recall
- local pretrained models are allowed
- community datasets are acceptable if fine-tuning becomes necessary
- any software or model license is acceptable for this personal project
- GPU use is allowed and should be supported
- failure must be fail-fast, not silent

Implications:
- the design should use weaker scene priors than a single-clip solution
- the one-hoop assumption can still simplify track selection and event compatibility
- model selection should be task-specific, not forced into one shared family
- no automatic fallback to stub backends, alternate detectors, or CPU when a requested backend or device path is unavailable
- the detector layer must make it obvious whether failure came from initialization, decoding, hoop stabilization, ball tracking, or downstream event rules
- the subproject needs an explicit off-the-shelf evaluation gate before any fine-tuning work

## 3. Recommended Staged Approach

The approved direction is a staged detector-selection workflow wrapped around the temporal-constrained hybrid detector design.

Why this approach:
- a detection-only ball path is too fragile for a small fast object in mixed footage
- a classical-only ball path is too brittle across lighting, clutter, and player motion
- the repo already has a narrow event-facing detector contract, so the best place to recover precision is inside detector-specific temporal tracking rather than in the event layer
- the project does not yet know whether off-the-shelf models are sufficient, so model selection must happen before backend integration is frozen

High-level strategy:
1. run an off-the-shelf bake-off on a small shortlist of current detector families
2. evaluate candidates separately for `ball` and `hoop`
3. integrate the winning off-the-shelf models if they satisfy the detector acceptance bar
4. escalate only the failed task to fine-tuning if the off-the-shelf gate is missed

Accepted phase structure:
- `Phase 1: off-the-shelf bake-off`
- `Gate 1: integrate now or escalate`
- `Phase 2: targeted fine-tuning only if needed`
- `Phase 3: workflow integration`

One important policy choice:
- a final combination like `YOLO26` for ball and `YOLOE` for hoop is acceptable
- the project should not force one detector family across both tasks unless the measurements support it

## 4. Off-the-Shelf Candidate Set and Evaluation Protocol

The off-the-shelf candidate set should stay deliberately small so the results measure detector quality rather than setup variance.

### 4.1 Initial candidate shortlist

Recommended `ball` candidates:
- `YOLO26-s` or `YOLO26-m`
- `RT-DETRv2-s`
- `YOLOE-s`

Recommended `hoop` candidates:
- `YOLOE-s`
- optionally a fully local `Grounding DINO` variant only if the runtime is acceptable
- `YOLO26-s` and `RT-DETRv2-s` as closed-set controls, with the expectation that they may fail off the shelf

Rationale:
- `YOLO26` is the speed-first practical baseline
- `RT-DETRv2` is the stronger accuracy-oriented baseline
- `YOLOE` is the main open-vocabulary baseline and may be the best off-the-shelf hoop candidate
- API-dependent detector paths are a poor fit for the fail-fast local workflow and should not be core dependencies

### 4.2 Evaluation slices

All candidates should be compared on the same saved clip slices.

Required evaluation surface:
- `data/video/indoor/basket_S6T7_post.mp4`
- additional short fixed slices chosen to cover:
  - ball in flight
  - ball near players
  - hoop visible but ball absent
  - typical false-positive clutter

The slice set should be frozen before model ranking begins.

### 4.3 Evaluation metrics

The ranking should be task-specific and empirical rather than derived from generic COCO metrics.

Recommended `ball` metrics:
- proposal recall near labeled or manually reviewed ball locations
- accepted track coverage after temporal linking
- track continuity and gap count
- interpolation burden
- runtime on the target machine

Recommended `hoop` metrics:
- dominant-hoop detection coverage
- stabilized bbox jitter
- false positive rate for non-hoop structures
- runtime on the target machine

Shared metric:
- integration fitness, meaning how naturally the outputs map into `BallObservation` and `HoopObservation` without special-case logic

### 4.4 Ranking rule

Candidates should be ranked with a simple weighted score and saved artifacts, not ad hoc visual impressions.

The purpose of the bake-off is to support a concrete decision:
- best off-the-shelf `ball` model
- best off-the-shelf `hoop` model
- evidence for whether each task is ready for integration or needs fine-tuning

## 5. Architecture Boundary

The rest of the pipeline should continue to consume only typed per-frame `HoopObservation` and `BallObservation` values. `src/state` and `src/events` should not know or care whether the detector backend is implemented with PyTorch, ONNX Runtime, or another local runtime.

The detector subproject should be split into four responsibilities inside `src/detectors`:

### 5.1 Decode and frame access

Responsibilities:
- video frame access
- metadata access
- optional sparse frame sampling

This layer should isolate the choice of decode backend so model code is not coupled to OpenCV, ffmpeg subprocesses, or future decode libraries.

### 5.2 Proposal backends

Responsibilities:
- frame-level hoop proposals
- frame-level ball proposals

Interfaces:
- `HoopProposalBackend`
- `BallProposalBackend`

These backends are allowed to over-propose. They should emit proposal-level confidence and geometry, not event semantics.

### 5.3 Temporal stabilization and track building

Responsibilities:
- `HoopStabilizer` to cluster sparse hoop detections and produce one stable clip-level hoop track
- `BallTrackBuilder` to link noisy ball proposals into one best ball trajectory with explicit gap handling and rejection logic

This is the core of detector V1. Precision is recovered here, not by making the frame-level proposal thresholds overly strict.

### 5.4 Detector orchestration

Responsibilities:
- coordinate decode, proposals, stabilization, track building, and artifact writing
- surface stage-specific diagnostics and metadata

The orchestration layer should stay thin. It wires the steps together but does not own the model logic or the temporal logic.

## 6. Detector Data Flow

Both the hoop and ball detector APIs should return dense per-frame outputs, even if their internal proposal stages are sparse. That matches the current downstream event code, which already reasons frame-by-frame.

### 6.1 Hoop flow

Recommended sequence:
1. run the pretrained hoop detector on a sparse cadence
2. collect candidate hoop boxes with frame index and confidence
3. cluster candidate boxes over time using center distance and overlap consistency
4. select the dominant one-hoop cluster for the clip
5. interpolate and smooth that cluster into dense per-frame `HoopObservation` values
6. reject the result if support is too weak instead of hallucinating a hoop

Because camera views are fixed, the stabilized hoop track should usually be nearly constant. The implementation should still allow small bbox jitter correction rather than hard-coding a single fixed box forever.

### 6.2 Ball flow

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

### 6.3 Detector confidence

Detector confidence should be treated as two layers internally:
- proposal confidence
- track confidence

The exported `BallObservation.conf` is the collapsed output confidence, but the richer internal distinction should remain available for debugging and future tuning.

## 7. Data Contracts and Artifacts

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

## 8. Runtime and Configuration Contract

The detector subproject should treat runtime and model loading as explicit configuration, not implicit environment magic.

Recommended configuration shape:
- `backends.ball = selected_ball_backend`
- `backends.hoop = selected_hoop_backend`
- `detectors.device = cuda`
- `detectors.decode_backend = ffmpeg_pipe`
- `detectors.hoop.model_path = models/hoop/candidate_yoloe_s.pt`
- `detectors.hoop.sample_stride = 5`
- `detectors.hoop.min_conf = 0.35`
- `detectors.ball.model_path = models/ball/candidate_yolo26_s.pt`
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
- whether the backend is running in `off_the_shelf` or `fine_tuned` mode
- evaluation slice or run identifier when applicable

The detector orchestration layer should stay runtime-neutral enough to support either PyTorch or ONNX Runtime implementations in future revisions, but it should not know backend-specific internals.

## 9. Fail-Fast Behavior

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

## 10. Testing and Evaluation Strategy

Every real detector backend must be tested at the model level when implemented.

### 10.1 Contract unit tests

Use synthetic proposal data to test pure logic:
- hoop clustering and smoothing
- ball link scoring
- gap-fill acceptance and rejection
- deterministic output ordering and scoring

These tests should not need real models.

### 10.2 Model-level unit tests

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

### 10.3 Detector integration tests

Short known-positive fixture slices should test the full detector pipeline:
- non-empty stabilized hoop output
- minimum ball-track coverage
- deterministic rerun behavior
- clear fail-fast errors for broken config or missing model paths

The goal is not to prove final event quality in detector tests. The goal is to prove that the detector stack is real, usable, and diagnosable.

### 10.4 Bake-off outputs

The evaluation harness should save at least:
- per-model metrics
- per-model runtime
- selected example visualizations or review images
- serialized detector outputs for the evaluation slices
- a final ranked summary for `ball` and `hoop`

## 11. Integration Gate and Fine-Tune Escalation

The off-the-shelf phase needs a strict exit rule.

Reasonable off-the-shelf tuning is limited to:
- inference threshold changes
- prompt wording changes for open-vocabulary models
- input size changes
- model-agnostic tracker constraints

It explicitly excludes:
- clip-specific heuristics
- repeated cherry-picked threshold searches on one video
- architecture-specific hacks that make the comparison unfair

`Gate 1: integrate now`
Use this path if both selected off-the-shelf models satisfy the detector acceptance bar on the frozen slice set and on `basket_S6T7_post`.

Required actions:
- freeze the winning off-the-shelf `ball` and `hoop` models
- add model-level tests for those exact backends
- wire them into config, CLI, diagnostics, and the temporal tracker pipeline

`Gate 1: escalate`
Use this path if either task misses the acceptance bar after reasonable tuning.

Required actions:
- keep the best off-the-shelf model as the baseline for the failed task
- fine-tune only the failed task
- compare the fine-tuned result against the frozen off-the-shelf baseline with the same harness
- replace the baseline only if the gain is material and repeatable

## 12. V1 Deliverables

Detector V1 should deliver:
- an off-the-shelf detector bake-off result for `ball` and `hoop`
- one selected off-the-shelf `ball` backend or a justified escalation decision
- one selected off-the-shelf `hoop` backend or a justified escalation decision
- dense per-frame stabilized hoop output
- dense per-frame ball output with explicit missing frames where justified
- detector diagnostics artifact
- config and CLI support for selected real backends and local model paths
- model-level tests for each real backend
- short detector integration fixtures and tests
- a frozen evaluation slice set and ranked bake-off summary

## 13. Acceptance Criteria

Acceptance for this subproject should be detector-centered.

Required acceptance behavior:
- the off-the-shelf bake-off produces a ranked result for both `ball` and `hoop`
- a configured real backend that cannot initialize causes an immediate error
- a hoop backend that cannot establish a valid single-hoop track causes an immediate detector-stage error
- a ball backend that cannot establish a plausible trajectory causes an immediate detector-stage error
- on `data/video/indoor/basket_S6T7_post.mp4`, the detector path produces non-empty hoop observations
- on `data/video/indoor/basket_S6T7_post.mp4`, the detector path produces non-empty ball observations
- on `data/video/indoor/basket_S6T7_post.mp4`, possession is no longer uniformly `unknown` across all 206 frames
- if final events remain sparse after detector success, the resulting artifacts make it clear that the remaining issue is rule logic or thresholding rather than missing perception

Success for this subproject means:
- the off-the-shelf gate has been evaluated cleanly
- real detector backends are selected or a justified fine-tuning escalation has been made
- detector failures are explicit
- detector outputs are inspectable
- the rest of the event pipeline can finally operate on real dense observations

It does not yet mean:
- event quality is solved
- multi-hoop support exists
- sidecar-first workflows exist
- final detector accuracy is production-ready

## 14. Non-Goals

Detector V1 does not attempt:
- multi-hoop arbitration
- full-court active-hoop switching
- broadcast-video support
- automatic model download
- silent runtime fallback
- pose-driven detector refinement
- learned end-to-end event classification

## 15. Planned Next Step

After user review of this written spec, the next action is to use the `writing-plans` skill to produce a concrete implementation plan for the detector subproject.
