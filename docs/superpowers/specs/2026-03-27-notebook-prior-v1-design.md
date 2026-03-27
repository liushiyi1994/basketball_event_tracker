# Notebook Prior Integration V1 Design

Date: 2026-03-27
Topic: notebook-prior-v1
Status: approved-for-planning pending user review of written spec

## 1. Goal

Integrate the checked-in notebook-style basketball perception pipeline into this repository as an upstream detector and event-prior layer, while keeping this repo's sidecar-oriented event derivation architecture as the system backbone.

This design is intentionally scoped to a first usable version that detects:
- `jump_shot_attempt`
- `layup_dunk_attempt`
- `made_basket`
- `block`

The purpose of V1 is to get a good first result for ball, rim, and shot-related event detection that the user can inspect before expanding the event set.

## 2. Current Project Status

The repository already contains meaningful downstream infrastructure:
- TrackID3x3-style player tracking ingest
- typed frame and event schemas
- CLI orchestration
- sidecar artifact export
- heuristic possession logic
- event modules for shot, scoring, pass, dribble, and rebound

The main blocker is the dense perception layer:
- `StubBallTracker` returns no ball observations
- `StubHoopDetector` returns no hoop observations
- the CLI currently builds only stub backends

As a result, checked-in runs show:
- empty `ball_tracks.jsonl`
- `unknown` possession for all frames
- no emitted event segments

This V1 design does not replace the repo. It fills the missing perception and prior layer so the existing pipeline can produce meaningful outputs.

## 3. V1 Scope

### 3.1 In scope

Use notebook-derived model outputs for:
- ball detection
- rim detection
- `player-jump-shot`
- `player-layup-dunk`
- `ball-in-basket`
- `player-shot-block`

Export final canonical V1 events:
- `jump_shot_attempt`
- `layup_dunk_attempt`
- `made_basket`
- `block`

Also export auxiliary evidence so a run is inspectable:
- framewise ball detections
- framewise rim detections
- framewise class-prior hits from the notebook
- confidence values
- matched track IDs when available

### 3.2 Out of scope for V1

Do not integrate these notebook components yet:
- SAM2 player tracking
- team clustering
- jersey OCR
- player recognition

Do not make these final events part of V1:
- `pass`
- `dribble`
- `rebound`

V1 should keep the implementation tight around shot-related events only.

## 4. Source Notebook Capabilities and How They Map Here

The checked-in notebook includes an object detector with basketball-specific classes such as:
- `ball`
- `rim`
- `player-jump-shot`
- `player-layup-dunk`
- `player-shot-block`
- `ball-in-basket`
- `player-in-possession`

The notebook should be treated as a source of perception signals and semantic priors. This repository remains responsible for:
- orchestration
- artifact writing
- player-track alignment
- canonical event labeling

Mapping from notebook outputs into this repository:
- notebook `ball` -> `BallObservation`
- notebook `rim` -> `HoopObservation`
- notebook event/action classes -> auxiliary framewise prior evidence
- repo event logic -> final canonical event labels

## 5. Architecture

### 5.1 High-level boundary

The notebook-backed model integration should plug in at the detector layer. It should not replace the CLI, schema, export, or frame-indexed processing patterns that already exist in this repo.

### 5.2 Module responsibilities

`src/cli/derive_events.py`
- remains the main entry point
- loads configured real backends instead of hard-coded stubs
- writes canonical artifacts and run metadata

`src/detectors/`
- hosts real notebook-backed adapters
- converts model output into typed `BallObservation` and `HoopObservation`
- exposes framewise action priors for shot-related classes

`src/state/`
- remains available, but is not the primary driver for V1 shot-related labels
- possession can still be written when useful, but V1 does not depend on possession quality to detect the first three event families

`src/events/`
- replaces generic `shot_attempt` usage with two explicit categories:
  - `jump_shot_attempt`
  - `layup_dunk_attempt`
- adds a `block` event path driven primarily by shot-block priors
- keeps `made_basket` logic prior-assisted by `ball-in-basket` and optionally ball-rim geometry

`src/export/`
- writes final canonical event outputs
- writes auxiliary evidence outputs for review and debugging

### 5.3 What stays unchanged

These existing project choices remain intact:
- TrackID3x3 as the source of player track IDs
- frame-indexed sidecar outputs
- repo-owned canonical event schema
- deterministic run metadata and artifact writing

## 6. Data Flow

### 6.1 Per-frame perception and prior extraction

For each frame:
1. run the notebook-backed detector
2. collect `ball` and `rim` detections
3. collect action-prior detections:
   - `player-jump-shot`
   - `player-layup-dunk`
   - `ball-in-basket`
   - `player-shot-block`
4. normalize all outputs into typed internal rows

### 6.2 Track alignment

The repo should align notebook prior boxes to TrackID3x3 player tracks on the same frame using bbox overlap or nearest-center matching.

This produces:
- actor track ID for shot attempts when the prior box matches a player track
- optional target or secondary track assignments for later use

If attribution is ambiguous, the event should still be allowed to fire with a null actor rather than forcing an incorrect ID.

### 6.3 Event derivation

Notebook priors become evidence streams. Final event rows are emitted by repo logic using those priors plus local timing and geometry checks.

### 6.4 Export

Each run writes:
- canonical event outputs
- ball track sidecar
- hoop track sidecar
- auxiliary evidence sidecar
- run metadata

## 7. Event Semantics

### 7.1 `jump_shot_attempt`

Primary trigger:
- one or more `player-jump-shot` detections in a short frame window

Optional strengthening signals:
- visible ball in the same local window
- visible rim in the same local window
- plausible actor-track match

Actor attribution:
- assign `actor_track_id` by matching the jump-shot prior box to a TrackID3x3 player box
- if no confident match exists, leave the actor null

### 7.2 `layup_dunk_attempt`

Primary trigger:
- one or more `player-layup-dunk` detections in a short frame window

Optional strengthening signals:
- visible ball near the actor or rim
- local rim proximity
- plausible actor-track match

Actor attribution follows the same policy as `jump_shot_attempt`.

### 7.3 `made_basket`

Primary trigger:
- `ball-in-basket`

Secondary support when available:
- ball trajectory relative to rim
- local temporal overlap with an active shot attempt window

Association rule:
- when possible, link `made_basket` to the most recent active shot attempt window
- if no plausible shot window exists, still allow the made basket to be exported as an independent canonical event

### 7.4 `block`

Primary trigger:
- `player-shot-block`

Strengthening signals:
- overlap with an active shot-attempt window
- local ball visibility
- local spatial consistency between the blocking prior and nearby player tracks

Attribution policy:
- shooter can be inherited from the active shot-attempt window when available
- blocker ID may be assigned if a non-shooter player track can be matched confidently
- otherwise, leave the blocker actor null in V1 instead of forcing a wrong ID

## 8. Artifact Design

### 8.1 Canonical outputs

V1 final event outputs should contain only:
- `jump_shot_attempt`
- `layup_dunk_attempt`
- `made_basket`
- `block`

### 8.2 Auxiliary evidence outputs

Add a sidecar artifact for notebook evidence, for example `event_priors.jsonl`, keyed by `video_id + frame_idx`.

Each row should be able to record:
- detected prior labels present on the frame
- per-prior confidence
- bbox geometry
- matched track IDs when available
- supporting notes such as `matched_by_iou` or `unmatched`

This artifact is necessary because the user explicitly wants the notebook-derived signals preserved for inspection rather than hidden behind final labels.

### 8.3 Human-review image outputs

Evaluation should also produce image artifacts for human review rather than relying only on JSON sidecars.

At minimum, V1 evaluation outputs should include:
- sampled annotated frames showing `ball` and `rim` detections
- sampled annotated frames showing action-prior boxes such as `player-jump-shot`, `player-layup-dunk`, `ball-in-basket`, and `player-shot-block`
- event review frames around each emitted canonical event
- clear overlays for matched track IDs when actor attribution is available

Preferred output shape:
- an `evaluation_images/` directory under the run output
- stable filenames keyed by event type, frame index, and clip or video ID

The purpose of these images is fast manual validation:
- confirm the detector is looking at the right object
- confirm the prior class is reasonable
- confirm actor attribution is plausible
- confirm the final canonical event is supported by visible evidence

### 8.4 Ball and hoop outputs

Continue writing:
- `ball_tracks.jsonl`
- `hoop_tracks.jsonl` if added in this phase

These should reflect notebook-backed detections after any light temporal cleanup used by the detector adapter.

## 9. Error Handling

V1 should fail fast and visibly when:
- notebook-backed model dependencies are missing
- configured model files are missing or incompatible
- the requested runtime device is unavailable
- detector inference fails for the configured backend
- the adapter cannot produce usable ball or rim detections for a run that is expected to use them

There should be no silent fallback to stub detectors.

If a prior stream is partially missing, the run may continue only if the remaining configured V1 labels are still derivable in a principled way. Example:
- missing `player-shot-block` may disable `block`
- missing `ball-in-basket` may weaken `made_basket`

That degradation must be explicit in diagnostics.

## 10. Testing Strategy

### 10.1 Software-level tests

Add tests for:
- notebook-output parsing and normalization
- player-track matching for actor attribution
- splitting `shot_attempt` into `jump_shot_attempt` and `layup_dunk_attempt`
- auxiliary evidence export
- fail-fast backend initialization

### 10.2 Fixture-based integration tests

Add a small synthetic or captured fixture path that exercises:
- jump-shot prior -> canonical jump-shot event
- layup/dunk prior -> canonical layup/dunk event
- ball-in-basket prior -> made basket
- shot-block prior -> block

### 10.3 Human-review evaluation outputs

The evaluation path must generate annotated image outputs for manual review.

Required review images:
- detection snapshots for ball and rim quality checks
- prior snapshots for shot, layup/dunk, made-basket, and block evidence
- event-window snapshots for every emitted canonical event on the reviewed clip

These images are part of the acceptance surface for V1 because the user wants to examine results visually before expanding to more events.

### 10.4 Deferred evaluation

Model ranking and broader bake-off work are still valid future steps, but they are not required before this narrower V1 integration if the notebook-backed detector is the chosen first backend.

## 11. V2 Backlog

V2 should explicitly revisit:
- `pass`
- `dribble`
- `rebound`
- deeper use of ball-track continuity and possession state
- use of `player-in-possession` as a dribble-support prior
- richer actor-target attribution
- broader event taxonomy beyond shot-related actions

This backlog should remain documented so the project does not lose sight of the remaining event scope after V1 ships.

## 12. Recommended Implementation Order

1. add a notebook-backed detector/prior adapter
2. replace hard-coded stub backend construction with configurable real backend loading
3. add auxiliary evidence schema and export
4. split `shot_attempt` into `jump_shot_attempt` and `layup_dunk_attempt`
5. add prior-assisted `made_basket`
6. add prior-assisted `block`
7. add integration tests and diagnostics

This order minimizes risk by connecting real perception first, then adding canonical label logic, then tightening validation.
