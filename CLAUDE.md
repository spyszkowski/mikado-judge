# Mikado Judge

## What This Project Is

A computer vision system that acts as an automated judge for the
Mikado (pick-up sticks) board game. In Mikado, players take turns
removing sticks from a tangled pile. The rule is: you may only move
the stick you are trying to pick up. If any OTHER stick moves during
your turn, that is a "fault" and your turn ends.

The system uses a camera (mobile phone) pointed at the playing field.
From a before- and an after-still of each turn it finds the stick that
was taken and measures, in the pixels, whether any other stick moved —
i.e., whether a fault occurred.


## Technical Architecture

One judge: `mikado.turn.judge_stills(before, after, config)`. demo.py,
evaluate_judge.py, judge_video.py and notebooks/visualize_detections.ipynb use it.

```
before-still ─┐
              ├─ align on the mat (texture search + robust fit; sticks only as a check)
after-still ──┘
  taken stick: "stick before, mat after" (mat masks)              mikado.change
  movement:    stage 1 normal-flow change score proposes candidates mikado.change
               stage 2 precise measurement of each candidate      mikado.measure
  verdict:     ok / fault / unclear / unfinished / not_judged     mikado.turn
  score:       game flow                                          mikado.game
```

### Core Pipeline

1. **Stills** (`stills.py`): for recorded clips, the average of the quiet,
   hand-free frames before and after the hand (never the same frames twice); a hand
   in a still, invalid stills or a mat without colour (`mat.min_chroma`): not judged.
   The camera scale before measuring has one source, `scale.py` `capture_scale`
   (`scale.px_per_mm`, else `scale.assumed_px_per_mm` checked against the stick
   widths): hand test, alignment, scale bootstrap.

2. **Alignment** (`align.py`, `align_stills`): the reference is the mat
   (`fine_alignment.reference: mat`), not the sticks: integer search and robust
   Lucas-Kanade on the mat texture, translation -> rigid -> similarity (least
   flexible model the data support, no homography); `reference_ok` from textured
   area, spread and nominal corner precision. Sticks are a check afterwards
   (common stick shift, per-cell mat residual = registration envelope).
   `identity` for a fixed camera; `sticks` = legacy, never ok. ORB + RANSAC
   (`FrameAligner`) is the fallback start when ECC fails.

3. **Taken stick** (`change.py`, `find_changes`): lost support (stick before, mat
   after) always together with gained support (mat before, stick after): one width
   lost + gained nearby = a stick that moved (`FarMove`, measured), not taken; two
   widths = two taken, or one taken (ambiguous) + one moved; ends not both found =
   `approximate`, the rest of its footprint uncertain.

4. **Movement, stage 1** (`change.py`): the normal-flow *change score* at the
   stick edges above `change.candidate_score` proposes candidate sticks. Not a
   displacement (saturates, not monotonic, no error estimate): never printed in mm.

5. **Movement, stage 2** (`measure.py`): millimetres come from here only. Each
   candidate is extended along its stick (tracked station by station, crossings
   bridged) to the longest clean stretch; profiles across the stick every 1 mm;
   bounded search (profile correlation over `measure.search_mm`, second-best peak
   clearly worse, else not measured), then gain/offset-normalised 1-D Lucas-Kanade,
   iterated, robust weighted line fit `shift(s) = a + b*s`; each edge alone and the
   reverse direction must agree (else not measured). Reported per stick:
   displacement inside the stretch (never extrapolated), standard error, *score* =
   displacement / standard error (a measurement score, not a significance),
   stretch length. Covariance inflated for correlated stations
   (`measure.correlation_length_mm`, from the null check).

6. **Verdict** (`turn.py`, `verdict`: the one implementation of the table):
   confirmed when displacement >= `movement.min_displacement_mm`, score >=
   `movement.min_score` (both from the null check) and the review hint of the
   registration (mat residual; tilt allowance for legacy stick-aligned footage) does
   not explain it; weak when only the score fails; tilt when the hint could explain it.

   | Sticks that left their place | Other sticks with confirmed movement | Status |
   |---|---|---|
   | exactly one, identified | none | `ok` |
   | exactly one | one or more | `fault` |
   | none | none | `unfinished` |
   | none | exactly one | `unfinished` (the player may still be working on that stick) |
   | none | two or more | `fault` |
   | two or more | any | `fault` |

   `unclear`: possible but not confirmed movement, or no usable reference, or the taken stick
   is ambiguous. `not_judged`: stills missing, hand in a still, invalid input.

   `checked_fraction`: share of the stick edges on measurable stretches.
   `combine_cameras`: several cameras of one turn (primary gives taken stick,
   colour, points; most severe status of the cameras that judged; an `ok` from
   another camera never makes an unidentified primary `ok`: `unclear`).

7. **Colour** (`colour.py`): CIELAB of the more colourful tip minus the body
   (tip windows at physical distances from the ends: `colour.tip_window` x
   `sticks.tip_length_mm`; sticks still there after are masked), nearest class
   centre of the fitted references. Read only when the taken stick's full length is
   known (both ends found); otherwise, or below the confidence floor, `unknown`:
   points *pending* (`points: null`, card "OK, colour unknown: points pending"),
   never 0. A CHECK card names the value without adding it ("a blue stick, worth 10").

8. **Scoring** (`game.py`): points on ok (pending when the colour is unknown:
   `pending_points`, `resolve_points`); fault ends the player's turn; unclear and
   not_judged wait for the players' decision; unfinished keeps the attempt open.

**Photo observation** (not used by the judge): detect (YOLO-OBB proposals) →
refine (geometry from the pixels, `mat.py`, `refine.py`) → colour, in
`pipeline.StickObserver`; used by run_inference.py, evaluate_sticks.py,
semi_auto_label.py and for training.

### Planned (agreed; details and order in `docs/next_steps.md`)

- **Measure movement in the pixels** (milestone 2): done for one camera (stages 1
  and 2 above); the per-camera structure exists (`combine_cameras`), no command line
  for several cameras yet.
- **Ground truth from Blender** (milestone 3) and **better capture** (milestone 4:
  fixed camera, 4K, markers on the mat).
- **Live video** (milestone 5): hand mask, movement on every frame, turn detection,
  a pile model that persists through the game.
- **Second camera, optional** (milestone 6): one fixed top camera stays the default;
  a low side camera adds vertical movement and a view past the hand. A turn is a
  fault if any camera sees a non-target stick move.
- **Stick set profiles** (milestone 7): other lengths, colours and markings as one
  configuration per set. Mixed lengths, mixed sets and automatic recognition of an
  unknown set are rejected.

Do not judge movement by box centres and angles: boxes cannot resolve the movements
that matter (see `docs/next_steps.md`). The box comparison was removed.

## Domain Knowledge: Mikado Sticks

A standard Mikado set contains 41 sticks:
- 1 Mikado stick (spiral/special pattern) — 20 points
- 5 Mandarin sticks (blue tips) — 10 points each
- 5 Japanese sticks (red tips) — 5 points each
- 15 Chinese sticks (yellow tips) — 2 points each
- 15 Bonzai sticks (green tips) — 3 points each

Note: Stick colors and point values vary by set. The classes should
be configurable in configs/classes.yaml. The user's set may use
different colors — what matters is that sticks are distinguishable
by the color of their tips.

The sticks are thin wooden dowels, 180 mm long and 3 mm in diameter, with
23 mm painted tips (`sticks` section of configs/judge.yaml).
When piled up, there is heavy overlap and occlusion.


## Key Technical Challenges

### Challenge 1: Thin overlapping objects
A stick is about 1777 x 28 px in a 4624x3472 photo. The detector sees the full
frame at imgsz 1280 (about 490 x 8 px per stick) and only has to propose
sticks; precise geometry comes from refine at full resolution. Train and
infer on whole frames so that every training box is a whole stick.

### Challenge 2: Precise movement detection
Small movements (1-2 mm) can constitute a fault. Alignment to a fraction of a
pixel and a measurement per stick stretch with a standard error (`measure.py`);
thresholds from the null check (0.44 mm and score 51 on the 720p hand-held clips,
aligned on the mat; registration residuals of the hand-held camera dominate).

### Challenge 3: Hand occlusion
- Phase 1: before/after frames (hand not in frame)
- Phase 2: MediaPipe hand segmentation to mask the hand region

### Challenge 4: Camera instability
- Sub-pixel alignment of the stills on the mat, not on the sticks (`align_stills`,
  `fine_alignment.reference`); a correlation below `fine_alignment.min_correlation`
  is not judged; no usable mat texture: no `ok` ("no independent reference")
- A tilt of a hand-held camera leaves a residual a similarity cannot remove (no
  homography without a planar reference of known geometry): the local residual of
  the mat is measured and used as a review hint, so such turns can come out
  "unclear". `turn.fov_deg` (tilt allowance) only for legacy stick-aligned footage.
- A fixed camera with markers (milestone 4) is the real fix.

### Challenge 5: Stick identity across frames
- Not needed: each stick stretch is compared with itself in the aligned stills;
  the taken stick is the region that was stick before and is mat after

### Challenge 6: Limited training data and hardware
Training happens on Google Colab (T4). The dataset is small (68 labelled
photos). Transfer learning from pretrained OBB weights, strong geometric
augmentation, optional Blender synthetic data at 1280x960.

### Challenge 7: Annotation efficiency
Annotating rotated bounding boxes is extremely slow for thin objects.
We use a 2-point polyline annotation method: annotate each stick as
a line from tip to tip, then convert to OBB with configurable
thickness. This reduces annotation time by ~80%. The tradeoff is
that box width is approximate (uniform per class), but stick width
variation is minimal and does not significantly impact detection.

### Annotation Workflow
Sticks are annotated as 2-point polylines in CVAT (not rotated
bounding boxes). This is dramatically faster — two clicks per stick
instead of draw + rotate + resize. A conversion script
(`scripts/lines_to_obb.py`) generates YOLO-OBB format labels by
adding a configurable thickness around each line.

Pipeline:
```
Annotate polylines in CVAT (2 points per stick: tip to tip)
  → Export as "CVAT for images 1.1" XML
  → lines_to_obb.py converts to YOLO-OBB .txt labels
  → visualize_obb.py to verify the conversion looks correct
  → prepare_dataset.py to organize train/val splits
```

Thickness per stick class is configured in `configs/classes.yaml`
under `thickness_px` (28 px for the 4624x3472 phone photos). Use
`scripts/visualize_obb.py` to verify the conversion looks correct before
training. The colour labels are still required: the detector is trained
single-class, but `scripts/fit_colours.py` fits the colour references from them.

## Tech Stack

- **Python 3.10+**
- **Ultralytics YOLO** (v26 preferred, v11 as fallback) — OBB task
- **OpenCV** — frame processing, homography, visualization
- **NumPy / SciPy** — geometry, measurement
- **MediaPipe** — hand segmentation (Phase 2)
- **CVAT** — annotation tool (external, not part of codebase)
- **Google Colab** — training (via notebooks/)
- **Google Drive** — dataset and model weight storage


## Project Structure

```
mikado-judge/
├── CLAUDE.md / README.md / pyproject.toml
├── configs/
│   ├── classes.yaml                # Class names (colours), points, label thickness
│   ├── colours.yaml                # Colour references (written by fit_colours.py)
│   ├── dataset_colab.yaml          # Dataset paths for Colab training
│   ├── dataset_local.yaml          # Dataset paths for local evaluation
│   └── judge.yaml                  # All tunable values of the pipeline
├── src/mikado/
│   ├── detect.py                   # Stick dataclass, YOLO-OBB wrapper, label reader
│   ├── mat.py                      # Mat colour model (chromaticity, local grid)
│   ├── refine.py                   # Geometry refinement of proposals, pixel scale
│   ├── colour.py                   # Tip colour features and classifier
│   ├── pipeline.py                 # StickObserver, build_observer (photo observation)
│   ├── stills.py                   # Stills from recorded clips (quiet, hand-free frames)
│   ├── align.py                    # Sub-pixel still alignment; ORB homography fallback
│   ├── change.py                   # Taken stick; stage-1 movement candidates (normal flow)
│   ├── measure.py                  # Stage 2: precise stretch measurement; coverage
│   ├── turn.py                     # judge_stills, verdict, combine_cameras
│   ├── game.py                     # Players, turns, scoring from TurnResult
│   ├── hand_mask.py                # MediaPipe hand masking (Phase 2)
│   ├── visualize.py                # Debug overlays and result display
│   └── utils.py                    # OBB geometry helpers
├── scripts/                        # see README "Key Scripts"
├── notebooks/
│   ├── train.ipynb                 # Colab training + stick-level evaluation
│   ├── evaluate.ipynb              # Model evaluation (mAP + stick-level table)
│   └── visualize_detections.ipynb  # Debug visualisation of one turn
├── tests/                          # pytest; synthetic renderer in tests/helpers.py
└── docs/
    ├── annotation_guide.md
    └── training_guide.md
```

## File Details

### configs/judge.yaml
Sections: `alignment` (ORB fallback), `detection` (confidence threshold per
model, input size 1280), `sticks` (length 180 mm, width 3 mm, tip 23 mm),
`scale` (`px_per_mm: null` = measure), `mat`, `refine`, `colour`
(`references: configs/colours.yaml`), and for the judge `stills`,
`fine_alignment`, `change`, `turn`, `measure`, `movement` (thresholds from the
null check, with the rule in the comments). Every length is in mm and converted
with the pixel scale. Code defaults equal the YAML values (checked by
`tests/test_pipeline.py` and `tests/test_turn.py`).

### configs/classes.yaml
`names` (0 mikado, 1 blue, 2 red, 3 yellow, 4 green), `points` per colour,
`thickness_px` for polyline → OBB conversion (28 px at 4624x3472).

### src/mikado/detect.py
`Stick` (corners, class id/name = colour, confidence, hidden ends, cut by
border); `Detector` (Ultralytics YOLO-OBB, YOLO11 and YOLO26 output, single- or
multi-class weights; the class it predicts is ignored downstream);
`sticks_from_label_file`.

### src/mikado/pipeline.py
`StickObserver.observe(frame)` → `Observation(sticks, px_per_mm, mat)`;
`build_observer(model, config, colours)` (photo observation, not the judge).

### src/mikado/turn.py
`judge_stills(before, after, config, px_per_mm, classifier, points)` →
`TurnResult(status, reason, taken, moved_sticks, measured, unmeasured,
checked_fraction, ...)`; `prepare_turn` / `judge_prepared` (the slow part
once per turn); `verdict`; `combine_cameras(results, primary)`.

### src/mikado/measure.py
`find_stretch` (snap a rough line onto its stick, track it), `measure_stretch`
(LK per station, robust line fit) → `StretchMeasurement(displacement_mm,
standard_error_mm, score, n_stations, stretch_length_mm, ...)`; `survey_coverage`.

### src/mikado/game.py
`GameManager.record_result(TurnResult)` (see step 8), `decide`, `pending_decisions`.

### scripts/evaluate_sticks.py
The number that matters for a detector: sticks found, false sticks, duplicates,
end-point error in mm, colour accuracy, against labelled photos. `--conf` takes
several values and prints one "after refine + colour" row per value.

### scripts/fit_colours.py
Fits `configs/colours.yaml` on the train photos (labels with colour ids).

### scripts/demo.py
Image pair (`--before/--after`, `--output`, `--no-show`) or live camera
(`--camera`, keys b / a); `judge_stills`, draws the taken stick (green) and the
moved sticks (red confirmed, amber weak / tilt) with the verdict.

### scripts/evaluate_judge.py
CSV `before_image, after_image, expected_fault[, max_move_mm, kinds]`; confusion
matrix (unclear / not_judged separate), detection rate by movement size and kind.

### scripts/judge_video.py
Recorded clips of one game → stills → `judge_prepared` per turn; summary, pictures,
reel, slides; `--null-check` gives the thresholds.

### notebooks/train.ipynb — training defaults
- model: `BASE_MODEL = 'yolo26s-obb.pt'`, `single_cls=True` (label files keep
  their colour ids for fit_colours.py); measured on the 14 val photos after
  300 epochs at confidence 0.25: 160/168 sticks found, 1 duplicate, 5 false,
  end-point error 0.49 mm median (120 epochs was clearly worse)
- full frames, `imgsz=1280`, `batch=4` (T4)
- `epochs=300`, `patience=80`, `cache='ram'`
- augmentation: `degrees=180, flipud=0.5, fliplr=0.5, mosaic=0.5,
  close_mosaic=20, scale=0.3, translate=0.1, hsv_h=0.015, hsv_s=0.5, hsv_v=0.3`
- optimizer and loss weights: library defaults
- optional synthetic data (`SYNTHETIC_COUNT`) rendered with mikado-blender at
  `--resolution default` (1280x960) and copied into the train split
- afterwards: `model.val`, `evaluate_sticks.py` sweep over
  `--conf 0.15 0.2 0.25 0.3 0.35` (copy the best value into
  `detection.confidence_threshold`), sample predictions, weights to Drive,
  `fit_colours.py` on the train split

## Code Style and Conventions

- Use type hints everywhere
- Dataclasses for Stick, TurnResult, GameState
- All thresholds and parameters come from configs/judge.yaml — no magic numbers
- Logging with Python's logging module, not print()
- All scripts use argparse with --help
- Tests use pytest with fixtures for sample OBB data

## What NOT to Do

- Don't hardcode any file paths — always use config files or CLI args
- Don't include any .pt model files or training data in the repo
- Don't build a GUI framework — keep it CLI and OpenCV windows for now
- Don't implement real-time video tracking in Phase 1 — just before/after
- Don't try to detect "which stick the player is touching" in Phase 1 —
  just detect which stick was removed (disappeared between frames)

## Definition of Done (Phase 1)

The project is "done" for Phase 1 when:
1. extract_frames.py can extract key frames from recorded videos
2. cvat_to_yolo_obb.py can convert CVAT annotations to YOLO format
3. prepare_dataset.py can build a training-ready dataset
4. train.ipynb can train a YOLO-OBB model on Colab
5. run_inference.py can run the trained model on a new image/video
6. The full pipeline works: given before + after images, the system
   correctly identifies whether a fault occurred
7. demo.py provides a visual demonstration of the system
8. All core modules have basic unit tests
9. lines_to_obb.py correctly converts CVAT polyline annotations to YOLO-OBB labels
10. visualize_obb.py shows the generated OBBs overlaid on images for verification