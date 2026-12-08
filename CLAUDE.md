# Mikado Judge

## What This Project Is

A computer vision system that acts as an automated judge for the
Mikado (pick-up sticks) board game. In Mikado, players take turns
removing sticks from a tangled pile. The rule is: you may only move
the stick you are trying to pick up. If any OTHER stick moves during
your turn, that is a "fault" and your turn ends.

The system uses a camera (mobile phone) pointed at the playing field
to detect all sticks, track them across frames, and determine whether
a fault occurred — i.e., whether any non-target stick moved during a
player's turn.


## Technical Architecture

```
before photo ─┐
              ├─ align: ORB + RANSAC homography warps "after" onto "before"
after photo ──┘
  each photo (StickObserver, mikado.pipeline):
     detect  — YOLO-OBB, one class: proposals only
     refine  — line, ends and pixel scale measured from the pixels (mat colour model)
     colour  — tip colour vs. fitted references (configs/colours.yaml)
  match sticks (Hungarian) → judge (target + moved sticks) → score (game)
```

`mikado.pipeline.judge_turn(before, after, observer, aligner, matcher, judge)`
is the one function that runs a turn; demo.py, evaluate_judge.py and
notebooks/visualize_detections.ipynb all use it.

**Interim:** movement is still judged by comparing two refined observations
(box centre shift in pixels and angle change). This is a stop-gap until movement
is measured directly in the pixels (see `docs/next_steps.md`).

### Core Pipeline (Phase 1)

1. **Frame capture**: a "before" and an "after" frame per player turn
   (manual trigger).

2. **Frame alignment** (`align.py`): ORB features + RANSAC homography;
   the after frame is warped onto the before frame before anything else.

3. **Stick detection** (`detect.py`): YOLO-OBB proposes sticks (single class,
   full frame at imgsz 1280, class-agnostic NMS). The confidence threshold
   depends on the weights and is chosen per model with
   `scripts/evaluate_sticks.py --conf ...`.

4. **Geometry refinement** (`mat.py`, `refine.py`): a per-frame colour model of
   the mat separates mat from stick pixels; each proposal is snapped sideways
   onto the stick, both ends are found where the stick meets the mat (hidden
   ends are placed with the known length), mostly-mat proposals and duplicates
   are dropped, the pixel scale is measured from the stick length.

5. **Colour** (`colour.py`): CIELAB of the more colourful tip minus the body,
   nearest class centre of the fitted references; `unknown` if no tip is usable.

6. **Stick matching** (`track.py`): Hungarian algorithm on centroid distance,
   angle difference and colour class mismatch. Unmatched before-sticks =
   removed, unmatched after-sticks = new.

7. **Fault judgment** (`judge.py`). The target is the stick that was taken:

   | Sticks that disappeared | Target | Fault |
   |---|---|---|
   | exactly one | that stick | any matched stick moved |
   | none | the stick that moved most, if any moved | two or more sticks moved |
   | two or more | none (`ambiguous_target=True`) | any matched stick moved |

   A matched stick "moved" when its centre shifted more than
   `movement.centroid_displacement_px` or it turned more than
   `movement.angle_change_deg` (interim values). The IoU test is off
   (`movement.iou_threshold: null`): for a long thin box IoU reacts far below
   what a box can measure.

8. **Scoring** (`game.py`): points for the target's colour when the turn is not
   a fault, exactly one stick was removed and the target is not ambiguous;
   unknown colour scores 0.

### Planned (agreed; details and order in `docs/next_steps.md`)

- **Measure movement in the pixels** (milestone 2): align the two stills, find the
  taken stick from the pixels, measure every other stick in mm. Built per camera.
  Replaces the box comparison and `track.py`.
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

Do not track sticks by box centres and angles: boxes cannot resolve the movements
that matter (see `docs/next_steps.md`).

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
Small movements (1-2 mm) can constitute a fault. Frame alignment is critical;
the current box comparison is interim and is to be replaced by direct pixel
measurement.

### Challenge 3: Hand occlusion
- Phase 1: before/after frames (hand not in frame)
- Phase 2: MediaPipe hand segmentation to mask the hand region

### Challenge 4: Camera instability
- ORB + RANSAC homography alignment between frames
- Too few inliers: the alignment is reported as unreliable

### Challenge 5: Stick identity across frames
- Hungarian algorithm on centroid distance (0.4), angle difference (0.3)
  and colour class (0.3)
- Unmatched sticks in before = removed; unmatched in after = false
  positives or previously hidden sticks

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
- **NumPy / SciPy** — geometry, Hungarian algorithm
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
│   ├── pipeline.py                 # StickObserver, build_observer, judge_turn
│   ├── align.py                    # Frame alignment (homography)
│   ├── track.py                    # Stick matching across frames
│   ├── judge.py                    # Target and fault rules
│   ├── game.py                     # Players, turns, scoring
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
Sections: `movement` (interim thresholds, IoU off), `matching`, `alignment`,
`detection` (confidence threshold per model, input size 1280), `sticks`
(length 180 mm, width 3 mm, tip 23 mm), `scale` (`px_per_mm: null` = measure
per frame), `mat`, `refine`, `colour` (`references: configs/colours.yaml`).
Every length is in mm and converted with the pixel scale. Code defaults equal
the YAML values (checked by `tests/test_pipeline.py`).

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
`build_observer(model, config, colours)`; `judge_turn(...)` → `TurnJudgment`
(judgment, both observations, alignment).

### src/mikado/judge.py
`Judge.judge(MatchResult)` → `JudgmentResult(fault, target_stick, moved_sticks,
all_movements, removed_sticks, new_sticks, ambiguous_target)`; rules in the
table above.

### src/mikado/game.py
Players, turns, scoring of `result.target_stick` (see step 8).

### scripts/evaluate_sticks.py
The number that matters for a detector: sticks found, false sticks, duplicates,
end-point error in mm, colour accuracy, against labelled photos. `--conf` takes
several values and prints one "after refine + colour" row per value.

### scripts/fit_colours.py
Fits `configs/colours.yaml` on the train photos (labels with colour ids).

### scripts/demo.py
Image pair (`--before/--after`, `--output`, `--no-show`) or live camera
(`--camera`); draws matched sticks (green ok, red moved, orange target),
removed (magenta) and new (cyan) sticks and the verdict.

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
- Dataclasses for Stick, JudgmentResult, GameState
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
6. The full pipeline works: given before + after images and a trained
   model, the system correctly identifies whether a fault occurred
7. demo.py provides a visual demonstration of the system
8. All core modules have basic unit tests
9. lines_to_obb.py correctly converts CVAT polyline annotations to YOLO-OBB labels
10. visualize_obb.py shows the generated OBBs overlaid on images for verification