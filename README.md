# Mikado Judge

Automated fault detection for the [Mikado](https://en.wikipedia.org/wiki/Mikado_(game))
(pick-up sticks) board game using computer vision.

A camera above the playing field takes a "before" and an "after" photo of each turn.
The system finds every stick in both photos, matches them and decides whether a
**fault** occurred — i.e. whether any stick other than the one taken moved.

## Quickstart

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Run demo (image pair mode; --output/--no-show save the picture without a window)
python scripts/demo.py \
    --model weights/best.pt \
    --before before.jpg \
    --after  after.jpg

# 3. Run demo (live camera)
python scripts/demo.py --model weights/best.pt --camera 0
```

## How a turn is judged

```
before photo ─┐
              ├─ align (ORB + RANSAC homography: after → before)
after photo ──┘
   each photo:  detect (YOLO-OBB, single class: proposals only)
             →  refine (geometry measured from the pixels against the mat colour)
             →  colour (painted tips vs. fitted references, configs/colours.yaml)
   then:        match sticks (Hungarian) → judge → score
```

- **detect** (`mikado.detect`): the network only proposes where sticks are.
- **refine** (`mikado.mat`, `mikado.refine`): snaps each proposal onto the stick, finds
  both ends on the mat, drops false and duplicate proposals and estimates the pixel
  scale from the known stick length (180 mm).
- **colour** (`mikado.colour`): reads the colour class from the tips; `unknown` when
  both tips are hidden.
- **judge** (`mikado.judge`): the target is the stick that disappeared. Exactly one
  missing stick → it is the target and any other stick that moved is a fault. None
  missing → the stick that moved most is the target, two or more moved sticks are a
  fault. Two or more missing → no target (`ambiguous_target`; usually a missed
  detection), only moved sticks are a fault.
- **score** (`mikado.game`): points for the target's colour when the turn is not a
  fault and exactly one stick was removed; an unknown colour scores 0.

`mikado.pipeline.judge_turn` runs the whole chain; `demo.py`, `evaluate_judge.py` and
`notebooks/visualize_detections.ipynb` use it.

**Interim:** movement is still judged by comparing the boxes of the two refined
observations (centre shift in pixels, angle change). This is a stop-gap; direct pixel
measurement of movement is planned (see `docs/next_steps.md`).

## Judge a recorded turn (pixel path, new)

A second judge that works on the pixels of recorded clips, without the detector:

```bash
PYTHONPATH=src:. python scripts/judge_video.py recordings/VID_*.mp4 --output runs/game \
    [--reel runs/reel.mp4] [--slides runs/slides] [--reel-turns 2,4,5] [--px-per-mm 1.96]
PYTHONPATH=src:. python scripts/judge_video.py recordings/VID_*.mp4 --output runs/null --null-check
```

The clips are the turns of one game, in playing order. Per clip:

1. **Stills** (`mikado.stills`): the average of the quiet, hand-free frames before the hand
   enters and after it leaves. If the hand is in view from the first frame, the after-still
   of the previous clip is the before-still.
2. **Alignment** (`mikado.align.align_stills`): phase correlation, rigid ECC, then a robust
   (Tukey-weighted) similarity fit on the sticks, so that a stick that moved cannot pull the
   alignment; exposure matched. Correlation below `fine_alignment.min_correlation`: not judged.
3. **Change** (`mikado.change`): the taken stick is the region that was stick before and is mat
   after (pieces on one line are joined); movement of the other sticks is the brightness change
   at their edges divided by the edge gradient, in mm, grouped into segments along the sticks.
   When a neighbour slid into the place of the taken stick, the region is too wide for one
   stick; then the stick area that appeared next to it is subtracted, and a net loss of about
   one stick counts as one taken stick (its line is approximate).
4. **Verdict** (`mikado.turn.judge_stills`): segments on one line are merged into one moved
   stick. Five statuses:

   | Status | Banner | Meaning | Points |
   |---|---|---|---|
   | `ok` | OK +N (green) | one stick taken, nothing else moved | colour points if the colour reading is confident, else 0 |
   | `fault` | FAULT (red) | another stick moved clearly, or two or more sticks left their place | 0 |
   | `unclear` | CHECK (amber) | something may have moved, but the evidence is not enough; a person should look | 0, not counted as a fault |
   | `unfinished` | NOT FINISHED | nothing was taken and nothing moved | 0 |
   | `not_judged` | NOT JUDGED (grey) | a still is missing, a hand is in a still, or the alignment is bad | 0 |

   "Unclear" has two causes. (a) The camera moved: a hand-held phone also tilts, and a tilt
   leaves a residual of about `shift_px * (r / focal_px)^2` at distance `r` from the picture
   centre (`focal_px` from `turn.fov_deg`). This allowance is subtracted from each moved stick;
   if what is left is below `change.threshold_mm`, the movement is not confirmed. (b) Weak
   evidence: the confirmed movement covers less than `turn.min_confirmed_length_mm` of stick and
   none of it is above `turn.strong_factor` times the threshold. Readings above about
   `turn.saturation_mm` are lower bounds ("at least").

Output: `turn_NN.png` (before with the taken stick in green, after with each moved stick in red,
or amber when not confirmed, with its size in mm, verdict banner), `turn_NN.json`, `summary.md` / `summary.json` (one row
per turn), `overview.jpg`, `tips.jpg` (both tips of every taken stick with the colour reading,
for checking by eye), with `--reel` a demo video (opening card, clip, verdict card per turn,
closing table) and with `--slides` one 1920x1080 verdict card per turn plus `turn_table.png`. `--null-check` compares the two halves of
every quiet segment (nothing happened) and prints the largest displacement reading; the movement
threshold `change.threshold_mm` is 1.5 times that reading.

This path is new. Its thresholds come from 11 clips of one hand-held phone (720p, about
2 px/mm); check them (`--null-check`) for another camera. Colour on these clips is unreliable
(the references come from the photo camera).

## Data and training workflow

```
Videos → extract_frames.py → annotate tip-to-tip lines in CVAT → lines_to_obb.py
       → prepare_dataset.py → train.ipynb (Colab, full frames, imgsz 1280)
       → evaluate_sticks.py (choose confidence threshold) → fit_colours.py
```

## Project Structure

```
configs/          YAML configuration (classes, judge settings, colour references, dataset paths)
src/mikado/       Core library (detect, mat, refine, colour, pipeline, align, track, judge, game, visualize, utils;
                  pixel path: stills, change, turn)
scripts/          CLI scripts for data preparation, evaluation and inference
notebooks/        Google Colab training, evaluation and debug notebooks
tests/            pytest unit tests (synthetic images, no data needed)
docs/             Annotation and training guides
```

## Key Scripts

| Script | Purpose |
|--------|---------|
| `extract_frames.py` | Extract key frames from recorded game videos |
| `lines_to_obb.py` | Convert CVAT tip-to-tip polylines to YOLO-OBB labels |
| `cvat_to_yolo_obb.py` | Convert CVAT box annotations to YOLO-OBB format |
| `visualize_obb.py` | Draw labels on images to check the conversion |
| `prepare_dataset.py` | Build train/val dataset from frames + labels (split by session) |
| `split_dataset.py` | Re-split an existing dataset by game session |
| `fit_colours.py` | Fit the colour references (`configs/colours.yaml`) on labelled photos |
| `evaluate_sticks.py` | Stick-level evaluation in mm (found, false, end-point error, colour); `--conf` sweep |
| `run_inference.py` | Observe sticks (detect → refine → colour) on images or video |
| `semi_auto_label.py` | Generate pre-annotations for CVAT from the observer |
| `evaluate_judge.py` | Evaluate judge accuracy on labelled before/after pairs (CSV) |
| `demo.py` | Demo: image pair or live camera |
| `judge_video.py` | Judge recorded turns from the pixels; summary, pictures, demo reel, `--null-check` |

## Running Tests

```bash
pytest
```

## Configuration

All tunable values live in `configs/judge.yaml`; lengths are in millimetres and
converted with the measured pixel scale. Key settings:

- `detection.confidence_threshold` — depends on the weights; choose it per model with
  `evaluate_sticks.py --conf 0.15 0.2 0.25 0.3 0.35` on the val photos (default 0.25)
- `detection.input_size` — inference size, same as training (1280)
- `sticks.length_mm`, `sticks.width_mm`, `sticks.tip_length_mm` — the physical stick set
- `scale.px_per_mm` — fixed pixel scale, or `null` to measure it per frame
- `mat.*`, `refine.*` — mat colour model and geometry refinement
- `colour.references` — colour references file (`configs/colours.yaml`, fitted by `fit_colours.py`)
- `movement.centroid_displacement_px` (8), `movement.angle_change_deg` (1.5) — interim
  movement thresholds; `movement.iou_threshold` is `null` (off)
- `matching.max_centroid_distance_px` — maximum distance for stick matching (50)

Point values per colour are in `configs/classes.yaml`.

## Documentation

- [Annotation Guide](docs/annotation_guide.md) — how to label sticks in CVAT
- [Training Guide](docs/training_guide.md) — full workflow from data collection to trained model
