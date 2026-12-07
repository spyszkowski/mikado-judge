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

## Data and training workflow

```
Videos → extract_frames.py → annotate tip-to-tip lines in CVAT → lines_to_obb.py
       → prepare_dataset.py → train.ipynb (Colab, full frames, imgsz 1280)
       → evaluate_sticks.py (choose confidence threshold) → fit_colours.py
```

## Project Structure

```
configs/          YAML configuration (classes, judge settings, colour references, dataset paths)
src/mikado/       Core library (detect, mat, refine, colour, pipeline, align, track, judge, game, visualize, utils)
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
