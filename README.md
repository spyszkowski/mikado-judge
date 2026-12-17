# Mikado Judge

Automated fault detection for the [Mikado](https://en.wikipedia.org/wiki/Mikado_(game))
(pick-up sticks) board game using computer vision.

A camera above the playing field takes a "before" and an "after" still of each turn.
The judge works on the pixels of the two stills: it finds the stick that was taken and
measures whether any other stick moved, to a fraction of a millimetre — i.e. whether a
**fault** occurred. It needs no detector.

## Quickstart

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Judge an image pair (--output/--no-show save the picture without a window)
PYTHONPATH=src:. python scripts/demo.py --before before.png --after after.png

# 3. Live camera: 'b' captures the before-still, 'a' the after-still and judges
PYTHONPATH=src:. python scripts/demo.py --camera 0

# 4. Judge recorded turns (clips of one game, in playing order)
PYTHONPATH=src:. python scripts/judge_video.py recordings/VID_*.mp4 --output runs/game \
    [--reel runs/reel.mp4] [--slides runs/slides] [--reel-turns 2,4,5] [--px-per-mm 1.96]
PYTHONPATH=src:. python scripts/judge_video.py recordings/VID_*.mp4 --output runs/null --null-check
```

## How a turn is judged

One function, `mikado.turn.judge_stills(before, after, config)`, used by `demo.py`,
`evaluate_judge.py`, `judge_video.py` and `notebooks/visualize_detections.ipynb`:

```
before-still ─┐
              ├─ align (phase correlation, rigid ECC, robust similarity fit on the sticks)
after-still ──┘
   taken stick:  "stick before, mat after" (mat masks of both stills)
   movement:     stage 1  normal flow at the stick edges proposes candidate sticks
                 stage 2  each candidate is measured on the longest clean stretch of its stick
   verdict:      ok / fault / unclear / unfinished / not judged; colour of the taken stick
```

1. **Stills** (`mikado.stills`, recorded clips only): the average of the quiet, hand-free
   frames before the hand enters and after it leaves. If the hand is in view from the first
   frame, the after-still of the previous clip is the before-still.
2. **Alignment** (`mikado.align.align_stills`): phase correlation, rigid ECC, then a robust
   (Tukey-weighted) similarity fit on the sticks, so that a stick that moved cannot pull the
   alignment; exposure matched. Correlation below `fine_alignment.min_correlation`: not judged.
3. **Taken stick** (`mikado.change`): the region that was stick before and is mat after
   (pieces on one line are joined). When a neighbour slid into the place of the taken stick,
   the region is too wide for one stick; then the stick area that appeared next to it is
   subtracted, and a net loss of about one stick counts as one taken stick.
4. **Movement, stage 1** (`mikado.change.movement_candidates`): the brightness change at the
   stick edges divided by the edge gradient ("normal flow") above
   `change.candidate_displacement_mm` proposes candidate sticks. This one linear step
   saturates near 2 mm and has no error estimate; it only proposes.
5. **Movement, stage 2** (`mikado.measure`): each candidate is extended along its line while
   the before-still shows the same stick (tracked station by station, bridging crossings) and
   measured: profiles across the stick every millimetre in both stills, gain/offset-normalised
   1-D Lucas-Kanade per station, iterated (no saturation: a 4 mm push reads 4.0 mm), and a
   robust weighted line fit `shift(s) = a + b*s` along the stick. Stations that another stick
   crosses or touches, that lie in the footprint of a taken stick or outside the valid area, or
   whose before-profile is not a stick edge pair are not used. Reported: the displacement inside
   the observed stretch (the larger end, never extrapolated), its standard error, `z` =
   displacement / standard error, the stretch length.
6. **Verdict** (`mikado.turn`). A tilt of a hand-held camera leaves a residual of about
   `shift_px * (r / focal_px)^2` at distance `r` from the picture centre (`focal_px` from
   `turn.fov_deg`); this allowance is subtracted. A measured stick is *confirmed* when the
   displacement after the allowance is at least `movement.min_displacement_mm` and its `z` at
   least `movement.min_significance`; *weak* when the displacement passes but `z` does not;
   *tilt* when only the allowance makes it fail.

   | Status | Banner | Meaning | Points |
   |---|---|---|---|
   | `ok` | OK +N (green); OK when the colour is unknown | one stick taken, nothing else moved | colour points if the colour reading is confident, else 0 |
   | `fault` | FAULT (red) | another stick moved (confirmed), or two or more sticks left their place | 0 |
   | `unclear` | CHECK (amber) | weak or tilt-explainable movement, or a large stage-1 reading (at least `change.unmeasured_unclear_mm`) on a stick that cannot be measured; a person should look | 0, not counted as a fault |
   | `unfinished` | NOT FINISHED | nothing was taken and nothing moved | 0 |
   | `not_judged` | NOT JUDGED (grey) | a still is missing, a hand is in a still, or the alignment is bad | 0 |

7. **Coverage**: `TurnResult.checked_fraction` is the share of the stick edges of the
   before-still (outside the taken sticks) that lie on stretches long enough to be measured,
   shown on the verdict card ("checked 30% of the stick edges"). The middle of a dense pile
   cannot be checked.
8. **Game** (`mikado.game`): points on `ok`; `fault` ends the player's turn; `unclear` and
   `not_judged` change nothing and wait for the players' decision; `unfinished` keeps the
   attempt open.
9. **Several cameras** (structure only): `mikado.turn.combine_cameras` takes the taken stick,
   colour and points from the primary camera and the most severe status over the cameras that
   judged.

The detector (`mikado.detect`, YOLO-OBB) with `mikado.refine` and `mikado.colour`
(`StickObserver` in `mikado.pipeline`) observes the sticks of one photo: geometry, ends,
scale and colour. It is used for labelling and stick-level evaluation, not by the judge.

### Thresholds and what they are based on

`movement.min_displacement_mm` and `movement.min_significance` come from the null check
(`--null-check`: the two halves of every quiet hand-free segment, nothing happened; every
measurable stretch is measured): 1.5 times the largest null displacement and 1.5 times the
largest null `z`. On the 11 clips of one hand-held phone (720p, about 2 px/mm): largest
displacement 0.195 mm, largest `z` 48.2, so 0.30 mm and 72.3. The covariance of the line fit is
inflated for the correlation of neighbouring stations, measured on the same null pairs
(`measure.correlation_length_mm`). Check all of them (`--null-check`) for another camera.
Colour on these clips is unreliable (the references come from the photo camera).

### Outputs of `judge_video.py`

`turn_NN.png` (before with the taken stick in green, after with each moved stick in red when
confirmed or amber when weak / tilt, with its size in mm, verdict banner), `turn_NN.json`
(per moved stick: displacement, standard error, z, stretch length, state; the candidates that
could not be measured; `checked_fraction`), `summary.md` / `summary.json` (one row per turn),
`overview.jpg`, `tips.jpg` (both tips of every taken stick with the colour reading), with
`--reel` a demo video (opening card, clip, verdict card per turn, closing table) and with
`--slides` one 1920x1080 verdict card per turn plus `turn_table.png`. `--null-check` prints the
largest displacement and `z` and the thresholds that follow from the rule.

## Data and training workflow

```
Videos → extract_frames.py → annotate tip-to-tip lines in CVAT → lines_to_obb.py
       → prepare_dataset.py → train.ipynb (Colab, full frames, imgsz 1280)
       → evaluate_sticks.py (choose confidence threshold) → fit_colours.py
```

## Project Structure

```
configs/          YAML configuration (classes, judge settings, colour references, dataset paths)
src/mikado/       Core library
                  judge: stills, align, mat, change, measure, turn, game, visualize
                  photo observation: detect, refine, colour, pipeline (StickObserver), utils
scripts/          CLI scripts for data preparation, evaluation, judging and the demo
notebooks/        Google Colab training, evaluation and debug notebooks
tests/            pytest unit tests (synthetic images, no data needed)
docs/             Annotation and training guides, next steps, prototypes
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
| `evaluate_judge.py` | Evaluate the judge on labelled before/after stills (CSV): confusion matrix, detection rate by movement size and kind |
| `demo.py` | Demo of the judge: image pair or live camera |
| `judge_video.py` | Judge recorded turns from the pixels; summary, pictures, demo reel, `--null-check` |

## Running Tests

```bash
PYTHONPATH=src:. pytest
```

## Configuration

All tunable values live in `configs/judge.yaml`; lengths are in millimetres and
converted with the measured pixel scale. Key settings:

- `movement.min_displacement_mm`, `movement.min_significance` — when a measured stick counts
  as moved (from the null check)
- `change.candidate_displacement_mm` — stage 1 proposes candidates above this
- `measure.*` — the stretch measurement (stations, profiles, tracking, correlation length)
- `turn.fov_deg` — field of view for the camera-tilt allowance
- `stills.*`, `fine_alignment.*`, `change.*` — stills, alignment, taken stick
- `sticks.length_mm`, `sticks.width_mm`, `sticks.tip_length_mm` — the physical stick set
- `scale.px_per_mm` — fixed pixel scale, or `null` to measure it
- `detection.confidence_threshold` — depends on the weights; choose it per model with
  `evaluate_sticks.py --conf 0.15 0.2 0.25 0.3 0.35` on the val photos (default 0.25)
- `mat.*`, `refine.*`, `colour.references` — mat colour model, geometry refinement and colour
  references of the photo observation

Point values per colour are in `configs/classes.yaml`.

## Documentation

- [Annotation Guide](docs/annotation_guide.md) — how to label sticks in CVAT
- [Training Guide](docs/training_guide.md) — full workflow from data collection to trained model
