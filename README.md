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
              ├─ align on the MAT (not on the sticks): texture search + robust fit; sticks as a check
after-still ──┘
   taken stick:  "stick before, mat after" (mat masks of both stills)
   movement:     stage 1  normal-flow change score at the stick edges proposes candidate sticks
                 stage 2  each candidate is measured on the longest clean stretch of its stick
   verdict:      ok / fault / unclear / unfinished / not judged; colour of the taken stick
```

1. **Stills** (`mikado.stills`, recorded clips only): the average of the quiet, hand-free
   frames before the hand enters and after it leaves. If the hand is in view from the first
   frame, the after-still of the previous clip is the before-still. A clip without a hand
   never uses the same frames for both stills. Invalid stills (missing, black, different
   sizes) and a mat without colour are `not_judged`; nothing raises.
2. **Alignment** (`mikado.align.align_stills`). The sticks are what may have moved, so they
   do not define the coordinate system; `fine_alignment.reference` does:
   - `mat` (default): the camera motion comes from the mat texture only (everything that is
     not mat in either still is masked out, grown by a stick width): an integer search around
     a whole-picture start, then a robust (Tukey) Lucas-Kanade fit, least flexible model first
     (translation, rigid, similarity; no homography). The reference is usable when enough of
     the picture is textured, spread over a 3x3 grid, with a nominal corner precision within
     `reference_max_error_mm`; otherwise `alignment.reference_ok` is False and the turn cannot
     be `ok` ("no independent reference"). After the mat alignment the sticks are a check:
     their common shift (`alignment.stick_shift_mm`; at least `movement.min_displacement_mm`:
     not ok) and the local residual of the mat in a 3x3 grid (`alignment.mat_residual_mm`,
     the registration-error envelope, a review hint).
   - `identity`: the camera is known to be fixed.
   - `sticks`: the legacy fit on the sticks, for comparison only (never `ok`).
   Exposure matched. Correlation below `fine_alignment.min_correlation`: not judged.
3. **Taken stick** (`mikado.change.find_changes`): lost support (stick before, mat after;
   pieces on one line are joined) together with gained support (mat before, stick after).
   About one stick wide with gained support of the same length and direction nearby: the
   stick *moved* (its distance is measured), it was not taken. About one stick wide without:
   a taken stick. Two sticks wide: two taken (a touching pair), or with gained support one
   taken (which one is ambiguous: `unclear` at best) and one moved. A taken stick whose ends
   are not both found stays `approximate`; where it may have continued is reported as an
   uncertain footprint, not as known.
4. **Movement, stage 1** (`mikado.change.movement_candidates`): the brightness change at the
   stick edges divided by the edge gradient ("normal flow") above `change.candidate_score`
   proposes candidate sticks. This is a *change score*, not a displacement: it saturates, is
   not monotonic (a true 2 mm push scores 3.3) and has no error estimate. It only proposes;
   it is never reported in millimetres.
5. **Movement, stage 2** (`mikado.measure`): millimetres come from here only. Each candidate
   is extended along its line while the before-still shows the same stick (tracked station
   by station, bridging crossings) and measured: profiles across the stick every millimetre
   in both stills; a bounded search (normalised profile correlation over `measure.search_mm`,
   wider than a stick; the second-best peak must be clearly worse, else the stretch is not
   measured), then gain/offset-normalised 1-D Lucas-Kanade per station, iterated, and a
   robust weighted line fit `shift(s) = a + b*s` along the stick. Each edge alone and the
   reverse direction (after -> before) must agree with the result, else the stretch is not
   measured. Stations that another stick crosses or touches, that lie in the footprint of a
   taken stick or outside the valid area, or whose before-profile is not a stick edge pair
   are not used. Reported: the displacement inside the observed stretch (the larger end,
   never extrapolated), its standard error, the *score* = displacement / standard error (a
   measurement score, not a statistical significance: shared registration errors are not in
   it), the stretch length.
6. **Verdict** (`mikado.turn.verdict`, the one implementation of the table). A measured
   stick is *confirmed* when its displacement is at least `movement.min_displacement_mm`,
   its score at least `movement.min_score`, and the review hint of the registration does
   not explain it; *weak* when the displacement passes but the score does not; *tilt* when
   the review hint could explain it: the local residual of the mat after the alignment
   (measured), or for legacy footage aligned on the sticks the camera-tilt allowance
   `shift_px * (r / focal_px)^2` (an unverified model). The hint is never subtracted.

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

   | Status | Banner | Points |
   |---|---|---|
   | `ok` | OK +N (green); "OK, colour unknown: points pending" | colour points when the colour reading is confident and the stick's full length is known; else pending (`points: null`) |
   | `fault` | FAULT (red) | 0, the player's turn ends |
   | `unclear` | CHECK (amber) | none until a person decides |
   | `unfinished` | NOT FINISHED | 0, the attempt stays open |
   | `not_judged` | NOT JUDGED (grey) | none until a person decides |

7. **Coverage**: `TurnResult.checked_fraction` is the share of the stick edges of the
   before-still (outside the taken sticks) that lie on stretches long enough to be measured,
   shown on the verdict card ("checked 30% of the stick edges"). The middle of a dense pile
   cannot be checked.
8. **Colour and points**: the colour of a taken stick is read (`mikado.colour`, tip windows
   at physical distances from the ends, `colour.tip_window` x `sticks.tip_length_mm`) only when
   its full length is known (both ends found). Otherwise, or when the reading is not
   confident, the colour is unknown and the points are *pending* (`points: null`; card
   "OK, colour unknown: points pending"), never 0. A CHECK card names the stick's value without
   adding it ("a blue stick, worth 10").
   **Game** (`mikado.game`): points on `ok` (pending ones wait for `resolve_points`); `fault`
   ends the player's turn; `unclear` and `not_judged` change nothing and wait for the players'
   decision; `unfinished` keeps the attempt open.
9. **Several cameras** (structure only): `mikado.turn.combine_cameras` takes the taken stick,
   colour and points from the primary camera and the most severe status over the cameras that
   judged; an `ok` of another camera never makes a primary camera without an identified taken
   stick `ok` (it is `unclear`).

The detector (`mikado.detect`, YOLO-OBB) with `mikado.refine` and `mikado.colour`
(`StickObserver` in `mikado.pipeline`) observes the sticks of one photo: geometry, ends,
scale and colour. It is used for labelling and stick-level evaluation, not by the judge.

### Thresholds and what they are based on

`movement.min_displacement_mm` and `movement.min_score` come from the null check
(`--null-check`: the two halves of every quiet hand-free segment, nothing happened; every
measurable stretch is measured): 1.5 times the largest null displacement and 1.5 times the
largest null score. On the 11 clips of one hand-held phone (720p, about 2 px/mm), aligned on
the mat (D3): largest displacement 0.293 mm, largest score 34.0, so 0.44 mm and 51.0 (with the
stick alignment of D2 they were 0.195 mm and 48.2: the sticks absorbed part of the hand-held
camera's residual, and a push of a lone stick with it). Stage 1 proposes from 2/3 of the
displacement threshold (`change.candidate_score` 0.29). The covariance of the line fit is
inflated for the correlation of neighbouring stations, measured on the same null pairs
(`measure.correlation_length_mm`). Check all of them (`--null-check`) for another camera.
Colour on these clips is unreliable (the references come from the photo camera).

### Outputs of `judge_video.py`

`turn_NN.png` (before with the taken stick in green, after with each moved stick in red when
confirmed or amber when weak / tilt, with its size in mm, verdict banner), `turn_NN.json`
(per moved stick: displacement, standard error, score, stretch length, state; the candidates that
could not be measured; `checked_fraction`), `summary.md` / `summary.json` (one row per turn),
`overview.jpg`, `tips.jpg` (both tips of every taken stick with the colour reading), with
`--reel` a demo video (opening card, clip, verdict card per turn, closing table) and with
`--slides` one 1920x1080 verdict card per turn plus `turn_table.png`. `--null-check` prints the
largest displacement and score and the thresholds that follow from the rule.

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
| `split_dataset.py` | Re-split an existing dataset by game session into a new folder (`--output`; the source is only read) |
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

- `movement.min_displacement_mm`, `movement.min_score` — when a measured stick counts
  as moved (from the null check)
- `change.candidate_score` — stage 1 proposes candidates above this change score (not mm)
- `measure.*` — the stretch measurement (stations, profiles, tracking, correlation length)
- `turn.fov_deg` — field of view for the camera-tilt allowance (review hint for legacy footage aligned on the sticks only)
- `stills.*`, `fine_alignment.*`, `change.*` — stills, alignment, taken stick
- `sticks.length_mm`, `sticks.width_mm`, `sticks.tip_length_mm` — the physical stick set
- `scale.px_per_mm` — the camera profile: fixed pixel scale, or `null` to measure it per turn
  from the stick lengths; `scale.assumed_px_per_mm` — used before that (hand test, alignment,
  scale bootstrap: one source, `mikado.scale.capture_scale`) unless the stick widths in the still
  show it is off by more than 2x
- `fine_alignment.reference` — `mat` (default), `identity` (fixed camera) or `sticks` (legacy)
- `mat.min_chroma` — a mat with less colour (grey, beige) is unsuitable: not judged
- `detection.confidence_threshold` — depends on the weights; choose it per model with
  `evaluate_sticks.py --conf 0.15 0.2 0.25 0.3 0.35` on the val photos (default 0.25)
- `mat.*`, `refine.*`, `colour.references` — mat colour model, geometry refinement and colour
  references of the photo observation

Point values per colour are in `configs/classes.yaml`.

## Documentation

- [Annotation Guide](docs/annotation_guide.md) — how to label sticks in CVAT
- [Training Guide](docs/training_guide.md) — full workflow from data collection to trained model
