# Next steps

This document lists what is left after milestone 1 and why. Each milestone has a goal, the
evidence behind it, what to build, and how to know it works. Numbers are measured unless
marked as an estimate.

## Where the project stands (milestone 1)

- **Detector**: one class ("stick"), YOLO26-OBB, full frames at 1280 px, no tiling. It only
  proposes sticks.
- **Pixels decide geometry and colour**: `mat.py` separates sticks from the mat, `refine.py`
  snaps each proposal to its stick, finds the real ends, drops false boxes and duplicates,
  and estimates the pixel scale from the known stick length (180 mm). `colour.py` reads the
  colour from the painted tips.
- **Judge**: still compares two observations (before / after). The target is now the stick
  that disappeared. This judge is interim: see milestone 2.
- **Evaluation**: `scripts/evaluate_sticks.py` reports sticks found, false sticks, end-point
  error in mm and colour accuracy. Use it instead of mAP to decide whether a model is good.

Measured on the 14 validation photos (168 labelled sticks, about 9.9 px/mm):

| Weights, stage | Found | Duplicates | False sticks | Colour right | End-point error, median / p90 |
|---|---|---|---|---|---|
| old YOLO11m colour-class weights "v2", raw boxes (confidence 0.10) | 156 | 2 | 3 | 38.5% | 10.9 / 22.5 mm |
| the same, after refine + colour | 154 | 0 | 3 | 96.1% | 0.47 / 2.09 mm |
| YOLO26s, one class, 300 epochs, raw boxes (confidence 0.15) | 166 | 23 | 7 | none | 7.5 / 23.6 mm |
| the same, after refine + colour (confidence 0.25) | 160 | 1 | 5 | 98.1% | 0.49 / 1.18 mm |

- Images with every stick found and nothing extra: 6 of 14 in both refined rows.
- The same YOLO26s after only 120 epochs was worse than the old weights (155 found, 13 false,
  5 duplicates at confidence 0.25). Train long, and choose `detection.confidence_threshold`
  per model with the sweep of `scripts/evaluate_sticks.py`.
- Starting from the labelled geometry instead of a detector: 674 of 681 sticks kept, end
  points move by 0.4 mm (median), colour right 98.2% on the validation photos.
- The YOLO26s run was trained on a laptop GPU (55 minutes), once. Repeat it on Colab.

Weak points found while checking:
- Inside bundles and piles a proposal can snap onto a touching neighbour, and a false proposal
  that lies inside a pile passes the mat test (everything under it is "not mat"). A test for
  "two parallel edges 3 mm apart" would close this.
- A neighbour that lies across a stick end almost in line can still be followed (kept as an
  expected failure in `tests/test_refine.py`).
- On the 720p video stills isolated sticks are traced well; inside the pile several lines lie
  across sticks and some sticks are missed; colour is unreliable there (the tip is about one
  pixel wide in chroma and the references come from the photo camera).
- `scripts/demo.py` on a real clip gives a doubtful verdict. Expected: the judge is interim and
  the camera moved between the frames.
- Import of the pre-annotations of `scripts/semi_auto_label.py` into CVAT was not tried.

## What milestone 1 does not solve

1. Movement is not measured yet. Two independent observations are compared; that cannot
   resolve fractions of a millimetre and it depends on finding every stick twice.
2. The camera in the real recordings is hand-held (see below). The interim judge has no
   sub-pixel alignment.
3. Dense piles are untested. The labelled photos have at most 16 sticks; a game starts with 41.
4. There is no ground truth for faults.
5. The special Mikado stick has no sample; it cannot be recognised.

## Evidence from the real recordings (`raw/VID_20240215_*.mp4`)

Eleven clips, 1280x720, 30 fps, H.264 at 4-15 Mbit/s. Ten are consecutive turns of one game
(about 27 sticks at the start), one shows two crossed sticks. Each clip: pile at rest, a hand
takes one stick, pile at rest.

- Scale is about 2 px/mm: a stick is about 365 x 6 px. (Photos: 9.9 px/mm.)
- **The camera moves.** Between the still frames before and after a turn the image shifts by
  0.4 to 10 px. In a plain difference image every stick lights up, not only the one taken.
- In 4 of 10 clips the hand is already in view in the first frame. The "before" frame must
  then come from the end of the previous clip.
- Noise between still frames is about 1 grey level after averaging 20 frames.
- The old weights (v2) on a still of the real pile: 24 boxes for about 27 sticks, several
  boxes lie across neighbouring sticks, some sticks are missed.

## Milestone 2: measure movement in the pixels

**Goal.** Decide a turn from two still frames: which stick was taken, and whether any other
stick moved, with a stated sensitivity and without relying on a perfect detector.

**Why this works** (measured on the photos, and simulated; the simulation is idealised):
- On the photos the axis of a stick can be located to about 5 um over a clean 30 mm stretch
  (single frame; contrast stick/mat 143 grey levels, noise 2.4).
- Simulation of piles with 25-41 sticks at 3.6-6.7 px/mm (`docs/prototypes/edge_measurement_sim.py`):
  median detectable sideways movement 35-80 um; no false flag in 960-1600 readings of
  untouched sticks (too few to prove a per-game rate); every miss of 0.2 mm or more was a
  stick with no stretch that is free of crossings (7-24% of the sticks in 41-stick piles).
- Estimate for the present 720p hand-held video: 0.2-0.3 mm. A hand-held camera adds parallax
  for sticks that lie on top of others (about 0.1 mm for 5 mm of camera travel).

**Build.**
1. *Stills from a clip.* Find the quiet segments at the start and at the end (no hand, no
   motion), average their frames. If the start is not quiet, use the end of the previous clip.
   Refuse to judge when a hand is in the still (large non-mat region touching the border).
2. *Align* the after-still to the before-still to a fraction of a pixel (phase correlation,
   then ECC affine on the whole frame; then remove the remaining common motion of all sticks
   with a robust similarity fit on the stick measurements of step 4).
3. *Find the stick that was taken without the detector*: the region that was stick before and
   is mat after (`mat.py` masks of the two aligned stills). Fit a line, match it to a known
   stick or add it. More than one such region means more than one stick left its place.
4. *Measure every other stick*: on stretches that no other stick crosses, estimate the
   sideways shift between before and after along the stick (1-D Lucas-Kanade on profiles
   across the stick, weighted line fit along the stick), and the shift along the axis at the
   two ends and at the paint edges. Report displacement in mm, its standard error, and the
   ratio (significance). Evaluate only inside the observed stretch; never extrapolate to the
   hidden part. A stick without a clean stretch is "not observable".
5. *Verdict*:

   | Sticks that left their place | Other sticks that moved | Verdict |
   |---|---|---|
   | exactly one | none | legal, points for its colour |
   | exactly one | one or more | fault |
   | none | at most one | turn not finished |
   | none | two or more | fault |
   | two or more | any | fault |

   Always list the sticks that could not be observed.
6. *Thresholds* from a recording of an untouched pile (see milestone 4), for example 1.5
   times the largest reading on untouched sticks; never from a guess.

**Done when.**
- On the 11 clips the taken stick is found in every clip (check each by eye once).
- Pairs made from two halves of one quiet segment (nothing happened) give no taken stick and
  no moved stick; the largest reading in mm is reported and becomes the threshold basis.
- On synthetic pairs (milestone 3): fault detection rate by movement size and kind, and the
  false-fault rate on legal turns.
- `track.py` and the box comparison in `judge.py` are deleted.

## Milestone 3: ground truth from Blender

See `docs/next_steps.md` in `mikado-blender`. Before/after pairs with known movements
(0.05-2 mm, sideways / pivot / along the axis), camera shake between the frames, labels only
for visible sticks, colours and pile shapes closer to the real ones. Interface (CSV, labels,
meta JSON) is defined there; `scripts/evaluate_judge.py` reads the CSV.

## Milestone 4: capture and real data

The cheapest accuracy comes from the capture, not from the network.
1. **Fix the camera** (arm or tripod over the table) and lock focus, exposure and white
   balance. This removes drift and parallax and is required for thresholds below about 0.2 mm.
2. **Record 4K** (about 6 px/mm for a 35 cm field) instead of 720p.
3. **Record 20 s of an untouched pile.** This single recording sets every threshold.
4. **Print markers on the mat** (AprilTag or ChArUco in the corners): scale in mm and an
   alignment reference that does not depend on the sticks. Keep the mat plain, saturated and
   matt; wrinkles and sheen cost accuracy.
5. **Label stills from the video** (30-50 frames, including full piles of 41 sticks and the
   Mikado stick) and retrain. Today's labels stop at 16 sticks.
6. **Label turns**: for 30-50 clips note which stick was taken and whether another stick
   moved. This is the only real test of the whole judge.

## Milestone 5: live video

- Hand mask (a large moving non-mat region that enters from the border), measurement on
  every frame outside it: catches a stick that wobbles and returns.
- Turn segmentation from the quiet segments; player from the side the arm enters.
- A pile model that persists through the game: take inventory once, let the players confirm
  it, then update it each turn instead of detecting 41 sticks again.
- Scoring and the end of the game.

## Limits that no software removes with one top camera

- Sticks buried in the middle of the opening pile.
- Movement hidden under the hand.
- Purely vertical movement near the image centre.
A second, low camera from the side reduces the last two.

## Open questions

- A like-for-like comparison of YOLO26 with YOLO11 is missing: on the Apple GPU used for the
  check, YOLO11s did not learn at all (best mAP50 0.011, stopped at epoch 41), which
  contradicts the Colab runs and is treated as a device problem. Repeat on Colab if it matters.
- Colour references belong to one stick set, mat, camera and light. Refit with
  `scripts/fit_colours.py` when one of them changes. Colour on 720p video is unverified.
- Whether detector proposals are good enough in a 41-stick pile is unknown until such piles
  are labelled. If not, the fallback is a network that predicts tips and stick bodies per
  pixel and assembles sticks with the known length, trained on Blender data.
