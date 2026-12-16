# Next steps

This document lists what is left after milestone 1 and why. Each milestone has a goal, the
evidence behind it, what to build, and how to know it works. Numbers are measured unless
marked as an estimate.

## Order of work

| Milestone | What | Needs | State |
|---|---|---|---|
| 1 | Sticks, their ends and colour from the pixels; judge rule; training setup | | done |
| 2 | Measure movement between two stills, built per camera | 1 | first part done (see below), rest next |
| 3 | Before/after pairs with known movement from Blender | | open, can run in parallel |
| 4 | Capture: fixed camera, 4K, markers on the mat, more labelled data | | open, can run in parallel |
| 5 | Live video: movement while the hand is in view | 2 | open |
| 6 | A second camera, optional | 2, markers from 4 | agreed |
| 7 | Stick set profiles: other lengths, colours and markings | 2 | agreed |

## Which movement is caught where

| What happens during the turn | Caught by |
|---|---|
| A stick ends up in a different place | milestone 2 (before / after) |
| A stick wobbles and returns to the same place | milestone 5 (every frame) |
| A stick end drops straight down | the second camera (milestone 6); from the top only away from the image centre |
| A stick moves under the hand | partly the second camera; otherwise not observable |
| A stick buried in the pile moves | not observable; the judge lists such sticks |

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
- The picture area of the clips is 1280x536 px; the rest of the 720 lines is black.

## Evidence on stick shape and lens (photos)

Measured on 380 sticks with a long stretch that no other stick crosses:

- **Sticks are not straight in the image.** The middle of a stick lies 0.27 mm (median) off
  the straight line through its ends; 90% are below 0.73 mm, the largest is 1.8 mm. A stick is
  3 mm wide.
- **The cause is the sticks, not the lens.** Lens distortion bends a stick more the farther
  its line passes from the image centre. That explains about 3% of the curvature; sticks near
  the centre bow as much as sticks far from it (2.6 px against 2.4 px).
- Rough size of the lens distortion of the photo camera: about 1.4% at the extreme corner
  (weak fit, an order of magnitude).
- On the video only 2 isolated sticks could be measured (bow 0.2-0.4 mm): too few to judge
  that lens.
- Consequences: movement measurement is not affected, because a stick is compared with
  itself. A lens calibration is not needed for one top camera with the main lens. The centre
  line of a stick should be allowed to curve a little (milestone 2, step 4).

## Milestone 2: measure movement in the pixels

**Goal.** Decide a turn from two still frames: which stick was taken, and whether any other
stick moved, with a stated sensitivity and without relying on a perfect detector.

### First part: done (`scripts/judge_video.py`)

A judge that needs no detector: stills from a clip (`stills.py`), sub-pixel alignment
(`align.align_stills`), the taken stick from "stick before, mat after" and the movement of
the other sticks from the brightness change at their edges (`change.py`), verdict
(`turn.py`). Five outcomes: ok, fault, unclear, unfinished, not judged. See the README.

Measured on the 11 real clips (hand-held phone, about 2 px/mm):

| Turn | Clip | Camera shift | Result |
|---|---|---|---|
| 1 | 100858 | 4.9 px | fault: 2 sticks left their place, 9 sticks moved, up to 4.2 mm |
| 2 | 100909 | 1.9 px | fault: 8 sticks moved, at least 2.0 mm |
| 3 | 100917 | 0.6 px | fault: 5 sticks moved, at least 2.3 mm |
| 4 | 100924 | 0.9 px | ok: largest reading on other sticks 0.37 mm |
| 5 | 100932 | 0.4 px | fault: the neighbour of the taken stick slid into its place, at least 2.4 mm |
| 6 | 100939 | 2.8 px | ok: largest reading 0.23 mm |
| 7 | 100946 | 4.7 px | ok: largest reading 0.55 mm |
| 8 | 100954 | 22.7 px | unclear: 1.4 mm on one stick, but a tilt of the camera could explain 1.1 mm |
| 9 | 100959 | 7.5 px | ok: largest reading 0.17 mm |
| 10 | 101008 | 2.4 px | unclear: 1.2 mm along only 10 mm of one stick |
| | 142552 | 9.1 px | ok: largest reading 0.48 mm |

- Alignment correlation 0.993-0.999 on every turn.
- Still against still (14 pairs from quiet segments, nothing happened): nothing taken,
  nothing moved; largest reading 0.68 mm. The movement threshold is 1.5 times that: 1.04 mm.
- Synthetic checks: a push of 0.25 / 0.5 / 1 / 2 mm reads 0.26 / 0.55 / 1.0-1.1 / 2.0 mm.

What these numbers are not:
- There is no ground truth for the clips. The verdicts agree with what a person sees in the
  aligned difference images; nobody measured the sticks.
- The thresholds and the two "unclear" rules were set on these same 11 clips of one camera.
- The threshold is about 1 mm, not the 0.2-0.3 mm estimated above. The quiet segments of a
  hand-held video are not quiet enough; one of them may still have been settling.

Known limits of this first part:
- The edge measurement saturates near 2 mm (a 3 mm push reads 1.9 mm); larger movements are
  reported as "at least". The verdict is still a fault.
- Movement of a stick along its own axis shows only at its ends and is missed.
- With a hand-held camera a tilt cannot be told from the movement of a lone stick near the
  picture edge: such turns come out "unclear". The allowance assumes a 65 deg field of view
  (`turn.fov_deg`). A fixed camera removes this case.
- If a neighbour slides exactly into the place of the taken stick, the pixels equal a legal
  turn in which the other stick was taken. Only the tip colours could tell.
- Colour on this video: the classifier's first choice looks right in most tip crops, but its
  confidence is low; below the floor the stick is "unknown" and scores 0.

### Second part: still to do

The per-stick measurement described below (profiles across each stick, standard error,
significance), which should bring the threshold well under 1 mm on a fixed camera; the
per-camera structure; "not observable" lists; removal of `track.py` and the box comparison.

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
   Follow the stick along a gentle curve (a quadratic centre line, also in `refine.py`)
   instead of a straight line, so that the sampling stays centred on bent sticks. This is a
   small gain: it matters for the roughly 10% of sticks that bow by more than 0.7 mm.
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

**Build it per camera.** Steps 1-4 run on the images of one camera and return a result for
that camera: the stick that was taken, the sticks that moved, the sticks that could not be
observed. The verdict (step 5) is taken over all cameras; with one camera nothing changes.
A second camera (milestone 6) is then an addition, not a rewrite. Keep everything that
depends on the stick set (length, width, markings, colours) in the configuration
(milestone 7).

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
meta JSON) is defined there; `scripts/evaluate_judge.py` reads the CSV. The same document
lists renders from several cameras (for milestone 6) and other stick sets (for milestone 7).

## Milestone 4: capture and real data

The cheapest accuracy comes from the capture, not from the network. The phone does not have
to be new: the photos used so far come from an older phone and give 9.9 px/mm, a stick/mat
contrast of 143 grey levels and a noise of 2.4. How the camera is used matters more than its
model.

1. **Fix the camera** (arm or tripod over the table). This removes drift and parallax and is
   required for thresholds below about 0.2 mm.
2. **Use the most pixels the camera has.** The still photos give 9.9 px/mm; the video clips
   give about 2 px/mm. For milestone 2 a still photo before and after each turn is better
   than such video. For video record 4K (about 6 px/mm on a 35 cm field), at least 1080p,
   with the full picture and no crop.
3. **Camera settings.** Main lens (1x), not the ultra-wide. Zoom, focus, exposure and white
   balance fixed. Video stabilisation off: it warps every frame differently.
4. **Record 20 s of an untouched pile.** This single recording sets every threshold.
5. **Print markers on the mat** (AprilTag or ChArUco in the corners): scale in mm and an
   alignment reference that does not depend on the sticks. Keep the mat plain, saturated and
   matt; wrinkles and sheen cost accuracy.
6. **Calibrate the lens once per camera, only where it pays**: a wide-angle lens, or the
   second / tilted camera of milestone 6. Take 10-15 pictures of a printed ChArUco board,
   let OpenCV compute the lens parameters, store them in a camera profile and undistort
   every frame on load. The calibration belongs to one lens, zoom and mode (photo or video).
   One fixed top camera with the main lens does not need it (see the evidence above).
7. **Label stills** (30-50 frames, including full piles of 41 sticks and the Mikado stick)
   and retrain. Today's labels stop at 16 sticks.
8. **Label turns**: for 30-50 turns note which stick was taken and whether another stick
   moved. This is the only real test of the whole judge.

## Milestone 5: live video

- Hand mask (a large moving non-mat region that enters from the border), measurement on
  every frame outside it: catches a stick that wobbles and returns.
- Turn segmentation from the quiet segments; player from the side the arm enters.
- A pile model that persists through the game: take inventory once, let the players confirm
  it, then update it each turn instead of detecting 41 sticks again.
- Scoring and the end of the game.

## Milestone 6: a second camera (optional)

**Decision.** One fixed top camera stays the default and is enough for most faults. A second
camera is supported as an option. A camera at the side is most useful as the second camera,
not as the only one.

**Why.** What one top camera misses, by geometry (camera 500 mm above the table):

| Stick end drops straight down by | Apparent shift at 0 / 50 / 100 / 150 mm from the image centre |
|---|---|
| 1 mm | 0 / 0.10 / 0.20 / 0.30 mm |
| 2 mm | 0 / 0.20 / 0.40 / 0.60 mm |

It also cannot see under the hand. What tilting a camera changes (elevation = angle above the
table, 90 deg = straight down; geometry, not measured):

| Elevation | Movement towards / away from the camera | Vertical movement | Table hidden behind a stick lying 10 mm high |
|---|---|---|---|
| 90 deg | 100% visible | 0% | 0 mm |
| 60 deg | 87% | 50% | 6 mm |
| 45 deg | 71% | 71% | 10 mm |
| 30 deg | 50% | 87% | 17 mm |
| 20 deg | 34% | 94% | 27 mm |

- As the only camera a tilted view is workable down to about 45 deg. Below that the sticks
  hide each other too much and movement along the viewing direction is poorly resolved.
- As the second camera a low view (20-30 deg) from the side opposite the player is best: it
  sees vertical movement and looks past the hand.

**Build.**
1. Roles: the top camera gives the colours, the taken stick and the score. Every camera
   measures movement in its own image (milestone 2, per camera).
2. Combine: the turn is a fault if any camera sees a stick other than the target move. A stick
   counts as checked if at least one camera could measure it. No precise calibration between
   the cameras is needed for this.
3. Time: the cameras only have to agree on the quiet moments before and after the turn. Live
   video (milestone 5) needs them aligned to about one frame.
4. Tilted view: today's code assumes a view from the top. It uses one pixel scale for the
   whole image and never accepts a stick longer than 180 mm plus 8% (`refine.length_tolerance`).
   With markers on the mat (milestone 4) the image is rectified to a virtual top view and the
   same code runs on it. Movement is compared within one camera, so the height of a stick in
   the pile does not disturb it. Calibrate the lens of that camera first (milestone 4,
   step 6): a rectified image is wrong by whatever lens distortion is left in it.
5. The detector needs training images from the tilted view; Blender renders the same scene
   from several cameras.
6. Later, not needed for the verdict: name the same stick in both cameras (which stick
   moved).

**Done when.**
- Synthetic pairs rendered from two cameras: a stick end that drops by 1-2 mm near the image
  centre is missed by the top camera alone and caught with the second camera; the false-fault
  rate on legal turns does not rise.
- A real recording with two cameras runs through the same script with a list of cameras.

## Milestone 7: stick set profiles

**Decision.** Other sticks are supported as a configuration per set (a profile), chosen once
per game. Automatic recognition of an unknown set is not a goal.

| Variation | Decision | Reason |
|---|---|---|
| Other length, width or tip length, one size per set | support | already configuration (`sticks.*` in `configs/judge.yaml`) |
| Other tip colours, same marking style | support | label 20-30 photos of the set and refit with `scripts/fit_colours.py` |
| Other marking styles: rings, bands, spiral | support | needs a colour profile along the stick; the Mikado stick of the present set needs it anyway |
| Very different sticks: plastic, fully coloured, much thicker | support by retraining | the detector has only seen one wooden set; Blender can produce training data for a set |
| Mixed lengths in one game | reject | the known length gives the pixel scale and places hidden ends |
| Two sets mixed in one game | reject | ambiguous colours, little benefit |
| Recognising an unknown set automatically | reject | large effort, less reliable than choosing a profile |

Movement measurement does not depend on the set: it follows edges.

**A set must meet these conditions.**
- All sticks have the same length and are rigid. A small bow is fine (the present set bows
  up to 1.8 mm over 180 mm); more than about one stick width is not.
- The mat colour differs clearly from every stick colour, the stick body included.
- The markings are large enough for the camera. Rings of 1-2 mm need 4K; they do not work
  at 720p.

**Build.**
1. One profile file per set: dimensions, classes and points, marking references, and
   optionally its own detector weights. `configs/classes.yaml`, `configs/colours.yaml` and the
   `sticks` section of `configs/judge.yaml` move into it.
2. Colour profile: describe a stick by its colours along its length (a sequence of bands), not
   by one tip colour. A solid tip is the simplest case. First use: the Mikado stick.
3. `scripts/fit_colours.py` fits the references of a profile from labelled photos and reports
   the leave-one-image-out accuracy.
4. `scripts/evaluate_sticks.py` decides whether the detector must be retrained for a set.

**Done when.**
- The Mikado stick of the present set is recognised.
- A second real set runs with a new profile and without code changes; its stick-level table
  is reported.

## Limits that remain

- Sticks buried in the middle of the opening pile cannot be checked by any camera.
- Movement fully hidden under the hand cannot be checked.

## Open questions

- A like-for-like comparison of YOLO26 with YOLO11 is missing: on the Apple GPU used for the
  check, YOLO11s did not learn at all (best mAP50 0.011, stopped at epoch 41), which
  contradicts the Colab runs and is treated as a device problem. Repeat on Colab if it matters.
- Colour references belong to one stick set, mat, camera and light. Refit with
  `scripts/fit_colours.py` when one of them changes. Colour on 720p video is unverified.
- Whether detector proposals are good enough in a 41-stick pile is unknown until such piles
  are labelled. If not, the fallback is a network that predicts tips and stick bodies per
  pixel and assembles sticks with the known length, trained on Blender data.
