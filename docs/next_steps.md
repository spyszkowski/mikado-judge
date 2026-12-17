# Status and next steps

What exists, how well it is verified, what an independent review found, and what to do next.
Numbers are measured unless marked as an estimate. Where a number is weak, the text says so.

## Status

| Part | State | How it was checked |
|---|---|---|
| Sticks, their ends and colour from photos (`mat.py`, `refine.py`, `colour.py`) | done | 14 labelled validation photos, numbers below |
| Detector: one class, YOLO26-OBB, full frames | done | one training run on a laptop GPU; repeat on Colab |
| Judge for a recorded turn (`scripts/judge_video.py`, `stills.py`, `align.py`, `change.py`, `measure.py`, `turn.py`) | works on the 11 clips; corrected after the review | synthetic tests with known movement; 11 real clips without ground truth |
| Judge in a full pile of 41 sticks | not reliable | simulated: the taken stick is found in 13 of 30 legal turns |
| Thresholds | heuristic | 14 quiet pairs of one hand-held recording |
| Ground truth for faults | missing | |

## Order of work (changed by the review)

| Order | Step | Why now |
|---|---|---|
| 1 | Milestone 4: fixed camera, independent reference on the mat, held-out recordings | every further number depends on it; cheapest gain |
| 2 | Milestone 3: a benchmark with known movement (physical rig, legal turns, Blender pairs) | thresholds and claims need ground truth; nothing can be tuned honestly without it |
| 3 | Milestone 2b: find the taken stick in dense piles | half of the legal turns in a full pile get no verdict today |
| 4 | Milestone 2c: measure every eligible stretch, movement along the stick, validated uncertainty | completes the measurement |
| 5 | Milestone 5: live video | movement that returns to its place |
| 6 | Milestone 6: second camera (agreed) | vertical movement, view past the hand |
| 7 | Milestone 7: stick set profiles (agreed) | other sets, the Mikado stick |

## Independent review (17 December)

A second model (Astra 6.3) reviewed the committed code, the plans and the demo results,
read-only. Full text: `docs/reviews/2026-12-17_independent_review.md`.
Its verdict: the architecture is right (the network proposes, the pixels measure), but the
judge was not reliable, and the limit was not the network. The points below were reproduced
by the project lead before anything was changed.

| Finding | Before | After the corrections (commit "corrections after an independent review") |
|---|---|---|
| `scripts/split_dataset.py` deleted its source folders, then copied from them | data loss | writes to a separate folder, never deletes |
| The alignment used the sticks as reference and could hide a moved stick | fixed camera, two sticks left, one pushed 2 mm: `ok` | reference is the mat: `fault`, read as 1.99 mm |
| Millimetres came from the brightness change at edges | a true 2 mm push reported as "at least 3.3 mm" | stretch measurement with search: 0.6 / 1 / 2 / 4 mm read 0.60 / 1.00 / 2.00 / 3.99 mm |
| A stick pushed 4 mm counted as taken | two "taken" sticks | one taken, one moved 3.99 mm |
| Nothing taken, one stick moved: `fault` | against the documented rule | `unfinished` |
| Points could be read from unpainted wood | colour "green", 3 points from the middle of a blue stick | colour only when the full stick length is known; otherwise points pending |
| "z" presented as significance | not a calibrated probability | renamed "score" |

Still open from the review (not fixed, in the plan below):
- **Dense piles.** Simulated full pile, top stick removed, nothing moved, 30 runs: 13 `ok`,
  0 `fault`, 11 `unclear`, 6 `unfinished`. No false fault any more, but no verdict in 17 of 30.
- **Thresholds are not error rates.** "1.5 times the worst quiet reading" depends on how many
  readings there were. With 14 error-free pairs the true error rate can still be up to 19%
  (95% bound), and quiet pairs are easier than real turns.
- **The fitted error is not the measurement uncertainty.** It leaves out the alignment, the
  scale, and correlation between neighbouring stations.
- **Candidates gate the measurement.** Only stretches proposed by the change score are
  measured. A movement that the proposal step misses is never measured.
- **Movement along a stick's own axis** is not measured.
- **The evaluation cannot tell why a verdict came out.** Right verdict for the wrong reason
  counts as right today.
- **Training workflow**: the split by file name is not a split by game; the notebook keeps
  stale synthetic images; repositories are cloned without a pinned revision.

Statements in earlier versions of this document that were wrong or too strong:
- "Every missed movement of 0.2 mm or more was a stick without a free stretch" held for
  sideways pushes in one run only. Pivots and slides were also missed on sticks with 18-32 mm
  of free stretch.
- The "median detectable movement" of the simulation (35-80 um) is the threshold times the
  fitted error on untouched sticks, not a measured detection limit. Measured detection in the
  41-stick run at 0.2 mm: 10 of 15 sideways, 9 of 15 pivot, 11 of 15 along the axis.
- The simulation knows the true geometry of every stick. It tests the measurement step, not
  the judge.
- "The lens does not cause the bow of the sticks" is the likely reading, not a proof. A
  calibration target would settle it.
- "A fixed camera removes drift and parallax" should read "most of it"; check the rest.
- "YOLO11 cannot represent a stick longer than 480 px": its stride-16 level cannot, coarser
  levels can. Observed: no box above 485 px for 492 px sticks. The cause is likely, not proven.

Do not spend time on (reviewer's list, accepted): another detector contest; an end-to-end
fault network; dense optical flow or promptable segmentation in the measurement; more tuning
on the eleven clips; photorealistic Blender materials; the full second-camera build before
one fixed camera has a defensible accuracy report.

## Measured results

### Sticks from photos (milestone 1)

14 validation photos, 168 labelled sticks, about 9.9 px/mm:

| Weights, stage | Found | Duplicates | False sticks | Colour right, of the sticks found | End-point error, median / p90 |
|---|---|---|---|---|---|
| old YOLO11m colour-class weights "v2", raw boxes (confidence 0.10) | 156 | 2 | 3 | 38.5% | 10.9 / 22.5 mm |
| the same, after refine + colour | 154 | 0 | 3 | 96.1% | 0.47 / 2.09 mm |
| YOLO26s, one class, 300 epochs, raw boxes (confidence 0.15) | 166 | 23 | 7 | none | 7.5 / 23.6 mm |
| the same, after refine + colour (confidence 0.25) | 160 | 1 | 5 | 98.1% | 0.49 / 1.18 mm |

- "Colour right" counts the sticks that were found: 157 of 160, which is 93% of all 168.
- Photos with every stick found and nothing extra: 6 of 14.
- YOLO26s after only 120 epochs was worse than the old weights (13 false sticks). Train long
  and choose `detection.confidence_threshold` per model with `scripts/evaluate_sticks.py`.
- From the labelled geometry on all 68 photos: 674 of 681 sticks kept; end points move by
  0.4 mm (median). Colour right 98.2% on the 14 validation photos.
- One training run on a laptop GPU. No like-for-like YOLO11 run: on that GPU YOLO11s did not
  learn at all, which contradicts the Colab runs and is treated as a device problem.
- Known weak points: in bundles a proposal can snap onto a touching neighbour; a false
  proposal inside a pile passes the mat test; on 720p stills the pile is traced badly.

### The judge on the recorded turns (milestone 2, first part)

Eleven clips, 1280x720 with a picture area of 1280x536, hand-held phone, about 2 px/mm (a
stick is about 351 x 6 px). Ten are consecutive turns of one game, one shows two crossed
sticks. No ground truth: nobody measured the sticks.

| Turn | Clip | Camera shift | Result of the corrected judge |
|---|---|---|---|
| 1 | 100858 | 5.1 px | fault: 2 sticks left their place |
| 2 | 100909 | 1.8 px | fault: another stick moved 1.55 +- 0.013 mm |
| 3 | 100917 | 0.6 px | fault: another stick moved 1.59 +- 0.014 mm |
| 4 | 100924 | 0.9 px | ok, green, 3 points |
| 5 | 100932 | 0.4 px | fault: another stick moved 2.54 +- 0.011 mm |
| 6 | 100939 | 2.8 px | ok, colour unknown, points pending |
| 7 | 100946 | 4.7 px | unclear: maybe 0.48 mm; the alignment on the mat is uncertain there by 0.14 mm |
| 8 | 100954 | 22.7 px | unclear: maybe 0.62 mm; all sticks shifted together against the mat |
| 9 | 100959 | 7.5 px | ok, colour unknown, points pending |
| 10 | 101008 | 2.4 px | unclear: a stick with a clear change that could not be measured |
| | 142552 | 9.1 px | unclear: sticks and cloth moved about 1.5 mm against each other |

- The "+-" value is the error of the line fit only (see "open" above).
- Coverage: 28-36% of the stick edges could be measured; the middle of the pile cannot.
- Quiet pairs (two halves of one quiet segment, 14 pairs): nothing taken, nothing moved.
  Largest displacement 0.29 mm, largest score 34. Thresholds by the 1.5-times rule: 0.44 mm
  and score 51. They belong to this recording and are a heuristic.
- Two rules were set after looking at these clips: a "stick became mat" region between 1.6
  and 1.8 stick widths counts as one taken stick marked ambiguous; a common shift of all
  sticks against the mat of 0.44 mm or more makes a turn unclear.
- The verdicts of turns 7, 8 and the crossed clip changed when the reference changed from
  the sticks to the mat. Without ground truth nobody can say which is right; "unclear" is the
  honest outcome for hand-held video.

### Evidence from the recordings and the photos

- **The camera moves** between the stills of a turn: 0.4 to 23 px. A plain difference image
  lights up every stick.
- In 4 of 10 clips the hand is in view from the first frame; the "before" still then comes
  from the end of the previous clip.
- **Sticks are not straight in the image** (380 sticks in the photos): the middle lies 0.27 mm
  (median) off the line through the ends, up to 1.8 mm. The bow does not depend on where the
  stick lies in the picture, which points to bent sticks rather than the lens.
- The photo camera, an older phone, gives 9.9 px/mm, a stick/mat contrast of 143 grey levels
  and noise of 2.4. Within one photo the axis of a stick is repeatable to a few micrometres
  on a clean 30 mm stretch; that is a local repeatability, not an accuracy.

## Milestone 4 (now first): capture and an independent reference

The judge needs a coordinate system that does not depend on the sticks. Today it uses the
texture of the cloth, which the hand can disturb. Build the capture first.

1. **Fix the camera** (arm or tripod over the table). Then use `fine_alignment.reference:
   identity` and check the residual; a fixed camera still has mount flex and autofocus.
2. **Markers on the mat** (AprilTag or ChArUco in the corners, some kept out of the fit as a
   check): scale in mm, and a reference that the hand does not disturb. Keep the mat plain,
   saturated and matt between them.
3. **Use the most pixels the camera has.** Photos give 9.9 px/mm, the clips 2 px/mm. For video
   record 4K (2160 px across 35 cm is about 6 px/mm), at least 1080p, full picture.
4. **Camera settings**: main lens, fixed zoom, focus, exposure and white balance,
   stabilisation off.
5. **One camera profile** (scale, lens parameters where needed) used by every step.
   Calibrate the lens only where it pays: a wide-angle lens or a tilted camera.
6. **Record and set aside**: 20 s of an untouched pile; then several games. Put one recording
   session away as a held-out test set before any tuning.
7. **Label**: stills with full piles of 41 sticks and the Mikado stick, for the detector; and
   for 30-50 turns which stick was taken and whether another moved.

Done when: with the fixed camera and markers, quiet pairs read below 0.1 mm everywhere, and
the residual on markers that were kept out of the fit is reported.

## Milestone 3: a benchmark with known movement

Thresholds, sensitivity and false-fault rates need ground truth. Three sources:

1. **A physical rig**: one real stick on a slide or against feeler gauges, moved by known
   amounts (0.05 to 5 mm; sideways, pivot about one end, along its axis), at several places
   in the picture, alone, crossing others, touching others. This includes the real camera,
   compression and shadows.
2. **Real legal turns** from a stable scene, and turns with a deliberate nudge.
3. **Blender pairs** (see `docs/next_steps.md` in `mikado-blender`): exact ground truth,
   depth, shadows, camera jitter, many pair kinds.

The evaluator (`scripts/evaluate_judge.py`) must report, with denominators: verdict right;
taken stick right; moved stick right; movement size error; `unclear` and `not_judged` counts;
detection by movement size and kind; false faults on legal turns. Choose the operating point
per turn (accepted false-fault rate, smallest movement of interest), calibrate on one set of
piles and report on another.

Done when: a table "movement size against detection rate, at a stated false-fault rate"
exists for the fixed camera, from data that was not used for tuning.

## Milestone 2b: the taken stick in dense piles

A taken stick that crossed many others leaves many small "became mat" pieces. Today they are
often not joined, and the turn gets no verdict. Reviewer's experiment: voting for lines over
all "became mat" pixels (Hough), three local line refinements and the known stick length
removed the problem in 18 of 20 and 19 of 20 simulated legal turns.

Build: line hypotheses from all lost pixels, short pieces included; score competing
explanations (one stick taken; a stick moved; two taken; a neighbour slid into the place)
with lost and gained area, width, length, edge agreement and tip colours; keep the ambiguity
when two explanations score alike. Do not mask a disputed region as if it were known.

Done when: the 41-stick stress script (30 legal turns) gives at least 27 `ok` and no fault,
and the touching-pair cases stay right.

## Milestone 2c: complete the measurement

- Measure every stretch that can be measured, found from the before-still alone (paired
  edges, known width), not only the stretches that the change score proposes.
- Movement along the stick's axis: stick ends, paint edges, two-dimensional registration
  where there is structure. Report sideways and axial observability separately.
- Follow a stick along a gentle curve (about 10% of the sticks bow by more than 0.7 mm).
- Uncertainty: add the alignment error and the correlation along the stick to the fitted
  error; check that stated intervals hold on the benchmark of milestone 3.
- Coverage: report measured edge length, sticks with useful support, and sticks that could
  not be checked, separately.

## Milestone 5: live video

Two stills cannot show a stick that moved and came back. Track visible sticks against the
last verified state on every frame, outside a hand mask; decide per event, not per frame;
keep a short evidence clip; let the players confirm disputed turns. A pile model that
persists through the game replaces detecting 41 sticks again each turn. Movement fully
under the hand stays unobservable.

## Milestone 6: a second camera (agreed)

One fixed top camera stays the default. A second camera is an option; a low camera at the
side (20-30 deg above the table, opposite the player) sees vertical movement and looks past
the hand. By geometry, from the top a 2 mm vertical drop of a stick end looks like 0.4 mm at
100 mm from the picture centre and like nothing at the centre.

Corrections from the review to the earlier plan:
- Combine evidence, not final verdicts. A side camera that does not know which stick was
  taken can mistake the taken stick's movement for a fault. `combine_cameras` exists as
  structure only; a secondary camera cannot turn an unidentified turn into `ok`.
- A mat homography does not put a raised stick at its true table position: 10 mm above the
  mat appears about 27 mm away in a view from 20 deg. Movement is compared within one camera;
  comparing positions between cameras needs calibrated geometry.
- Two cameras that each call faults raise the false-fault rate unless calibrated together.
- Calibrate the lens of a tilted camera before rectifying its image.
- Compare elevations by experiment; 20-30 deg is a starting point, not a result.

## Milestone 7: stick set profiles (agreed)

Other sticks as one configuration per set, chosen once per game.

| Variation | Decision | Reason |
|---|---|---|
| Other length, width or tip length, one size per set | support | configuration (`sticks.*`); `colour.py` now uses the tip length |
| Other tip colours, same marking style | support | label 20-30 photos, refit with `scripts/fit_colours.py` |
| Rings, bands, spiral | support | needs a colour profile along the stick; the Mikado stick needs it anyway |
| Plastic, fully coloured, much thicker sticks | support by retraining | the detector has seen one wooden set |
| Mixed lengths in one game; two sets in one game; recognising an unknown set | reject | the known length gives scale and hidden ends; ambiguity; effort |

A set must have sticks of one length that are rigid (a small bow is fine), a mat colour
clearly different from every stick colour, and markings large enough for the camera (rings
of 1-2 mm need 4K). A grey mat is rejected by `mat.py`.

## Which movement is caught where

| What happens during the turn | Caught by |
|---|---|
| A stick ends up sideways in a different place | the judge today, where a stretch can be measured |
| A stick slides along its own axis | milestone 2c |
| A stick wobbles and returns | milestone 5 |
| A stick end drops straight down | milestone 6; from the top only away from the picture centre |
| A stick moves under the hand | partly milestone 6; otherwise not observable |
| A stick buried in the pile moves | not observable; coverage says how much was checked |

## Limits that remain

- Sticks buried in the middle of the opening pile cannot be checked by any camera.
- If a neighbour slides exactly into the place of the taken stick, the pixels equal a legal
  turn in which the other stick was taken. Only the tip colours can tell.
- A hand-held camera on a cloth that the hand can move leaves turns "unclear". That is by
  design.
