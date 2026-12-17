<!-- Independent review of this repository and of mikado-blender.
     Reviewer: Astra 6.3 (codex/gpt-6.3-astra), read-only, no network.
     Reviewed state: mikado-judge 09f742d, mikado-blender 770fa37, plus the plan for the
     stretch measurement that was being implemented. Date: 17 December 2026.
     What was done about it: docs/next_steps.md, section "Independent review".
     Paths in the text are relative to the reviewed snapshot. -->

# Verdict

The architecture is appropriate for **measuring persistent, visible movement**, but the implementation is not yet a reliable judge of Mikado, and the proposed D2 package does not close the most important gaps. The limiting factors are registration against objects that may themselves move, incorrect identification of the removed stick, and lack of independently calibrated measurement uncertainty—not the choice of neural network. I reproduced the test suite and the published simulation results, but also found false faults on legal synthetic turns, real movement absorbed by alignment, and a high-confidence failure of the proposed measurement method. There is also a destructive dataset-management bug that should be fixed immediately. I would retain the hybrid architecture, change the order of the milestones, and make an independently referenced, experimentally calibrated measurement system the next deliverable.

# Findings

**Evidence notation:** **(a)** verified by inspecting the snapshot, including its documentation and supplied results; **(b)** verified by running tests or additional experiments against the snapshot; **(c)** conclusions from established methods, mathematics or engineering practice. Paths below are relative to `mikado-judge/` unless otherwise indicated.

## 1. The dataset re-split script deletes its own source data

**Severity: high — Evidence: (a)**  
**Where:** `scripts/split_dataset.py`, `main()`, especially lines 68–84.

The script collects paths to images and labels inside the existing train and validation directories, recursively deletes those directories, recreates them, then attempts to copy from the original paths. The source files no longer exist. This can destroy the labelled dataset, including files that were not successfully paired.

I did not execute this script.

**What to do:** Disable the script until fixed. Build the new split in a separate directory, verify counts, filenames, hashes and group separation, then replace the original only after successful validation. Preserve the old dataset until the replacement has been verified. Add a temporary-directory regression test that checks file contents, not merely counts.

## 2. Alignment can remove precisely the movement the judge is supposed to detect

**Severity: high — Evidence: (a), (b), (c)**  
**Where:** `src/mikado/align.py`, `align_stills()`, `_ecc_pyramid()`, `robust_homography()`; `configs/judge.yaml`, `fine_alignment`.

The principal registration reference is the pile itself. Robust estimation helps with outliers but does not establish that the camera, rather than a stick, moved. In particular, a long isolated stick has considerable leverage over rotation and scale when the remaining sticks are concentrated near the centre.

I used `tests/test_turn.py`'s `PILE`, `LONE`, `TAKEN` and `tests/helpers.py`'s renderer, seeds 1 and 2, **with no actual camera movement**, removing `TAKEN` and pushing `LONE`.

| True sideways push | Registration error normal to `LONE`, at its midpoint | Largest reading after alignment | Largest reading without alignment |
|---:|---:|---:|---:|
| 0.2 mm | −0.191 mm | 0.081 mm | 0.222 mm |
| 0.3 mm | −0.280 mm | 0.113 mm | 0.332 mm |
| 0.5 mm | −0.475 mm | 0.173 mm | 0.559 mm |
| 0.6 mm | −0.577 mm | 0.212 mm | 0.682 mm |

At a candidate threshold of 0.15 mm, the 0.6 mm case proposed four segments, **none on the pushed stick**. The ground-truth alignment proposed one, on the correct stick.

In a sparse scene with a stationary camera, one stick removed and two remaining, one of which moved 2 mm, the judge returned `ok`, correlation 0.9969, and estimated camera motion of 7.29 px. With just one remaining stick, even a 4 mm push returned `ok`.

This directly contradicts the claim that similarity alignment cannot hide a moved stick. The problem occurs before D2's precision measurement.

**What to do:** Move the fixed camera and independent references into milestone 2. In fixed-camera mode, use identity or a tightly constrained correction estimated from stationary references. Use the sticks to *check* registration, not to define the reference frame. For legacy markerless footage, compare alternative fits, spatially balance the support, test leave-one-region-out stability, and abstain when the answer depends on the fit.

## 3. The taken-stick detector fails badly in the situations where the judge is most needed

**Severity: high — Evidence: (a), (b), (c)**  
**Where:** `src/mikado/change.py`, `find_taken_sticks()`, `_on_line()`, `_net_loss_stick()`, `_extended_ends()`; `src/mikado/turn.py`, `judge_prepared()`.

There are two coupled failure modes:

- A removed stick split into numerous pieces by crossings is missed. Its disappearance is then measured as movement of another stick.
- A stick that moved sufficiently far is classified as removed. Its original footprint is then excluded from movement measurement.

I generated 30 opening-pile stress cases using the repository's existing renderer. Each had 41 sticks, centres independently uniform within ±50 px of `(450,280)`, angles uniform over 180°, random colours, 2 px/mm, pile seeds 0–29, image noise seeds 1 and 2. The last, topmost stick was removed. **No other stick moved.** The scale was supplied explicitly.

| Experiment | Legal turns | Returned `ok` | Returned `fault` |
|---|---:|---:|---:|
| Fixed camera, seeds 0–9 | 10 | 5 | 5 |
| Fixed camera, seeds 10–29 | 20 | 9 | 11 |
| Repository's `CAMERA` transform, seeds 10–29 | 20 | 9 | 11 |

These are synthetic stress cases, not estimates of real-game accuracy. They nevertheless expose a reproducible architectural defect. In all five failures of the first batch, supplying the true removed-stick footprint eliminated the movement segments.

The problem is tractable. In an in-memory experiment, a Hough proposal on the raw vanished-pixel mask followed by three local PCA line refinements and a known-length footprint left no movement segments in 18/20 of the second fixed-camera batch and 19/20 of the shifted batch. This is not a validated replacement: some axial positions were substantially wrong and the experiment assumed one removal. It demonstrates that useful evidence discarded by the current connected-component rules is present.

There is also a simpler counterexample: removing **both** sticks of `_touching_pair()` returned `ok`, one taken stick, width 6.25 mm. The permitted width is up to three stick diameters. Conversely, pushing the isolated `LONE` by 2.5–6 mm while removing `TAKEN` produced two taken sticks.

**What to do:** Generate global line hypotheses from all vanished pixels, including short pieces, then fit a small number of competing scene explanations: removal, translation, rotation, multiple removals and ambiguous replacement. Use both lost **and gained** support routinely, not only when the vanished candidate is oversized. Score hypotheses with width, length, before/after edge correspondence, visible colour markings and unexplained residuals. Do not mask a disputed target as if its identity were certain.

## 4. D2's proposed threshold calibration is mathematically inconsistent

**Severity: high — Evidence: (a), (c)**  
**Where:** `../D2_in_progress_spec.md`, deliverable 2 and acceptance items 3–4; `scripts/judge_video.py`, `null_check()`.

D2 suggests setting the significance floor to 1.5 times the largest null `z`, then the displacement threshold to 1.5 times the largest null displacement among stretches passing that significance floor.

For a positive finite maximum, **no null stretch can satisfy the first condition**. The second maximum is consequently undefined. Selecting a new arbitrary fallback would defeat the instruction not to guess.

More fundamentally, 1.5 times an observed maximum is not a calibrated false-positive probability. The maximum depends on the number, dependence and difficulty of samples. Quiet segments do not reproduce the difficult null hypothesis of an actual legal removal, with changing shadows, exposed surfaces and imperfect target masking.

Even with zero errors and independent trials, the one-sided 95% upper confidence bound for the error probability is \(1-0.05^{1/n}\):

| Error-free trials | Upper bound |
|---:|---:|
| 14 | 19.3% |
| 40 | 7.2% |
| 299 | 1.0% |

These bounds are already optimistic for repeated samples of the same pile, and are not valid as independent validation after fitting to those examples.

**What to do:** Specify an acceptable false-fault probability per **turn**, and separately a minimum physical movement of interest. Calibrate a predefined turn-level statistic, including the maximum over eligible sticks and directions, using representative legal turns. Separate calibration from evaluation by physical pile and capture session. Use empirical quantiles or split-conformal calibration where its exchangeability assumptions are defensible; report confidence bounds and abstention rates. Treat untouched-pile recordings as instrumentation checks, not complete calibration.

## 5. Iterating the prototype's Lucas–Kanade estimator does not solve large displacements

**Severity: high — Evidence: (a), (b), (c)**  
**Where:** `docs/prototypes/edge_measurement_sim.py`, `lk()`, `measure()`; `../D2_in_progress_spec.md`, deliverable 1 and synthetic tests.

Lucas–Kanade is a local optimizer. A 4 mm push at 2 px/mm is 8 px, larger than the stick's 6 px diameter. Iteration alone cannot guarantee convergence from zero displacement. An incorrect alignment can have a small residual and extremely large reported `z`.

I tested the shipped prototype on a single horizontal stick, 2 px/mm, 1 px Gaussian PSF, 1 grey-level noise, uniform background, 20 trials per displacement, seed 42. The prototype's own position and angle perturbations were retained. I also tried an in-memory alternative using a bounded integer-shift search from −10 to +10 px, maximizing median normalized profile correlation, followed by the same iterative LK and weighted fit.

| True push | Prototype median | Prototype within D2 tolerance | Prototype median `z` | Search + LK median | Search + LK within tolerance |
|---:|---:|---:|---:|---:|---:|
| 0.1 mm | 0.102 | 20/20 | 52.8 | 0.102 | 20/20 |
| 0.5 mm | 0.501 | 20/20 | 270.1 | 0.501 | 20/20 |
| 1 mm | 1.000 | 20/20 | 546.8 | 1.000 | 20/20 |
| 2 mm | 2.001 | 20/20 | 1,147.8 | 2.000 | 20/20 |
| 3 mm | 2.599 | 10/20 | 145.4 | 3.000 | 20/20 |
| 4 mm | 1.964 | 0/20 | 71.9 | 4.001 | 20/20 |

This is an isolated-stretch experiment, not evidence that these accuracies are achievable in piles.

**What to do:** Require a bounded coarse search or appropriate pyramid initialization, followed by subpixel optimization. Compare the best and second-best alignment, reject unresolved alternatives, check edge polarity and width, require consistency of both edges, and check reverse registration. Use a sufficiently wide after-image search region. Include touching neighbours and strong distractors in the 3–4 mm acceptance tests.

## 6. The proposed standard error is not the uncertainty of the measurement

**Severity: high — Evidence: (a), (b), (c)**  
**Where:** `docs/prototypes/edge_measurement_sim.py`, `wls_line()`, `measure()`; D2 deliverables 1–2.

The prototype estimates covariance as a residual variance multiplied by the inverse weighted normal matrix. That is a useful diagnostic under restrictive assumptions. It omits:

- shared errors in registration, scale and orientation;
- spatial correlation from blur, interpolation, compression and overlapping profiles;
- uncertainty in the estimated photometric normalization;
- robust weighting, station selection and correspondence errors;
- selection of the more favourable endpoint and the search over many candidate lines.

A common registration bias can move every station coherently and produce almost zero residual variance. The incorrect 4 mm measurement above had a median reported `z` of 71.9. Its estimated precision plainly did not imply accuracy.

The prototype's axial `z` is even less defensible: `abs(num / den) * sqrt(den)` contains no explicit noise variance normalization. It is a score, not a standardized normal statistic.

**What to do:** Retain the local fit uncertainty as one component. Estimate common-mode registration covariance from independent references, propagate it to the local normal direction, and estimate remaining spatial uncertainty using blocks or repeated captures. Use physical error floors established experimentally. Validate interval coverage on known displacements. Until then, call the ratio a **measurement score**, not statistical significance.

## 7. D2's two-stage design measures selected candidates, not every observable stick

**Severity: high — Evidence: (a), (b), (c)**  
**Where:** `../D2_in_progress_spec.md`, deliverables 2–3; `src/mikado/change.py`, `displacement_map()`, `group_segments()`.

The initial normal-flow threshold is a recall bottleneck. A candidate suppressed by alignment or eliminated by morphological filtering cannot be rescued by a better measurement. Finding 6 mm of evidence is also incompatible with retaining the current minimum segment length of 8 mm without an explicit alternate proposal rule.

A normal-flow component is not necessarily a stick centreline. It can be one edge, a shifted after-edge, a shadow or a connected group spanning several sticks. Extending its line is not a reliable way of finding the same material in both images.

The proposed `checked_fraction` is also ambiguous. The fraction of visible edge length that *could* be measured is not the fraction actually measured, much less the fraction of physical sticks checked. A buried stick with no detectable edge disappears from its denominator.

**What to do:** Extract candidate stick stretches from the before-image **independently of change**, using the observer where useful and detector-independent paired edges elsewhere. Measure all suitably supported stretches if computationally feasible. Use normal flow to prioritize work and discover unexplained changes, not as the only entrance to measurement. Report, separately, eligible edge length, successfully measured edge length, sticks with useful support, observable directions, and unknown inventory.

## 8. The verdict rules disagree with the game rule and with each other

**Severity: high — Evidence: (a), (b)**  
**Where:** `CLAUDE.md`, `docs/next_steps.md` milestone 2; `src/mikado/judge.py`, `Judge.judge()`; `src/mikado/turn.py`, `verdict()`; `tests/test_turn.py`, `test_verdict_table()`.

The proposed milestone-2 rule says no removal and at most one moved stick means an unfinished turn. The pixel judge instead faults one sufficiently confirmed movement with no removal. The test explicitly enforces this discrepancy. The interim judge treats two missing sticks alone as ambiguous and not a fault; the pixel judge always faults them.

In a no-camera-motion synthetic scene, moving only `LONE` by 1.5 mm without removing anything gave `fault`. This could be the player manipulating the intended stick. Larger movements can even create a fictitious removal.

D2 removes the old judge but does not explicitly settle this policy conflict. Its multi-camera ordering also allows an `ok` secondary view to produce an `ok` combined outcome when the primary camera has not identified a target.

**What to do:** Define one authoritative state machine before migration. Distinguish a confirmed removal from a disappeared image region. Without a known target, a single moved stick cannot establish a non-target fault. An `ok` completed turn should require an identified removal and adequate inspection of the rest; inconclusive identity should cause review, not automatic scoring. Preserve pending attempts and human resolution in the game record.

## 9. Normal-flow readings are neither calibrated displacement nor lower bounds

**Severity: high — Evidence: (a), (b), (c)**  
**Where:** `src/mikado/change.py`, `displacement_map()`, `group_segments()`, `largest_reading()`; `src/mikado/turn.py`, `verdict()`; `../demo_results/`.

The existing method computes an absolute brightness difference divided by a symmetric gradient and aggregates only pixels that exceed a threshold. It is a useful change cue, but not a generally monotonic measurement of motion.

Re-running the exact scene from `test_a_2mm_push_is_a_fault_with_the_shipped_threshold` produced two moved-stick groups, the largest reading **3.27 mm** for a true push of **2 mm**. The reporting rule would describe this as “at least 3.3 mm”. That lower-bound claim is false. On a clean isolated horizontal stick with known alignment, the median of the selected segment was 3.67 mm for a 2 mm displacement at 2 px/mm.

There is another defect in `largest_reading()`: bisection assumes the existence of a qualifying segment is monotonic in the threshold. Connected-component merging and PCA direction make it non-monotonic. A 14×14 block of values 1, with a diagonal of values 2, at 2 px/mm returned a largest reading of **0**, although `group_segments()` found a qualifying diagonal at 1.04 mm.

The supplied summary's 8.993 mm “largest reading” on turn 1 versus a 4.23 mm largest moved stick illustrates that the displayed statistics are different quantities, not independent measurements of the same maximum.

**What to do:** Stop reporting normal-flow estimates as physical lower bounds. Until the measurement is validated, label them as change scores or use qualitative movement categories. Replace the bisection statistic with a defined statistic on fixed supports, or explicitly evaluate the relevant thresholds.

## 10. The scale and hand checks will break when moving to higher-resolution capture

**Severity: high — Evidence: (a), (b)**  
**Where:** `src/mikado/stills.py`, `hand_radius_mm()`; `src/mikado/turn.py`, `prepare_turn()`, `judge_prepared()`; `src/mikado/change.py`, `find_taken_sticks()`, `estimate_scale()`.

The hand test uses `stills.assumed_px_per_mm`, not the configured or supplied measurement scale. Supplying `scale.px_per_mm: 6` does not fix that test.

I rendered five 41-stick piles at 6 px/mm with no hand. With the measurement scale configured as 6 but the default stills settings, the reported hand radii were **25.3–33.7 mm**, all above the rejection threshold of 16 mm. Using the correct stills scale gave **8.4–11.2 mm**.

Scale bootstrapping also assumes 2 px/mm. The relaxed first pass permits at most \(180\times2\times2.5\times1.08=972\) px. A 6 px/mm stick is about 1,080 px. In a simple four-crossed-stick scene at 6 px/mm, the estimate failed, the fallback produced a false fault, and supplying the true scale produced `ok`.

**What to do:** Make capture geometry a single camera profile, supplied to every component before hand detection or morphological processing. Prefer measured marker scale. Mark missing or inconsistent physical scale as a measurement-quality failure rather than silently making a millimetre verdict using a default.

## 11. The camera-tilt allowance is not a conservative bound

**Severity: high — Evidence: (a), (b), (c)**  
**Where:** `src/mikado/turn.py`, `tilt_allowance_px()`, `group_moved()`; `src/mikado/align.py`, `align_stills()`; D2 deliverable 2.

The expression \(s(r/f)^2\) is a useful order-of-magnitude term for a particular small pure rotation under a pinhole model. It is not a worst-case bound on residual movement after fitting a similarity. Translation and rotation can cancel at the centre, and parallax depends on depth.

Using `tilt_matrix()` with a 1.6° yaw and compensating translation, I generated a legal removal with approximately stationary picture centre. The judge estimated only 0.077 px of centre shift, attained correlation 0.9982, and declared a fault of approximately 1.1 mm. A 2° yaw produced another false fault.

Conversely, pure translation can generate a large allowance even when no tilt occurred. Turn 8 of the demo is a reasonable case for human review, but its quoted 1.1 mm explanation is conditional on an unverified camera-motion model.

**What to do:** Estimate camera pose from independent references where possible. Otherwise report an empirical spatial registration-error envelope from held-out stationary features. Keep the existing allowance, if necessary, as a conservative review heuristic for legacy footage—not as a measured correction or a statistical error term.

## 12. The real-world evaluation does not establish fault sensitivity or specificity

**Severity: high — Evidence: (a), (b), (c)**  
**Where:** `docs/next_steps.md`, `../demo_results/summary.md`; `scripts/evaluate_judge.py`, `evaluate()`; `scripts/evaluate_sticks.py`, `accumulate()`; D2 acceptance.

The ten game clips are useful development examples, not a test set. Thresholds, tilt handling, weak-evidence rules and apparent correctness were all evaluated against the same material. Agreement with a visual inspection of the algorithm's own aligned difference image is not independent ground truth.

The current evaluation script runs the **other judge**, skips unreadable pairs and has no abstention accounting. The D2 replacement improves this, but still needs to distinguish:

- detecting a fault for the correct reason;
- declaring a fault because the target was missed;
- detecting the wrong moving stick;
- detecting a different stick's motion on a multiple-movement turn;
- returning `unfinished` on a completed legal turn;
- abstaining on difficult examples.

The 41-stick experiments above demonstrate why binary fault accuracy alone is insufficient.

**What to do:** Introduce a versioned per-turn evaluation manifest with independent target, movement, visibility and capture-quality annotations. Evaluate the full pipeline and oracle intermediate stages separately. Report denominators including abstentions, risk versus coverage, per-motion sensitivity, target identity, movement localization, score correctness and uncertainty calibration. Freeze a real held-out set before further tuning.

## 13. The colour classifier can award points from a piece of unpainted wood

**Severity: medium — Evidence: (a), (b)**  
**Where:** `src/mikado/turn.py`, `_describe()`; `src/mikado/colour.py`, `tip_features()`, `ColourClassifier.predict()`; `configs/colours.yaml`.

The observer and pixel judge use different information. The observer supplies other sticks to the crossing mask. `_describe()` passes only `[t.stick]`, so that mask cannot exclude any other stick. The `clean_ends` flags are not transferred to `hidden_ends`, and tip windows are fractions of the *observed vanished length*, which may be far shorter than the true stick. The body reference is not masked against crossings either.

I passed `_describe()` the central 100 mm portion of a rendered 180 mm blue stick, with both ends marked unclean. Neither sampled end contained paint. The shipped classifier reported **green**, margin 0.579, distance 1.17, and awarded three points.

The reason is structural: pale green's reference is relatively close to the zero tip-minus-body vector.

**What to do:** Sample paint only when a physically plausible tip or marking has been located. Require valid, uncontaminated body and tip support, use physical marking distances, check agreement between visible ends, and explicitly model unpainted wood and unknown markings. Unknown colour should remain a pending score, not silently lose a player's points.

## 14. The multi-camera plan assumes away correspondence and depth

**Severity: medium — Evidence: (a), (c)**  
**Where:** `docs/next_steps.md`, milestone 6; `../D2_in_progress_spec.md`, deliverable 5; `../mikado-blender/docs/next_steps.md`, section 6.

A camera cannot reliably report movement of a *non-target* stick unless it knows which stick the target was, or establishes a logically equivalent exclusion. A side camera can easily see movement of the target while failing to see its disappearance. Taking the maximum severity then creates false faults.

A mat homography does not rectify an elevated stick onto its correct table position. At 20° elevation, a point 10 mm above the mat can be displaced by approximately \(10\cot20^\circ=27.5\) mm in the rectified plane under a local parallel-projection approximation. A change of height produces apparent in-plane displacement. That is potentially useful evidence, but is not a directly comparable planar measurement.

Finally, OR fusion cannot generally preserve the single-camera false-fault rate. For independent per-camera false-fault probabilities \(p_1,p_2\), the union has probability \(1-(1-p_1)(1-p_2)\).

**What to do:** Reserve the per-camera interfaces now, but fuse evidence rather than final verdicts. Require calibrated projections, target association or explicit exclusion confidence, per-view validity and jointly calibrated error budgets. A secondary camera with uncertain identity should request review. Compare elevations experimentally rather than declaring 20–30° universally optimal.

## 15. The training and validation workflow is vulnerable to leakage and stale data

**Severity: medium — Evidence: (a), (c)**  
**Where:** `scripts/prepare_dataset.py`, `_session_key()`, `split_by_session()`, `write_split()`; `notebooks/train.ipynb`, dataset, synthetic, evaluation and colour cells; `docs/annotation_guide.md`.

A filename prefix identifies a source video, not necessarily a game or independent pile. Consecutive clips of this project illustrate why the distinction matters. A single session is assigned entirely to validation. Rebuilding an existing output does not remove prior split contents.

The notebook copies the dataset only when the local training directory does not exist. Reducing `SYNTHETIC_COUNT`, including setting it back to zero, does not remove previously copied synthetic images. Synthetic cache validity is checked by count, not configuration or generation revision. The notebook clones unpinned repositories, including Blender's `master`, rather than the reviewed revisions. It evaluates colour before fitting the current training split's references.

The annotation guide instructs annotators to guess unknown colours and inferred ends. These are then treated as ground truth. The correct policy is to label the presence of the stick while retaining uncertainty about its colour or hidden endpoint.

**What to do:** Use explicit game/pile/session IDs, immutable split manifests and clean per-run working directories. Pin software, model and generator revisions, record random seeds and actual synthetic counts, fit colour references before evaluation, and include visibility and label-confidence metadata.

# State of the art by component

The comparisons and expected gains below are **(c)** technical recommendations, not measured gains on the real recordings. Current implementation descriptions are **(a)**. Effort is relative to this repository: **L** small localized change, **M** substantial implementation or capture work, **H** new subsystem or substantial training and validation.

| Component | Current choice and assessment | Strong alternative or improvement | Expected gain | Effort / risk |
|---|---|---|---|---|
| Overall architecture | Detector proposals plus direct pixel geometry are appropriate. The pixel judge currently operates without the detector. | Calibrated capture, persistent before-state inventory, direct registration of material features, hypothesis-based target inference and uncertainty-aware decisions. | High: avoids requiring perfect detection twice. | M / medium |
| OBB detection | Single-class YOLO26s at 1280 is a reasonable small-data baseline. No evidence that it is optimal for dense piles. | Retain it; measure proposal recall against lateral error, angle and visible support. Compare like-for-like models and a non-neural line baseline. | Moderate for inventory; little direct improvement to the present pixel judge. | L–M / low |
| Line and wireframe detection | Missing as an independent proposal source. | LSD (von Gioi et al., 2010), EDLines (Akinlar & Topal, 2011), paired-edge Hough/RANSAC; learned alternatives include HAWP (Xue et al., 2020) and DeepLSD (Pautrat et al., 2023). Join across crossings using known width and length. | High potential for recovering fragmented visible support cheaply. | M / medium |
| Keypoints and pose | Tip-to-tip annotations already provide useful supervision. | Endpoint heatmaps plus centreline/tangent fields and visibility heads; symmetric endpoint assignment, known-length pairing. Related ideas: OpenPose Part Affinity Fields (Cao et al., 2017) and associative embedding (Newell et al., 2017). | Potentially high for dense piles and axial features; cannot recover invisible tips. | H / medium-high |
| Instance segmentation | Not currently used. Full masks are not necessary for clean subpixel edges. | Mask R-CNN (He et al., 2017), Mask2Former (Cheng et al., 2022), or a lightweight semantic body/edge network trained with synthetic visibility masks. | Useful for occlusion, separation and visible-support estimates. | H / high annotation and domain-shift risk |
| Promptable segmentation | No need for it in the measurement loop. | SAM 2 (Ravi et al., 2024) as an annotation aid or hand-mask baseline, with automatic consistency checks. | Possible annotation savings; unverified precision on thin touching sticks. | M / medium-high |
| Oriented/line transformers | No evidence a larger detector is the bottleneck. | Compare only after establishing a dense-pile benchmark. Relevant research includes LETR, *Line Segment Detection Using Transformers* (Xu et al., 2021), and Rotated Deformable DETR/ARS-DETR-style oriented detectors. Exact suitability here is unverified. | Unknown; possibly better global association across occlusion. | H / high |
| Mat model | Local Lab chromaticity and robust grid estimates are sensible for a controlled saturated mat. | Acquire an empty-mat reference, jointly model spatial colour and covariance, validate foreground separability, use soft likelihoods rather than only binary masks. | Moderate; fewer false changes from cloth and shadows. | L–M / low |
| Geometry refinement | Robust line fitting to non-mat runs works in separated scenes; ambiguous bundles can pass. | Jointly fit both brightness edges, width, weak curvature and visibility, with neighbourhood competition and physically constrained end placement. See Steger, *An Unbiased Detector of Curvilinear Structures* (1998). | Moderate-high in bundles and at crossings. | M / medium |
| Colour | Tip-minus-body Lab and nearest centres are economical. Margins do not establish probability. | Fit camera-specific class likelihoods with regularized covariance, background/wood rejection, explicit visibility, calibration and multi-marking templates. | High for score reliability; moderate for identity. | L–M / low |
| Still extraction | Percentile frame differences and unregistered averaging can blur real motion. | Register burst frames using stationary references, select sharp stable frames, reject transient occlusion and aggregate robustly. Compare against a single best frame. | High when residual jitter dominates. | M / low-medium |
| Alignment | Gradient phase correlation + ECC + robust similarity are reasonable fallbacks, not an absolute reference. | Fixed camera; independent AprilTag/ChArUco references, robust reprojection fit and residual map. ECC: Evangelidis & Psarakis, *Parametric Image Alignment Using Enhanced Correlation Coefficient Maximization* (2008). | Very high; resolves the largest demonstrated precision bottleneck. | M / low-medium |
| Homography and lens | A freely fitted homography on sticks is dangerous; rejecting all projective geometry is also wrong. | Use the least flexible model supported by independent reference data. Fit a homography on a planar board when pose changes require it; calibrate intrinsics/distortion where residuals justify it. | High under tilt; limited for completely fixed, validated capture. | M / medium |
| Taken stick | Stick-before/mat-after is a strong cue, not unique evidence of removal. | Global line hypotheses, joint loss/gain analysis, before/after correspondence, explicit occlusion and competing removal/motion hypotheses. | Very high in opening piles and touching pairs. | M / medium |
| Normal flow | Good inexpensive change proposal; unreliable displacement estimate. | Keep as a diagnostic and unexplained-change detector. Do not use it as the sole gate. | High reduction in false certainty. | L / low |
| D2 profile measurement | Appropriate physical model for clean, rigid, approximately straight stretches. | Bounded normalized correlation initialization, iterative robust direct alignment, signed two-edge consistency, coherent translation/rotation fit, uncertainty propagation. See Lucas & Kanade (1981) and Baker & Matthews, *Lucas–Kanade 20 Years On: A Unifying Framework* (2004). | Very high on eligible stretches once registration is controlled. | M / medium |
| Subpixel edge/line fitting | Present refinement is not a metrology-grade edge estimator. | Fit an integrated blurred step or paired-edge cylinder profile with width, blur, contrast and background nuisance parameters; compare with direct registration and digital image correlation. See Pan et al., *Two-dimensional digital image correlation for in-plane displacement and strain measurement: a review* (2009). | Better bias control and a useful independent estimator. | M / medium |
| Dense flow, point tracking and learned change | Not justified as primary metrology with the available data. | RAFT (Teed & Deng, 2020), GMFlow (Xu et al., 2022), TAPIR (Doersch et al., 2023), CoTracker (Karaev et al., 2024), and Siamese change models as baselines for larger movements, correspondence and live occlusion. | Potentially useful for recovery and video; submillimetre reliability unverified. | M–H / high |
| Verdict and abstention | Five statuses are useful; rule consistency and uncertainty calibration are missing. | Explicit evidence/state model, per-turn false-alarm control, observability-aware abstention, review and correction workflow. | High reduction in unfair decisions. | M / low-medium |
| Evaluation and Blender | Current simulation isolates measurement under advantageous assumptions; the generator has no pair mode yet. | Independent physical motion rig, held-out games, layered synthetic pairs, visible masks, calibrated camera projection, controlled nuisance sweeps. | Essential for knowing whether any change helps. | M–H / medium |
| Capture | Planned fixed 4K camera and markers should precede further threshold optimization. | Rigid support and reference board, diffuse lighting, short exposure, locked camera processing, measured spatial scale/blur/distortion and independent reference checks. | Very high, probably highest technical return excluding correctness fixes. | L–M / low |
| Second camera | Useful for vertical movement and occlusion; proposed verdict fusion is insufficient. | Calibrated per-view geometry, temporal correspondence, identity-aware fusion and joint calibration. | High for specific blind spots; not necessary to validate the first camera. | H / high |
| Stick profiles | Explicit selection is appropriate. | Shared physical/marking specification across judge and generator; axial templates with reversal symmetry, missing-band handling and per-camera colour calibration. | High for portability and the special stick; little gain for current lateral motion. | M / low-medium |
| Live video | Necessary for a faithful interpretation of “moved during the turn”. | Persistent inventory, hand/arm occlusion masks, stationary-reference registration, per-frame displacement relative to the pre-turn state, event-level temporal decision and correction. | Essential for transient faults; additional false-alarm and occlusion challenges. | H / high |

# Errors and unsupported claims

## Published simulation results

**(b)** I ran all three shipped experiments in `docs/prototypes/edge_measurement_sim.py`. The headline numerical outputs reproduced.

| Run | Usable lateral measurement | Reported median detectable movement | False flags on test stick-readings | False flags on legal turns | Independent test piles |
|---|---:|---:|---:|---:|---:|
| a: 3.6 px/mm, 25 sticks | 92% | 49 µm | 0/960 | 0/40 | 5 |
| b: 3.6 px/mm, 41 sticks | 76% | 80 µm | 0/1,600 | 0/40 | 5 |
| c: 6.7 px/mm, 41 sticks | 93% | 35 µm | 0/960 | 0/24 | 3 |

The interpretation needs substantial correction.

1. **“Every missed movement of 0.2 mm or more was a stick without a stretch free of crossings” is false.**  
   **(a), (b)** `measure()` accepts at least ten valid stations, not necessarily contiguous. I instrumented the existing experiment in memory to record contiguous valid stations. Run a missed a 0.2 mm pivot with **59 consecutive valid stations spanning 32.2 mm** and a 0.5 mm pivot with 33 consecutive stations spanning 17.8 mm. It also missed axial movements with measurable lateral support. A free stretch near the pivot is not necessarily informative about motion at the opposite end.

2. **The reported “minimum detectable movement” is not a measured detection limit.**  
   **(a), (c)** `experiment()` computes the calibrated multiplier times the fitted standard error on the null examples. It does not measure the displacement giving, for example, 90% or 95% detection probability at a specified false-fault rate. The denominator excludes sticks with no usable lateral reading.

3. **The detection counts are much less reassuring than the headline precision.**  
   **(b)** For run b at 0.2 mm, detection was 10/15 lateral, 9/15 pivot and 11/15 axial. At 0.5 mm it was 12/15, 8/15 and 10/15 respectively. Different sticks are sampled at different amplitudes, so the resulting curve need not be monotonic. Use paired amplitude sweeps on the same scenes and substantially more independent scenes.

4. **The simulator has access to information unavailable at runtime.**  
   **(a)** `clear_of_others()` uses all true stick geometries; `measure()` receives the correct stick identity and a very small pose perturbation. Registration and target inference are bypassed. The simulator tests the conditional measurement problem, not the judge.

5. **The lateral endpoint selection differs from the D2 specification.**  
   **(a)** The prototype selects the endpoint with greatest `disp/se`; D2 asks for the greatest observed displacement. These need not be the same endpoint. Define the measurement and decision statistics separately.

## Reported real-world numbers

| Claim | Review |
|---|---|
| “0.68 mm × 1.5 = 1.04 mm” | **(a)** `docs/next_steps.md` and the D2 summary do not support this arithmetic: the result is 1.02 mm. `configs/judge.yaml` instead documents 1.354 px / 1.959 px/mm ≈ 0.691 mm, which does support 1.04 mm after rounding. The demo uses 1.963 px/mm. Record one reproducible source and calculation. |
| Camera shifts of 0.4–10 px | **(a)** The recorded-turn table includes 22.7 px. The difference may be due to cross-clip still selection, but the stated range is not the range of the actual judging inputs. Blender's proposed jitter distribution should reflect that distinction. |
| 674 of 681 sticks kept on validation photos | **(a)** The same section defines validation as 168 labelled sticks. The 681 figure evidently uses a different population or combines results. It cannot be the validation count as written. |
| 98.1% colour accuracy | **(a)** `evaluate_sticks.py`, `print_rows()` divides by matched sticks, not all labels. With 160 matched objects, 98.1% is consistent with 157 correct, or approximately 93.5% of the 168 labels before considering extra predictions. This is not turn-level scoring accuracy. |
| 5 µm single-frame axis localization | **(a), (c)** A local repeatability estimate may be plausible under clean conditions, but there is no reproduction script or physical reference for absolute accuracy in the snapshot. It does not account for systematic calibration and registration errors. |
| The observed bow proves the sticks, not the lens, are responsible | **(a), (c)** Weak correlation with image position does not identify the cause uniquely. A calibration target or the same sticks imaged at multiple positions and orientations would separate lens distortion, material curvature and estimator bias. |
| A fixed camera removes drift and parallax | **(c)** It removes much of the relative camera motion, but mount flex, autofocus, stabilization, vibration, heat and elevated objects still matter. Verify the residual rather than assuming it is zero. |
| 4K gives 6 px/mm over 35 cm | **(c)** Approximately correct if 35 cm refers to the 2,160-pixel **short** dimension. Across 3,840 px it would be 11 px/mm. State the actual field dimensions and measured spatial scale. |
| YOLO11 cannot represent sticks longer than 480 px | **(a), (c)** The notebook's argument refers to a particular stride-16 distributional box head. It is not a global bound on a multiscale detector with coarser heads. The observed length bias is evidence; its stated cause is unverified. |
| The default Blender render takes seconds | **(a)** Judge training documentation assumes this; the generator README says default-resolution runtime has not been measured. The notebook defaults to realistic materials, for which `setup_render()` overrides the configured 16 samples with 64. |

## Other implementation defects

| Severity | Evidence | Location and issue |
|---|---|---|
| High | (a), (b) | `turn.py`, `group_moved()`, `_extent()`: the extent across gaps is counted as confirmed evidence. Two collinear 9 mm segments centred 350 mm apart became **one 359 mm moved stick**, satisfying the length rule and producing a fault. Enforce physical span, correspondence and union-of-observed-interval length. |
| Medium | (a) | `change.py`, `_extended_ends()`: when neither end is clean, the full missing length is added to both ends. A 60 mm observed piece can mask 300 mm. If representing the union of possible footprints, distinguish this uncertain area from confirmed removal. |
| Medium | (a) | `align.py`, `align_stills()`: the ORB fallback actually invokes homography ECC but appends `+ecc rigid` to the method string. Similarity updates added to an existing projective matrix do not make that matrix a similarity. Report and constrain the actual model. |
| Medium | (a) | `align.py`, `align_stills()`, `_changed()`: correlation is evaluated after rejecting and dilating high-difference pixels. It is not independent evidence of alignment accuracy. No sufficient spatial distribution or minimum unchanged-support test is enforced. |
| Medium | (a), (b) | `align.py`, `_match_exposure()` and `_phase_shift()`: two black 128×128 frames raised `numpy.linalg.LinAlgError`; different image dimensions raised an OpenCV assertion. `judge_stills()` should return `not_judged` for invalid input and failed numerical fits. |
| Medium | (a), (b) | `stills.py`, `_choose_before()`, `_choose_after()`: a single uninterrupted 600-frame quiet run selects frames 585–599 for **both** stills. `null_check()` can then test the same segment twice. Explicitly handle no-event clips and deduplicate segments. |
| Medium | (a) | `scripts/judge_video.py`, `null_check()`, `game_scale()`: normal judging uses a game-wide median, whereas null checking ordinarily uses independently estimated or fallback per-turn scales. The time windows also differ. Calibrate the actual deployed measurement pipeline. |
| Medium | (a), (b) | `game.py`, `GameManager.record_judgment()`: recording the same completed turn twice awarded 20 points for one blue stick and appended two records. `start_turn()` can also replace a pending turn. Enforce legal transitions and idempotent finalization in D2. |
| Medium | (a), (b) | `mat.py`, `_normalised_distance()`: a neutral mat with zero chromaticity produces zero radial and perpendicular basis vectors. In a uniform grey image with a red stripe, **100%** of pixels were classified as mat. Reject unsuitable backgrounds explicitly. The generator currently includes grey backgrounds. |
| Medium | (a) | `colour.py`, `ColourConfig.from_config()`: `sticks.tip_length_mm` is not read. Tip windows remain fixed fractions; the claimed support for other tip lengths is not implemented. |
| Low | (a), (b) | `utils.py`, `obb_iou()`: reversing the winding of an identical rectangle gave IoU 0 in one argument order and 1 in the other. Normalize polygon orientation before clipping. Lower priority if this comparison is removed. |
| Low | (a) | `scripts/visualize_obb.py`, `draw_labels_on_image()`: for corners generated by `line_to_obb_corners()`, the displayed centreline connects the midpoints of the long edges and runs across the width. Use `obb_to_line()`. |
| Low | (a) | `src/mikado/visualize.py` imports `JudgmentResult` and `StickMovement`. D2 must migrate this module too, or removing `judge.py` will break visualization and its callers. |
| Low | (a) | `scripts/lines_to_obb.py`, `convert_xml()`: the CLI claims `--default-thickness` overrides the YAML default; the implementation gives the YAML default precedence. |

## Tests that do not establish what their names or comments imply

- **(a), (b)** `test_taken_from_a_touching_pair_while_the_neighbour_slides_one_width_into_its_place()` describes one taken stick and no fault, but never asserts the status. The actual result was `fault`, with a 2.65 mm movement. The two test sticks have different tip colours; this is not an observationally identical legal turn.
- **(a), (b)** `test_taken_from_a_touching_pair_while_the_neighbour_slides_past_its_place()` describes a net-loss recovery. I checked the underlying `TakenStick`: `approximate=False`. The ordinary width test accepted the approximately 6.21 mm vanished region. The test does not exercise `_net_loss_stick()`.
- **(a), (b)** `test_a_2mm_push_is_a_fault_with_the_shipped_threshold()` asserts only the verdict. The wrong displacement and duplicate movement grouping described above pass.
- **(a)** The 1 mm movement tests use `SENSITIVE`, with a 0.5 mm threshold. They test a useful alternative configuration but not the advertised shipped sensitivity.
- **(a)** `test_alignment_recovers_shift_and_rotation_on_the_sticks()` tests stationary remaining sticks. It does not test the effect of small coherent movement on the estimated warp.
- **(a)** `test_movement_the_camera_tilt_could_explain_is_unclear()` checks the arithmetic of the assumed model. It does not validate that model against a known camera pose.
- **(a)** `test_class_mismatch_increases_cost()` in `tests/test_track.py` checks only match count; the alternative matches are outside the distance gate. It cannot establish the effect of class cost.
- **(a)** `test_default_thickness_override()` supplies the same value in the YAML-like dictionary and the argument, so it cannot detect incorrect precedence.
- **(a)** Equality of configuration defaults and the existence of dataclass fields do not demonstrate that a setting affects the correct operation. The unused physical tip length and independent hand scale illustrate this.

## Demo evidence

**(a)** The supplied summary contains four `fault`, four `ok` and two `unclear` results, with eight total points. These are outputs, not verified outcomes.

- `turn_05.png` shows why a neighbouring-stick explanation deserves investigation. Some red outlines describe changed regions or former positions rather than clearly identified surviving sticks. The claim that four physical sticks moved is not established by that card.
- `turn_08.png` illustrates genuine ambiguity. The 1.4 mm reading and 1.1 mm allowance are not independently validated physical quantities. The card also says “blue stick, 10 points” on an unscored `CHECK` turn; distinguish nominal value from awarded points.
- `turn_table.png` displays `OK +0` for an unknown colour and presents displacement estimates without their qualifications. D2 already proposes fixing the first issue. The second needs a reporting change as well.

# What is missing

## A physical measurement specification

**(c)** Define the quantity being measured before optimizing it:

- Maximum movement of the material of a non-target stick, or maximum **observed** displacement?
- Persistent displacement between stills, or any displacement during the attempt?
- Which physical magnitude constitutes a fault? What is the permitted metrological dead band?
- What false-fault rate and missed-fault rate are acceptable?
- When is partial observability sufficient to permit `ok`?

A stick can pivot 1 mm at a hidden end while the visible part moves only 0.05 mm. Reporting a precise 0.05 mm is correct for that stretch and still insufficient to decide that the stick did not move materially.

## A practical real-world ground-truth rig

**(c)** The claim that real data cannot provide submillimetre truth is too pessimistic. Ordinary gameplay footage cannot, but controlled physical experiments can.

Use a micrometer translation stage or independently measured linear slide carrying a real stick. For pivots, constrain one end and measure the other. Include an independent measurement reference, repeat forward and backward to quantify backlash, and verify that the fixture itself does not move the mat. Run movements at several image positions and heights, first isolated, then crossing, touching and partly buried.

Capture actual legal removals from mechanically stable scenes, as well as controlled movement during removal. These experiments include the phone's optical processing, compression, shadows and exposure behavior that the present simulator omits. Keep uncontrolled games as an independent final test with uncertain labels marked explicitly.

## Directional observability and axial movement

**(a), (b), (c)** Milestone 2 describes axial movement, but D2's precise measurement deliverable is lateral only. In my tests a 2, 3, 4 and 5 mm axial slide of `LONE`, with another stick removed and a stationary camera, all returned `ok`. The largest readings ranged from 0.037 to 0.080 mm.

Use endpoint shape, paint transitions, grain where resolvable, and local two-dimensional direct registration. Check the conditioning of the local gradient matrix or equivalent information matrix. An edge provides strong normal information but almost no tangential information: the classical aperture problem. Report lateral, axial and out-of-plane observability separately. Additional permanent markings, if allowed by the playing set, would be more useful for this problem than a larger detector.

## A defensible uncertainty model

**(c)** At a minimum, model a signed sideways measurement at station \(i\) as

\[
d_i=a+b s_i+\mathbf n_i^\top J_i\,\delta\theta_{\rm camera}
       +\epsilon_i+\eta_i ,
\]

where \(a,b\) describe rigid planar movement over the observed stretch, \(J_i\) is the camera-warp Jacobian, \(\epsilon_i\) represents local measurement noise and \(\eta_i\) covers model mismatch.

The camera term is correlated across stations. More stations cannot average it away. Estimate the covariance of the fitted displacement using a spatially blocked or empirically validated procedure, including the common camera term. Compare nominal 90% and 95% intervals with observed coverage on known displacements. A large normalized residual should not override failed correspondence or poor visibility.

## A stronger synthetic-pair generator contract

**(a), (c)** `../mikado-blender/scripts/generate.py` currently provides single-image labels, not ground-truth pairs. Its proposed pair interface is useful but should be expanded before implementation:

- Record exact world-space poses before and after, camera intrinsics/extrinsics, projection type, material identity and persistent stick IDs.
- Export per-frame instance-ID and depth buffers as well as visible and amodal centreline/edge intervals. A single visible fraction loses whether usable support is near a pivot, at a tip or distributed along the body.
- Include target removal with no movement, no removal with movement, multiple removals, partial slides, replacement by a neighbour, same- and different-colour neighbours, and all-static pairs.
- Include camera tilt, height changes, focus/blur changes, spatial illumination changes, shadows, saturation, downsampling and phone-like compression. Vary these separately before combining them.
- Use both exact commanded-motion pairs and a separate physically resettled challenge set. Arbitrary planar nudges can intersect neighbouring sticks or pass through supports; frozen-pose pairs are useful for controlled tests but do not represent all real faults.
- Include movement beyond 2 mm. D2 explicitly requires 3 and 4 mm performance.
- Define motion-size evaluation per moved stick. `max_move_mm` plus `kinds` is insufficient when two movements of different kinds and sizes occur on one turn.
- Keep shared random seeds and geometry across amplitude sweeps. Split by underlying pile, not rendered pair or camera.

The generator plan's check that subtracting the camera shift should recover commanded endpoint displacement to 0.05 px is incorrect under roll, perspective and varying depth. Project the same world point through both known cameras to separate object motion from camera motion. Also, a centreline being non-table-coloured is not proof it belongs to the intended stick; it may be covered by another stick. Validate against object-ID buffers.

## Capture quality control

**(a), (c)** `stills.average_frames()` averages unregistered images. The 99.5th-percentile change test on a reduced image can miss localized movement precisely because a stick occupies little area. Averaging reduces independent noise; it does not remove correlated codec error, slow drift or blur. Compare single sharp frames against registered robust burst averages and log within-burst motion.

Acquire a rigid printed reference with redundant distributed landmarks, including some held out from the fit. Validate print dimensions, flatness, reprojection residuals across the field and the precision of small shifts. Mask the markers out of stick, hand and change detection. Zhang's *A Flexible New Technique for Camera Calibration* (2000) and Olson's *AprilTag: A Robust and Flexible Visual Fiducial System* (2011) are relevant starting points.

Lens correction should be an empirical decision. A fixed camera may not need expensive per-frame undistortion, but a one-time field calibration is inexpensive relative to claiming fractions of a millimetre.

## A live-video and game-state validation strategy

**(a), (c)** Two stills cannot establish whether a stick briefly moved and returned. No improvement to the endpoint detector changes this information limit.

Track visible material relative to the last verified pre-turn state. Exclude hand, arm, shadows and uncertain occlusion boundaries rather than inserting artificial black edges. Use temporal evidence to distinguish brief true movement from noise, and calibrate the maximum over all tested frames at the event level. A motion hidden entirely under a hand remains unobservable.

The persistent inventory should support correction, uncertainty and re-observation when sticks become visible, not irrevocably accept the first set of detections. Preserve a small evidence clip and the unresolved decision. Require manual confirmation before committing a disputed score or changing the player.

# Top five changes

1. **Prevent data loss and establish reproducible evaluation inputs.**  
   Fix or disable `split_dataset.py` immediately. Introduce immutable session/pile manifests, fresh split directories, configuration hashes and clean notebook working copies. This is inexpensive and protects the project's scarcest resource. Establish a held-out evaluation partition now, before the next capture and tuning cycle.

2. **Fix the camera and give the judge an independent coordinate system.**  
   Bring forward the rigid mount, locked settings, reference board and camera profile. Add an identity-registration mode for controlled captures, registration validation on stationary references, consistent physical scale throughout the pipeline and registration-aware still averaging. The observed suppression of a true 0.6 mm movement to almost zero at the moved stick makes this a prerequisite for D2, not a later refinement.

3. **Build the measurement benchmark before selecting thresholds.**  
   Collect known lateral, pivot and axial displacements with a simple physical rig, representative legal removals, and independently held-out gameplay. Extend the existing lightweight renderer immediately for broad regression sweeps; add Blender pairs for depth, shadows and geometry in parallel. Make the evaluator report target identity, coverage, movement localization, false faults, missed faults, abstentions and uncertainty coverage. Replace the circular D2 calibration rule with a predefined per-turn operating point.

4. **Replace greedy removal detection with competing physical hypotheses.**  
   Start with the inexpensive global vanished-pixel line-voting experiment, then jointly account for gained support, expected width, known length, endpoint markings and motion into vacated regions. Add explicit ambiguity handling. The current detector produced 16 false faults in 30 fixed-camera legal opening-pile stress cases; improving the downstream displacement estimator alone cannot prevent those failures. Include the supplied touching-pair examples, both-stick removal, and the 41-stick cases as permanent regressions.

5. **Implement a revised D2 measurement and unify the judge around it.**  
   Measure eligible stretches independently of change selection, initialize profile matching with bounded search, refine signed movements subpixel, verify both edges and reverse consistency, and include axial features. Propagate registration uncertainty and validate the resulting confidence empirically. Migrate the demo, evaluator, visualization and game state to the same verdict engine with an explicit unfinished/ambiguous policy. Require the system to identify the correct target and mover, not merely return the expected status. This addresses the precision problem without preserving the current selection and decision errors.

# Do not spend time on

- **Another detector-generation contest** before collecting labelled opening piles and establishing whether proposal recall limits the judge.
- **Training an end-to-end fault network** on ten unlabelled game turns or a purely synthetic distribution.
- **Replacing direct measurement with generic dense flow or promptable segmentation** without a controlled benchmark proving a gain on thin, touching sticks.
- **More tuning of the eleven existing clips**, especially special rules for individual turns or multipliers chosen to reproduce yesterday's statuses.
- **Photorealistic Blender materials and expensive full-resolution detector renders** before the generator produces correct visibility, identity and motion labels.
- **Full multi-camera implementation, automatic stick-set recognition or mixed-length support** before one fixed camera has a defensible accuracy and abstention report.
- **Additional demo-reel polish as an acceptance criterion for measurement quality.** Keep the diagnostic visualizations, but prioritize evidence that can falsify the judge.

# What I could not check

- **(b)** I ran the prescribed snapshot test suite with bytecode and pytest caching disabled, using the designated scratch directory for temporary test files: **148 passed, 1 expected failure, 15.83 seconds**, 149 tests collected. The expected failure is the documented 10 mm near-collinear neighbour case in `tests/test_refine.py`. I also ran prototype experiments a, b and c and the additional in-memory experiments described above.
- **(a)** The snapshot contains the ten-turn summary and three cards, not the original eleven recordings, raw stills, per-turn diagnostic JSON, labelled photographs or trained detector weights. I could not independently reproduce the real-clip verdicts, the 14-pair null result, detector performance, colour accuracy, lens measurements or quoted physical precision.
- I reviewed D2 as a specification. There is no implemented `measure.py` in this snapshot. The initialization experiment tests the supplied prototype, not an unpublished D2 implementation.
- I did not run Blender, Colab training, the neural detector, CVAT import or two-camera capture. Generator physics, the corrected rendering scale, domain transfer and hardware performance remain unverified.
- **(c)** The state-of-the-art comparisons are based on established methods and publications, not a network-assisted literature search. I cannot establish a current leaderboard for this specific task or claim that a named alternative would outperform the implementation without the proposed benchmark.

The demonstrated failures are counterexamples to correctness and measurement claims, not estimates of production error rates. The snapshot does not contain the independent evidence needed to make those estimates.
