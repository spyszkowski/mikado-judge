"""Judge one turn from two stills, from the pixels (no detector).

``judge_stills(before, after, config)`` aligns the after-still onto the
before-still on an independent reference (``mikado.align.align_stills``: the mat,
or the identity for a fixed camera), finds the taken stick(s) (``mikado.change``),
measures the movement of the other sticks in two stages, reads the colour of the
taken stick and applies the verdict table (``verdict``).

Movement, two stages:

1. *Candidates* (``mikado.change.movement_candidates``): the normal-flow *change
   score* at the stick edges above ``change.candidate_score``; candidates on one line
   are one candidate stick. The change score is not a displacement and is never
   reported in millimetres.
2. *Measurement* (``mikado.measure``): each candidate is extended along its line to the
   longest clean stretch of that stick and measured precisely: displacement inside the
   stretch, its standard error and the *score* = displacement / standard error (a
   measurement score, not a statistical significance). Millimetres come from here only.

A measured stick is

- ``confirmed`` when the displacement >= ``movement.min_displacement_mm``, its score >=
  ``movement.min_score`` and the review hint of the registration does not explain it;
- ``weak`` when the displacement passes but the score does not;
- ``tilt`` when the review hint could explain the displacement: the local residual of
  the mat after the alignment (measured), or, for legacy footage aligned on the sticks,
  the camera-tilt allowance ``shift_px * (r / focal_px) ** 2`` (an unverified model);
  it is never subtracted as a correction;
- not moved otherwise (kept in ``TurnResult.measured`` for checking).

Candidates on which no stretch can be measured are listed (``unmeasured``).

A turn is ``not_judged`` when a still is missing, a hand is in a still, the input is
invalid, or the alignment is not reliable. ``checked_fraction`` says how much of the
stick edges lie on stretches long enough to be measured
(``mikado.measure.survey_coverage``).

``combine_cameras`` combines the results of several cameras of one turn.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from mikado.align import FineAlignConfig, StillAlignment, align_stills, residual_at
from mikado.change import (
    ChangeConfig, ChangeMasks, MovedSegment, TakenStick, compute_masks, displacement_map,
    FarMove, estimate_scale, far_footprint, find_changes, find_taken_sticks, group_segments, taken_footprint,
    uncertain_footprint,
)
from mikado.colour import ColourClassifier, tip_features
from mikado.measure import (
    MeasureConfig, Stretch, StretchMeasurement, find_stretch, measure_stretch, on_stretch, survey_coverage,
    to_grey,
)
from mikado.scale import capture_scale
from mikado.stills import StillsConfig, hand_radius_mm

logger = logging.getLogger(__name__)

STATUS_OK = "ok"
STATUS_FAULT = "fault"
STATUS_UNFINISHED = "unfinished"
STATUS_NOT_JUDGED = "not_judged"
STATUS_UNCLEAR = "unclear"
UNKNOWN_COLOUR = "unknown"


@dataclass
class TurnConfig:
    """Verdict and colour settings (``turn`` section of judge.yaml)."""

    min_colour_confidence: float = 0.3
    max_colour_distance: float = 3.0
    classes: str = "configs/classes.yaml"
    fov_deg: float = 65.0
    merge_angle_deg: float = 5.0
    merge_offset_mm: float = 4.0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TurnConfig":
        section = config.get("turn", {}) or {}
        return cls(**{k: v for k, v in section.items() if k in cls.__dataclass_fields__})


@dataclass
class MovementConfig:
    """When a measured stick counts as moved (``movement`` section of judge.yaml)."""

    min_displacement_mm: float = 0.44
    min_score: float = 51.0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MovementConfig":
        section = config.get("movement", {}) or {}
        return cls(**{k: v for k, v in section.items() if k in cls.__dataclass_fields__})


@dataclass
class TakenInfo:
    """A taken stick as reported: line, size, colour reading and points.

    ``points`` is None (pending) when the colour is unknown; ``colour_note`` says why.
    ``colour`` is the shown colour ("unknown" below the confidence floor, or when the
    full length of the stick is not known: ``approximate``);
    ``classifier_colour`` / ``colour_confidence`` / ``colour_distance`` are what the
    classifier said (margin to the second class, normalised distance to the class
    centre), reported for checking by eye.
    """

    p1: tuple[float, float]
    p2: tuple[float, float]
    length_mm: float
    width_mm: float
    pieces: int
    clean_ends: tuple[bool, bool]
    approximate: bool = False
    ambiguous: bool = False
    colour: str = UNKNOWN_COLOUR
    classifier_colour: str = UNKNOWN_COLOUR
    colour_confidence: float = 0.0
    colour_distance: float = float("nan")
    points: int | None = None
    colour_note: str = ""


MOVE_CONFIRMED = "confirmed"
MOVE_WEAK = "weak"
MOVE_TILT = "tilt"
MOVE_NONE = "none"


@dataclass
class MovedStick:
    """A measured stick stretch (stage 2) and how it was rated.

    ``p1``/``p2`` are the ends of the measured stretch; ``length_mm`` the length that was
    observed (clean stations times the station step; bridged crossings do not count);
    ``displacement_mm`` /
    ``standard_error_mm`` / ``score`` the measurement (``mikado.measure``);
    ``allowance_mm`` the review hint at the end where the displacement is evaluated
    (``hint``: "mat residual" measured on the mat, "tilt model" for legacy footage);
    ``effective_mm`` the displacement minus it (only used to decide ``tilt``);
    ``state`` one of confirmed / weak / tilt / none; ``change_score`` the largest
    stage-1 change score of the candidate segments (not a distance);
    ``camera`` the camera that measured it (``combine_cameras``).
    """

    p1: tuple[float, float]
    p2: tuple[float, float]
    length_mm: float
    displacement_mm: float
    standard_error_mm: float
    score: float
    n_stations: int
    end_shifts_mm: tuple[float, float]
    allowance_mm: float
    effective_mm: float
    state: str
    change_score: float = 0.0
    camera: str = ""
    segments: list[MovedSegment] = field(default_factory=list)
    hint: str = ""
    far: bool = False
    ambiguous: bool = False
    alternatives_mm: tuple[float, ...] = ()

    @property
    def confirmed(self) -> bool:
        return self.state == MOVE_CONFIRMED


@dataclass
class UnmeasuredCandidate:
    """A stage-1 candidate on which no clean stretch could be measured (listed, not judged).
    ``change_score``: its largest normal-flow change score (not a displacement)."""

    p1: tuple[float, float]
    p2: tuple[float, float]
    change_score: float
    camera: str = ""


@dataclass
class TurnResult:
    """Verdict of one turn and what it is based on."""

    status: str
    reason: str
    taken: list[TakenInfo] = field(default_factory=list)
    moved: list[MovedSegment] = field(default_factory=list)
    moved_sticks: list[MovedStick] = field(default_factory=list)
    measured: list[MovedStick] = field(default_factory=list)
    unmeasured: list[UnmeasuredCandidate] = field(default_factory=list)
    checked_fraction: float | None = None
    px_per_mm: float | None = None
    px_per_mm_source: str = ""
    px_per_mm_turn_estimate: float | None = None
    alignment: dict[str, Any] = field(default_factory=dict)
    uncertain_footprint_mm2: float = 0.0
    largest_change_score: float | None = None
    largest_displacement_mm: float | None = None
    largest_score: float | None = None
    thresholds: dict[str, float] = field(default_factory=dict)
    camera: str = ""
    stills: dict[str, Any] = field(default_factory=dict)
    # images for drawing (not serialised)
    before: np.ndarray | None = field(default=None, repr=False)
    after_aligned: np.ndarray | None = field(default=None, repr=False)

    @property
    def points(self) -> int | None:
        """Points of an ``ok`` turn; None (pending) when the colour is unknown; else 0."""
        if self.status != STATUS_OK or not self.taken:
            return 0
        return self.taken[0].points if self.colour_known else None

    @property
    def colour_known(self) -> bool:
        return bool(self.taken) and self.taken[0].colour != UNKNOWN_COLOUR

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("before")
        d.pop("after_aligned")
        d["points"] = self.points
        return _jsonable(d)


@dataclass
class PreparedTurn:
    """Everything of a turn that does not depend on the pixel scale (the slow part)."""

    before: np.ndarray
    alignment: StillAlignment
    masks: ChangeMasks
    scale_estimate: tuple[float | None, str, int]
    hand_mm: tuple[float, float]
    camera_px_per_mm: float = 2.0
    camera_source: str = "assumed"


def load_points(classes_path: str | Path) -> dict[str, int]:
    """Points per colour name from configs/classes.yaml."""
    data = yaml.safe_load(Path(classes_path).read_text()) or {}
    return {str(k): int(v) for k, v in (data.get("points") or {}).items()}


def prepare_turn(before_bgr: np.ndarray, after_bgr: np.ndarray, config: dict[str, Any],
                 px_per_mm: float | None = None) -> PreparedTurn:
    """Hand check, alignment, mat masks and the per-turn scale estimate. The camera scale
    for all of them is ``px_per_mm`` when given, else ``mikado.scale.capture_scale``."""
    stills_cfg = StillsConfig.from_config(config)
    change_cfg = ChangeConfig.from_config(config)
    before = np.asarray(before_bgr, np.float32)
    camera_px, camera_source = (float(px_per_mm), "given") if px_per_mm else capture_scale(config, before)
    hand = (hand_radius_mm(before, stills_cfg, camera_px),
            hand_radius_mm(np.asarray(after_bgr, np.float32), stills_cfg, camera_px))
    alignment = align_stills(before, after_bgr, FineAlignConfig.from_config(config), camera_px)
    masks = compute_masks(before, alignment.aligned_after, alignment.valid_mask, change_cfg)
    first = find_taken_sticks(before, alignment.aligned_after, alignment.valid_mask, camera_px, change_cfg, masks,
                              length_slack=change_cfg.scale_length_slack)
    estimate = estimate_scale(masks, change_cfg, first)
    return PreparedTurn(before, alignment, masks, estimate, hand, camera_px, camera_source)


def judge_prepared(
    prep: PreparedTurn,
    config: dict[str, Any],
    px_per_mm: float | None = None,
    classifier: ColourClassifier | None = None,
    points: dict[str, int] | None = None,
    px_per_mm_source: str | None = None,
    measure_all: bool = False,
) -> TurnResult:
    """Judge a prepared turn. Scale: ``px_per_mm`` argument, else ``scale.px_per_mm``
    of the config, else the per-turn estimate, else the camera scale of ``mikado.scale``.

    ``measure_all`` also measures every measurable stretch of the still (not only the
    candidates) for ``largest_displacement_mm`` / ``largest_score``: the null check uses it.
    """
    stills_cfg = StillsConfig.from_config(config)
    change_cfg = ChangeConfig.from_config(config)
    turn_cfg = TurnConfig.from_config(config)
    move_cfg = MovementConfig.from_config(config)
    measure_cfg = MeasureConfig.from_config(config)
    al = prep.alignment
    shift = al.homography @ np.array([prep.before.shape[1] / 2.0, prep.before.shape[0] / 2.0, 1.0])
    alignment = {
        "correlation": al.correlation, "ok": al.ok, "method": al.method,
        "reference": al.reference, "reference_ok": al.reference_ok, "model": al.model,
        "centre_shift_px": float(np.hypot(shift[0] / shift[2] - prep.before.shape[1] / 2.0,
                                          shift[1] / shift[2] - prep.before.shape[0] / 2.0)),
        "exposure": al.exposure,
        "quality": {k: v for k, v in al.quality.items() if k != "mat_cells"},
    }
    estimate, est_source, n_est = prep.scale_estimate
    if px_per_mm is not None:
        scale, source = float(px_per_mm), px_per_mm_source or "given"
    elif change_cfg.px_per_mm:
        scale, source = float(change_cfg.px_per_mm), "config scale.px_per_mm"
    elif estimate is not None:
        scale, source = estimate, f"this turn ({est_source}, {n_est} sticks)"
    else:
        scale, source = prep.camera_px_per_mm, f"fallback: {prep.camera_source}"
    thresholds = {"candidate_score": change_cfg.candidate_score,
                  "min_displacement_mm": move_cfg.min_displacement_mm,
                  "min_score": move_cfg.min_score}
    result = TurnResult(STATUS_NOT_JUDGED, "", px_per_mm=scale, px_per_mm_source=source,
                        px_per_mm_turn_estimate=estimate, alignment=alignment, thresholds=thresholds,
                        before=prep.before, after_aligned=al.aligned_after)
    result.stills["hand_radius_mm"] = [round(h, 1) for h in prep.hand_mm]
    if not prep.masks.mat_before.suitable:
        result.reason = f"The mat is not suitable: {prep.masks.mat_before.reason}."
        return result
    if prep.hand_mm[0] >= stills_cfg.hand_min_radius_mm or prep.hand_mm[1] >= stills_cfg.hand_min_radius_mm:
        result.reason = "A hand is in one of the stills."
        return result
    if not al.ok:
        result.reason = f"The stills could not be aligned reliably (correlation {al.correlation:.3f})."
        return result

    changes = find_changes(prep.before, al.aligned_after, al.valid_mask, scale, change_cfg, prep.masks)
    taken = changes.taken
    footprint = taken_footprint(prep.before.shape, taken, scale, change_cfg)
    far_mask = far_footprint(prep.before.shape, changes.moved_far, scale, change_cfg)
    dmap = displacement_map(prep.before, al.aligned_after, prep.masks, scale, taken, change_cfg, exclude=far_mask)
    candidates = group_segments(dmap, change_cfg.candidate_score, scale, change_cfg)
    result.largest_change_score = max((sg.score for sg in candidates), default=0.0)
    result.taken = [_describe(t, prep.before, scale, classifier, points or {}, turn_cfg, prep.masks.nonmat_after)
                    for t in taken]
    result.moved = candidates
    uncertain = uncertain_footprint(prep.before.shape, taken, scale, change_cfg)
    result.uncertain_footprint_mm2 = float(uncertain.sum()) / scale ** 2

    usable = al.valid_mask & ~footprint & ~far_mask
    grey_b, grey_a = to_grey(prep.before), to_grey(al.aligned_after)
    coverage = survey_coverage(grey_b, prep.masks.nonmat_before, usable, scale, measure_cfg)
    result.checked_fraction = coverage.fraction
    centre = _picture_centre(prep.before)
    shift_px = float(alignment["centre_shift_px"])
    focal = focal_px(prep.before.shape[1], turn_cfg.fov_deg)
    stick_shift = al.quality.get("stick_shift_px")
    alignment["stick_shift_mm"] = None if stick_shift is None else stick_shift / scale
    residual = al.quality.get("mat_residual_px")
    alignment["mat_residual_mm"] = None if residual is None else residual / scale
    mode = "identity" if al.reference == "identity" else ("mat" if al.quality.get("warp_from") == "mat" else "sticks")
    reference = ReferenceCheck.from_alignment(al, scale)
    common = reference.stick_shift_mm if (reference.stick_shift_mm or 0.0) >= move_cfg.min_displacement_mm else 0.0
    rater = _Rater(scale, centre, shift_px, focal, move_cfg, mode, al.quality.get("mat_cells"), common)
    measured, unmeasured = measure_candidates(grey_b, grey_a, candidates, coverage.stretches, ~usable, scale,
                                              measure_cfg, turn_cfg, prep.masks.nonmat_before)
    far = [measure_far(grey_b, grey_a, move, al.valid_mask & ~footprint, scale, measure_cfg, prep.masks.nonmat_before)
           for move in changes.moved_far]
    result.measured = sorted([rater.rate(m, segs) for m, segs in measured] + [rater.rate_far(f) for f in far],
                             key=lambda m: -m.displacement_mm)
    result.unmeasured = strong_unmeasured(
        unmeasured, group_segments(dmap, change_cfg.unmeasured_unclear_score, scale, change_cfg), result.measured,
        scale, measure_cfg, turn_cfg)
    result.moved_sticks = [m for m in result.measured if m.state != MOVE_NONE]
    logger.debug("%d candidate segments, %d measured sticks (%d moved), %d unmeasured; checked %.0f%%",
                 len(candidates), len(result.measured), len(result.moved_sticks), len(result.unmeasured),
                 100 * coverage.fraction)
    readings = [(m.displacement_mm, m.score) for m in result.measured]
    if measure_all:
        for st in coverage.stretches:
            m = measure_stretch(grey_b, grey_a, st, scale, measure_cfg)
            if m is not None:
                readings.append((m.displacement_mm, m.score))
    result.largest_displacement_mm = max((d for d, _ in readings), default=0.0)
    result.largest_score = max((z for _, z in readings), default=0.0)
    result.status, result.reason = verdict(len(taken), result.moved_sticks, move_cfg, shift_px, result.unmeasured,
                                           change_cfg.unmeasured_unclear_score, reference,
                                           identified=not any(t.ambiguous for t in taken))
    return result


def judge_stills(
    before_bgr: np.ndarray | None,
    after_bgr: np.ndarray | None,
    config: dict[str, Any],
    px_per_mm: float | None = None,
    classifier: ColourClassifier | None = None,
    points: dict[str, int] | None = None,
) -> TurnResult:
    """Judge one turn from a before- and an after-still (see module docstring)."""
    if before_bgr is None or after_bgr is None:
        missing = "before" if before_bgr is None else "after"
        return TurnResult(STATUS_NOT_JUDGED, f"The {missing}-still is missing.")
    prep, reason = prepare_or_reason(before_bgr, after_bgr, config, px_per_mm)
    if prep is None:
        return TurnResult(STATUS_NOT_JUDGED, reason)
    try:
        return judge_prepared(prep, config, px_per_mm, classifier, points)
    except _NUMERICAL as exc:
        logger.warning("judging failed: %s", exc)
        return TurnResult(STATUS_NOT_JUDGED, f"The measurement failed ({type(exc).__name__}).")


_NUMERICAL = (np.linalg.LinAlgError, cv2.error, ValueError, FloatingPointError, ZeroDivisionError)
# grey-level spread below which a still has no picture (black, empty, uniform)
_MIN_PICTURE_SPREAD = 2.0


def check_stills(before_bgr: Any, after_bgr: Any) -> str:
    """Why two stills cannot be judged ("" when they can): missing, empty, not colour
    images, different sizes, or no picture content (black or uniform)."""
    for name, img in (("before", before_bgr), ("after", after_bgr)):
        if img is None:
            return f"The {name}-still is missing."
        arr = np.asarray(img)
        if arr.size == 0 or arr.ndim != 3 or arr.shape[2] != 3:
            return f"The {name}-still is not a colour picture (shape {arr.shape})."
        if not np.isfinite(arr).all():
            return f"The {name}-still has invalid values."
        if float(np.asarray(arr, np.float32).std()) < _MIN_PICTURE_SPREAD:
            return f"The {name}-still has no picture content (black or uniform)."
    if np.asarray(before_bgr).shape != np.asarray(after_bgr).shape:
        return (f"The stills have different sizes ({np.asarray(before_bgr).shape[:2]} and "
                f"{np.asarray(after_bgr).shape[:2]}).")
    return ""


def prepare_or_reason(before_bgr: Any, after_bgr: Any, config: dict[str, Any],
                      px_per_mm: float | None = None) -> tuple[PreparedTurn | None, str]:
    """``prepare_turn`` that does not raise: ``(None, reason)`` for invalid stills or a
    failed fit (the turn is then ``not_judged``)."""
    reason = check_stills(before_bgr, after_bgr)
    if reason:
        return None, reason
    try:
        return prepare_turn(before_bgr, after_bgr, config, px_per_mm), ""
    except _NUMERICAL as exc:
        logger.warning("preparing the turn failed: %s", exc)
        return None, f"The stills could not be aligned ({type(exc).__name__})."


def focal_px(width_px: int, fov_deg: float) -> float:
    """Focal length in pixels from the horizontal field of view across ``width_px``."""
    return (width_px / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def tilt_allowance_px(shift_px: float, r_px: float, focal: float) -> float:
    """Worst-case residual (px) a camera tilt can leave at distance ``r_px`` from the
    picture centre after a similarity alignment, if the whole shift came from tilt."""
    return shift_px * (r_px / focal) ** 2


def group_candidates(segments: list[MovedSegment], px_per_mm: float,
                     cfg: TurnConfig | None = None, max_length_mm: float = 180.0 * 1.08) -> list[list[MovedSegment]]:
    """Candidate segments that lie on one line (both edges of a stick, pieces between
    crossings) as one candidate stick; never longer than ``max_length_mm`` (one stick):
    collinear segments farther apart belong to different sticks."""
    cfg = cfg or TurnConfig()
    groups: list[list[MovedSegment]] = []
    for seg in sorted(segments, key=lambda sg: -sg.length_mm):
        for group in groups:
            if any(_same_line(seg, other, cfg.merge_angle_deg, cfg.merge_offset_mm * px_per_mm) for other in group):
                p1, p2 = _extent(group + [seg])
                if math.dist(p1, p2) <= max_length_mm * px_per_mm:
                    group.append(seg)
                    break
        else:
            groups.append([seg])
    return groups


def measure_candidates(
    before_grey: np.ndarray, after_grey: np.ndarray, segments: list[MovedSegment], stretches: list[Stretch],
    blocked: np.ndarray, px_per_mm: float, measure_cfg: MeasureConfig | None = None,
    turn_cfg: TurnConfig | None = None, nonmat: np.ndarray | None = None,
) -> tuple[list[tuple[StretchMeasurement, list[MovedSegment]]], list[UnmeasuredCandidate]]:
    """Stage 2: measure every candidate stick once on the longest clean stretch of its stick.

    A candidate that lies on a stretch already found by the coverage survey uses that
    stretch; otherwise ``find_stretch`` extends it along its line. Candidates that end
    on the same stretch are measured once. Returns the measurements with the candidate
    segments behind them, and the candidates without a measurable stretch.
    """
    mcfg = measure_cfg or MeasureConfig()
    found: list[tuple[Stretch, list[MovedSegment]]] = []
    unmeasured: list[UnmeasuredCandidate] = []
    for group in group_candidates(segments, px_per_mm, turn_cfg, mcfg.length_mm * (1.0 + mcfg.length_tolerance)):
        p1, p2 = _extent(group)
        mid = (np.asarray(p1) + np.asarray(p2)) / 2.0
        direction = np.subtract(p2, p1)
        stretch = next((st for st, _ in found if on_stretch(st, mid, px_per_mm, mcfg, direction)), None)
        if stretch is not None:
            next(segs for st, segs in found if st is stretch).extend(group)
            continue
        stretch = next((st for st in stretches if on_stretch(st, mid, px_per_mm, mcfg, direction)), None)
        if stretch is None:
            stretch = find_stretch(before_grey, p1, p2, px_per_mm, blocked, mcfg, extend=True, nonmat=nonmat)
        if stretch is None:
            unmeasured.append(UnmeasuredCandidate(p1, p2, max(sg.score for sg in group)))
            continue
        q1, q2 = stretch.ends()
        same = next((segs for st, segs in found if on_stretch(st, (q1 + q2) / 2.0, px_per_mm, mcfg, q2 - q1)), None)
        if same is not None:
            same.extend(group)
            continue
        found.append((stretch, list(group)))
    out = []
    for stretch, segs in found:
        m = measure_stretch(before_grey, after_grey, stretch, px_per_mm, mcfg)
        if m is None:
            p1, p2 = _extent(segs)
            unmeasured.append(UnmeasuredCandidate(p1, p2, max(sg.score for sg in segs)))
        else:
            out.append((m, segs))
    return out, unmeasured


@dataclass
class FarMeasurement:
    """A stick that moved far (``FarMove``) and its precise measurement, if any."""

    move: FarMove
    measurement: StretchMeasurement | None


def measure_far(
    before_grey: np.ndarray, after_grey: np.ndarray, move: FarMove, usable: np.ndarray, px_per_mm: float,
    measure_cfg: MeasureConfig | None = None, nonmat: np.ndarray | None = None,
) -> FarMeasurement:
    """Measure a stick that moved far with the precise method: its stretch in the
    before-still (from each possible origin line), the bounded search widened to cover the
    distance between the lost and the gained line. Of several origins (a touching pair) the
    smallest consistent measurement is kept. None when no stretch can be measured: the
    distance between the two lines is then the reading."""
    mcfg = measure_cfg or MeasureConfig()
    wide = replace(mcfg, search_mm=max(mcfg.search_mm, max(move.alternatives_mm, default=0.0) + mcfg.width_mm))
    best: StretchMeasurement | None = None
    for p1, p2 in move.origins:
        stretch = find_stretch(before_grey, p1, p2, px_per_mm, ~usable, wide, extend=True, nonmat=nonmat)
        if stretch is None:
            continue
        m = measure_stretch(before_grey, after_grey, stretch, px_per_mm, wide)
        if m is not None and (best is None or m.displacement_mm < best.displacement_mm):
            best = m
    return FarMeasurement(move, best)


def strong_unmeasured(
    unmeasured: list[UnmeasuredCandidate], strong: list[MovedSegment], measured: list[MovedStick], px_per_mm: float,
    measure_cfg: MeasureConfig | None = None, turn_cfg: TurnConfig | None = None,
) -> list[UnmeasuredCandidate]:
    """Give the unmeasured candidates their stage-1 reading as the first version of the
    judge defined it: segments of at least ``min_segment_mm`` above
    ``change.unmeasured_unclear_score`` (``strong``). At the lower candidate threshold
    neighbouring segments merge and their median hides such a peak. A strong segment on
    a measured stick is decided by the measurement; one elsewhere raises the reading of
    the unmeasured candidate it lies on, or is listed as its own unmeasured candidate."""
    mcfg = measure_cfg or MeasureConfig()
    tcfg = turn_cfg or TurnConfig()
    out = [replace(u) for u in unmeasured]
    width = mcfg.width_mm * px_per_mm
    for seg in strong:
        mid = ((seg.p1[0] + seg.p2[0]) / 2.0, (seg.p1[1] + seg.p2[1]) / 2.0)
        if any(_near_line(mid, m.p1, m.p2, 1.5 * width) for m in measured):
            continue
        host = next((u for u in out if _near_line(mid, u.p1, u.p2, tcfg.merge_offset_mm * px_per_mm)), None)
        if host is not None:
            host.change_score = max(host.change_score, seg.score)
        else:
            out.append(UnmeasuredCandidate(seg.p1, seg.p2, seg.score))
    return out


def _near_line(point: Any, p1: Any, p2: Any, tol: float) -> bool:
    """True when ``point`` lies within ``tol`` of the segment ``p1 - p2``."""
    a, b, q = (np.asarray(v, np.float64) for v in (p1, p2, point))
    v = b - a
    t = float(np.clip((q - a) @ v / max(float(v @ v), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(q - (a + t * v))) <= tol


@dataclass
class ReferenceCheck:
    """What the alignment says about the coordinate system (``align_stills``).

    ``ok``: the reference is independent of the sticks and strong enough (``identity``,
    or a usable mat). ``stick_shift_mm``: common shift of the stick pixels relative to
    the mat (None when not measured)."""

    reference: str = "identity"
    ok: bool = True
    reason: str = ""
    stick_shift_mm: float | None = None

    @classmethod
    def from_alignment(cls, al: StillAlignment, px_per_mm: float) -> "ReferenceCheck":
        shift = al.quality.get("stick_shift_px")
        reason = al.quality.get("reason", "") if al.reference == "mat" else \
            ("the sticks themselves (legacy)" if al.reference == "sticks" else "")
        return cls(al.reference, al.reference_ok, reason, None if shift is None else shift / px_per_mm)


@dataclass
class _Rater:
    """Rates a measurement against the thresholds and the review hint of the registration.

    ``mode`` "mat": the hint is the local residual of the mat after the alignment
    (``mat_cells``, measured); "identity": none; "sticks" (legacy footage without an
    independent reference): the camera-tilt allowance ``shift_px * (r / focal) ** 2``,
    an unverified model of a pure camera tilt. Neither is subtracted as a correction:
    a displacement the hint could explain is a reason for a person to look (``tilt``).
    ``common_mm``: the common shift of all sticks relative to the mat when it is itself
    above the displacement threshold (the sticks moved together, or the cloth slid): a
    stick that moved with the others is then not a confirmed fault either."""

    px_per_mm: float
    centre: tuple[float, float]
    shift_px: float
    focal: float
    cfg: MovementConfig
    mode: str = "sticks"
    mat_cells: list[list[float]] | None = None
    common_mm: float = 0.0

    def allowance_mm(self, point: tuple[float, float]) -> float:
        if self.mode == "identity":
            return self.common_mm
        if self.mode == "mat":
            r = residual_at(self.mat_cells, point)
            return (0.0 if r is None else r / self.px_per_mm) + self.common_mm
        r = math.hypot(point[0] - self.centre[0], point[1] - self.centre[1])
        return tilt_allowance_px(self.shift_px, r, self.focal) / self.px_per_mm

    def rate_far(self, f: FarMeasurement) -> MovedStick:
        """A stick that moved far (lost and gained support): rated like a measurement."""
        out = self.rate(_far_stick(f))
        out.far = True
        out.ambiguous = f.move.ambiguous
        out.alternatives_mm = tuple(f.move.alternatives_mm) if f.measurement is None else ()
        if f.measurement is None:
            out.hint = (out.hint + ", " if out.hint else "") + "distance between the lost and the gained line"
        return out

    def rate(self, m: StretchMeasurement, segments: list[MovedSegment] | None = None) -> MovedStick:
        end = m.p1 if abs(m.end_shifts_mm[0]) >= abs(m.end_shifts_mm[1]) else m.p2
        allowance = self.allowance_mm(end)
        effective = max(0.0, m.displacement_mm - allowance)
        state = rate_state(m.displacement_mm, effective, m.score, self.cfg)
        segs = segments or []
        return MovedStick(
            p1=m.p1, p2=m.p2, length_mm=m.observed_mm or m.stretch_length_mm, displacement_mm=m.displacement_mm,
            standard_error_mm=m.standard_error_mm, score=m.score, n_stations=m.n_stations,
            end_shifts_mm=m.end_shifts_mm, allowance_mm=allowance, effective_mm=effective,
            state=state, change_score=max((sg.score for sg in segs), default=0.0), segments=segs,
            hint={"mat": "mat residual", "identity": ""}.get(self.mode, "tilt model")
            + (" + common stick shift" if self.common_mm > 0 and self.mode != "sticks" else ""),
        )


def _far_stick(f: FarMeasurement) -> StretchMeasurement:
    """The reading of a stick that moved far: its precise measurement, else the distance
    between the lost and the gained line (standard error from the two line fits)."""
    if f.measurement is not None:
        return f.measurement
    mv = f.move
    se = max(mv.standard_error_mm, 1e-6)
    return StretchMeasurement(mv.lost_p1, mv.lost_p2, mv.distance_mm, se, mv.distance_mm / se,
                              (mv.distance_mm, mv.distance_mm), 0, mv.length_mm, observed_mm=mv.length_mm)


def rate_state(displacement_mm: float, effective_mm: float, score: float, cfg: MovementConfig) -> str:
    """confirmed / weak / tilt / none: ``none`` below the displacement threshold, ``weak``
    when the score is too low, ``tilt`` when the review hint (registration) could explain
    the displacement, else ``confirmed``."""
    if displacement_mm < cfg.min_displacement_mm:
        return MOVE_NONE
    if score < cfg.min_score:
        return MOVE_WEAK
    if effective_mm < cfg.min_displacement_mm:
        return MOVE_TILT
    return MOVE_CONFIRMED


def verdict(
    n_taken: int, moved: list[MovedStick], cfg: MovementConfig | None = None, shift_px: float = 0.0,
    unmeasured: list[UnmeasuredCandidate] | None = None, unmeasured_unclear_score: float = float("inf"),
    reference: ReferenceCheck | None = None, identified: bool = True,
) -> tuple[str, str]:
    """The verdict table, written once (status and a one-sentence reason).

    | Sticks that left their place | Other sticks with confirmed movement | Status     |
    |------------------------------|--------------------------------------|------------|
    | exactly one, identified      | none                                 | ok         |
    | exactly one                  | one or more                          | fault      |
    | none                         | none                                 | unfinished |
    | none                         | exactly one                          | unfinished |
    | none                         | two or more                          | fault      |
    | two or more                  | any                                  | fault      |

    ``unclear`` instead of ``ok``: possible but not confirmed movement (weak, explainable by
    the registration, or a strong change score on a stick that cannot be measured), no
    usable reference, the sticks moved together relative to the mat, or the taken stick is
    ambiguous (``identified`` False). With no stick taken, one confirmed movement may be the
    player working on the stick to take (no known target, so no fault); a confirmed and a
    possible one together may be two: ``unclear``. ``not_judged`` (missing stills, a hand,
    invalid input) is decided before this table.
    """
    cfg = cfg or MovementConfig()
    reference = reference or ReferenceCheck()
    confirmed = [m for m in moved if m.state == MOVE_CONFIRMED]
    possible = [m for m in moved if m.state in (MOVE_WEAK, MOVE_TILT)]
    strong_unmeasured = [u for u in unmeasured or [] if u.change_score >= unmeasured_unclear_score]
    if n_taken >= 2:
        return STATUS_FAULT, f"{n_taken} sticks left their place."
    if n_taken == 1:
        if confirmed:
            best = max(confirmed, key=lambda m: m.displacement_mm)
            more = f" ({len(confirmed)} sticks)" if len(confirmed) > 1 else ""
            if best.alternatives_mm and len(best.alternatives_mm) > 1:
                options = " or ".join(f"{v:.1f}" for v in sorted(best.alternatives_mm))
                return STATUS_FAULT, (f"One of two touching sticks was taken and the other moved by {options} mm "
                                      f"(which one was taken is not certain){more}.")
            return STATUS_FAULT, (f"One stick was taken and another stick moved by {best.displacement_mm:.2f} "
                                  f"+- {best.standard_error_mm:.3f} mm{more}.")
        if possible or strong_unmeasured:
            return STATUS_UNCLEAR, _possible_reason(possible, strong_unmeasured, cfg, shift_px)
        if not identified:
            return STATUS_UNCLEAR, ("One stick left its place, but which one, or whether one or two, is not "
                                    "certain (the empty region is wider than one stick, or a neighbour took its "
                                    "place).")
        if not reference.ok:
            return STATUS_UNCLEAR, (f"One stick was taken and nothing else moved relative to the other sticks, but "
                                    f"there is no independent reference ({reference.reason}).")
        if reference.stick_shift_mm is not None and reference.stick_shift_mm >= cfg.min_displacement_mm:
            return STATUS_UNCLEAR, (f"One stick was taken, but the sticks moved together by "
                                    f"{reference.stick_shift_mm:.2f} mm relative to the mat (or the cloth slid).")
        return STATUS_OK, "One stick was taken and nothing else moved."
    if len(confirmed) >= 2:
        best = max(confirmed, key=lambda m: m.displacement_mm)
        return STATUS_FAULT, (f"No stick was taken, but {len(confirmed)} sticks moved (largest "
                              f"{best.displacement_mm:.2f} +- {best.standard_error_mm:.3f} mm).")
    if confirmed and (possible or strong_unmeasured):
        return STATUS_UNCLEAR, ("No stick was taken; one stick moved and another one may have moved: "
                                + _possible_reason(possible, strong_unmeasured, cfg, shift_px))
    if confirmed:
        return STATUS_UNFINISHED, (f"No stick was taken; one stick moved by {confirmed[0].displacement_mm:.2f} mm "
                                   f"(the player may still be working on it).")
    if len(possible) + len(strong_unmeasured) >= 2:
        return STATUS_UNCLEAR, "No stick was taken, but two or more sticks may have moved: " + \
            _possible_reason(possible, strong_unmeasured, cfg, shift_px)
    if possible or strong_unmeasured:
        return STATUS_UNFINISHED, "No stick was taken; one stick may have moved (the player may be working on it)."
    return STATUS_UNFINISHED, "No stick was taken and nothing moved."


def _possible_reason(possible: list[MovedStick], strong_unmeasured: list[UnmeasuredCandidate], cfg: MovementConfig,
                     shift_px: float) -> str:
    """One sentence on the strongest movement that is possible but not confirmed."""
    weak = [m for m in possible if m.state == MOVE_WEAK]
    if weak:
        best = max(weak, key=lambda m: m.displacement_mm)
        return (f"Possible movement of {best.displacement_mm:.2f} mm along {best.length_mm:.0f} mm of one stick, "
                f"but the evidence is weak (score {best.score:.0f}, below {cfg.min_score:.0f}).")
    if possible:
        best = max(possible, key=lambda m: m.displacement_mm)
        if "common stick shift" in best.hint:
            return (f"Possible movement of {best.displacement_mm:.2f} mm, but the sticks moved together relative to "
                    f"the mat (or the cloth slid); with the alignment uncertainty that explains "
                    f"{best.allowance_mm:.2f} mm.")
        what = (f"the camera moved {shift_px:.0f} px between the stills and a tilt could explain"
                if best.hint == "tilt model" else "the alignment on the mat is uncertain there by")
        return f"Possible movement of {best.displacement_mm:.2f} mm, but {what} {best.allowance_mm:.2f} mm."
    best_u = max(strong_unmeasured, key=lambda u: u.change_score)
    return (f"Possible movement of a stick that cannot be measured (no clean, consistent stretch; "
            f"change score {best_u.change_score:.1f}, not a distance).")


_SEVERITY = {STATUS_FAULT: 3, STATUS_UNCLEAR: 2, STATUS_OK: 1, STATUS_UNFINISHED: 0}


def combine_cameras(results: dict[str, TurnResult], primary: str) -> TurnResult:
    """One verdict from the results of several cameras of the same turn.

    The taken stick, its colour and the points come from the ``primary`` camera. The
    status is the most severe over the cameras that judged (fault > unclear > ok;
    ``unfinished`` only when all of them say so); cameras that are ``not_judged`` are
    ignored unless all are. Moved sticks are kept with the name of their camera.
    An ``ok`` needs the primary camera's own ``ok`` (an identified taken stick): an ``ok``
    of another camera while the primary camera did not identify the taken stick is
    ``unclear`` (a person should look), never ``ok``.
    No calibration between the cameras is needed: each camera compares its own stills.
    """
    if primary not in results:
        raise KeyError(f"primary camera {primary!r} not in results")
    judged = {name: r for name, r in results.items() if r.status != STATUS_NOT_JUDGED}
    base = results[primary]
    out = replace(base, camera=primary, moved=[], moved_sticks=[], measured=[], unmeasured=[])
    for name, r in results.items():
        out.moved_sticks += [replace(m, camera=name) for m in r.moved_sticks]
        out.measured += [replace(m, camera=name) for m in r.measured]
        out.unmeasured += [replace(u, camera=name) for u in r.unmeasured]
    if not judged:
        reasons = "; ".join(f"{name}: {r.reason}" for name, r in results.items())
        out.status, out.reason = STATUS_NOT_JUDGED, f"No camera could judge the turn ({reasons})."
        return out
    statuses = {r.status for r in judged.values()}
    if statuses == {STATUS_UNFINISHED}:
        status = STATUS_UNFINISHED
    else:
        status = max((s for s in statuses if s != STATUS_UNFINISHED), key=lambda s: _SEVERITY[s])
    deciding = judged.get(primary) if judged.get(primary) and judged[primary].status == status else \
        next(r for r in judged.values() if r.status == status)
    deciding_name = next(name for name, r in results.items() if r is deciding)
    out.status = status
    out.reason = deciding.reason if deciding_name == primary else f"{deciding_name} camera: {deciding.reason}"
    if status == STATUS_OK and base.status != STATUS_OK:
        # an ok needs the taken stick identified by the primary camera
        out.status = STATUS_UNCLEAR
        out.reason = (f"{deciding_name} camera: {deciding.reason} But the {primary} camera did not identify the "
                      f"taken stick ({base.status}: {base.reason})")
    return out


def _same_line(a: MovedSegment, b: MovedSegment, max_angle_deg: float, max_offset: float) -> bool:
    """True when ``b`` is nearly parallel to ``a`` and both ends of ``b`` lie close to ``a``'s line."""
    pa1, pa2 = np.asarray(a.p1), np.asarray(a.p2)
    pb1, pb2 = np.asarray(b.p1), np.asarray(b.p2)
    ua = (pa2 - pa1) / max(float(np.linalg.norm(pa2 - pa1)), 1e-9)
    ub = (pb2 - pb1) / max(float(np.linalg.norm(pb2 - pb1)), 1e-9)
    if math.degrees(math.acos(min(1.0, abs(float(ua @ ub))))) > max_angle_deg:
        return False
    n = np.array([-ua[1], ua[0]])
    return all(abs(float((p - pa1) @ n)) <= max_offset for p in (pb1, pb2))


def _extent(segments: list[MovedSegment]) -> tuple[tuple[float, float], tuple[float, float]]:
    """End points of the union of segments along their main direction."""
    pts = np.array([p for s in segments for p in (s.p1, s.p2)], np.float64)
    centre = pts.mean(axis=0)
    longest = max(segments, key=lambda s: math.dist(s.p1, s.p2))
    u = np.asarray(longest.p2) - np.asarray(longest.p1)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    t = (pts - centre) @ u
    a, b = centre + u * t.min(), centre + u * t.max()
    return (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))


def _picture_centre(image: np.ndarray) -> tuple[float, float]:
    from mikado.mat import content_box
    x0, y0, x1, y1 = content_box(np.clip(image, 0, 255).astype(np.uint8), 16)
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def _describe(
    t: TakenStick, before: np.ndarray, scale: float, classifier: ColourClassifier | None,
    points: dict[str, int], cfg: TurnConfig, still_there: np.ndarray | None = None,
) -> TakenInfo:
    """Report a taken stick. Its colour is read only when its full length is known (both
    ends found: not ``approximate``); else colour unknown and points pending. Pixels of
    ``still_there`` (not mat in the after-still: sticks that crossed it) are not sampled."""
    p1, p2 = t.stick.endpoints
    info = TakenInfo(
        p1=(float(p1[0]), float(p1[1])), p2=(float(p2[0]), float(p2[1])),
        length_mm=t.length_px / scale, width_mm=t.width_px / scale, pieces=t.pieces,
        clean_ends=t.clean_ends, approximate=t.approximate, ambiguous=t.ambiguous,
    )
    if t.approximate:
        info.colour_note = "full length not known"
        return info
    if classifier is None:
        info.colour_note = "no colour references"
        return info
    image = np.clip(before, 0, 255).astype(np.uint8)
    feature = tip_features(image, t.stick, [t.stick], scale, classifier.config, exclude=still_there)
    if feature is None:
        info.colour_note = "no free tip"
        return info
    _, name, margin = classifier.predict(feature)
    stds = np.maximum(np.stack([r.std for r in classifier.references]), classifier.config.min_std)
    means = np.stack([r.mean for r in classifier.references])
    distance = float(np.sqrt((((feature[None, :] - means) / stds) ** 2).mean(axis=1)).min())
    info.classifier_colour, info.colour_confidence, info.colour_distance = name, margin, distance
    if margin >= cfg.min_colour_confidence and distance <= cfg.max_colour_distance:
        info.colour = name
        info.points = int(points.get(name, 0))
    else:
        info.colour_note = "colour reading not confident"
    return info


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else round(f, 4)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    return value
