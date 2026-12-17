"""Judge one turn from two stills, from the pixels (no detector).

``judge_stills(before, after, config)`` aligns the after-still onto the
before-still (``mikado.align.align_stills``), finds the taken stick(s)
(``mikado.change``), measures the movement of the other sticks in two stages,
reads the colour of the taken stick and applies the verdict table:

| Taken sticks | Moved sticks   | Status     |
|--------------|----------------|------------|
| exactly one  | none           | ok         |
| exactly one  | one or more    | fault (or unclear, see below) |
| none         | none           | unfinished |
| none         | one or more    | fault (or unclear, see below) |
| two or more  | any            | fault      |

Movement, two stages:

1. *Candidates* (``mikado.change.movement_candidates``): the normal flow at the stick
   edges above ``change.candidate_displacement_mm``; candidates on one line are one
   candidate stick.
2. *Measurement* (``mikado.measure``): each candidate is extended along its line to the
   longest clean stretch of that stick and measured precisely: displacement inside the
   stretch, its standard error and ``z`` = displacement / standard error.

The hand-held camera tilts a little between the stills; after a similarity alignment
this leaves a residual that grows with the distance ``r`` from the picture centre, at
worst ``shift_px * (r / focal_px) ** 2``. This *allowance* is subtracted from the
displacement (at the end of the stretch where it is evaluated). A measured stick is

- ``confirmed`` when displacement - allowance >= ``movement.min_displacement_mm`` and
  (displacement - allowance) / standard error >= ``movement.min_significance``;
- ``weak`` when the displacement after the allowance passes but ``z`` does not;
- ``tilt`` when the displacement passes but not after subtracting the allowance;
- not moved otherwise (kept in ``TurnResult.measured`` for checking).

Confirmed sticks make a fault; weak or tilt-explainable movement alone makes the turn
``unclear`` (a person should look; no points, not a fault). Candidates on which no
stretch can be measured are listed (``unmeasured``); when the stage-1 reading of one of
them is at least ``change.unmeasured_unclear_mm`` and nothing is confirmed, the turn is
``unclear`` too (stage 1 alone never makes a fault).

A turn is ``not_judged`` when a still is missing, a hand is in a still, or the
alignment is not reliable. ``checked_fraction`` says how much of the stick edges lie on
stretches long enough to be measured (``mikado.measure.survey_coverage``).

``combine_cameras`` combines the results of several cameras of one turn.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mikado.align import FineAlignConfig, StillAlignment, align_stills
from mikado.change import (
    ChangeConfig, ChangeMasks, MovedSegment, TakenStick, compute_masks, displacement_map,
    estimate_scale, find_taken_sticks, group_segments, largest_reading, taken_footprint,
)
from mikado.colour import ColourClassifier, tip_features
from mikado.measure import (
    MeasureConfig, Stretch, StretchMeasurement, find_stretch, measure_stretch, on_stretch, survey_coverage,
    to_grey,
)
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

    min_displacement_mm: float = 0.30
    min_significance: float = 72.3

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MovementConfig":
        section = config.get("movement", {}) or {}
        return cls(**{k: v for k, v in section.items() if k in cls.__dataclass_fields__})


@dataclass
class TakenInfo:
    """A taken stick as reported: line, size, colour reading and points.

    ``colour`` is the shown colour ("unknown" below the confidence floor);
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
    colour: str = UNKNOWN_COLOUR
    classifier_colour: str = UNKNOWN_COLOUR
    colour_confidence: float = 0.0
    colour_distance: float = float("nan")
    points: int = 0


MOVE_CONFIRMED = "confirmed"
MOVE_WEAK = "weak"
MOVE_TILT = "tilt"
MOVE_NONE = "none"


@dataclass
class MovedStick:
    """A measured stick stretch (stage 2) and how it was rated.

    ``p1``/``p2`` are the ends of the measured stretch; ``displacement_mm`` /
    ``standard_error_mm`` / ``z`` the measurement (``mikado.measure``);
    ``allowance_mm`` what a tilt of the camera could explain at the end where the
    displacement is evaluated (worst case); ``effective_mm`` and ``effective_z`` the
    displacement after subtracting it; ``state`` one of confirmed / weak / tilt / none;
    ``candidate_mm`` the largest stage-1 reading of the candidate segments;
    ``camera`` the camera that measured it (``combine_cameras``).
    """

    p1: tuple[float, float]
    p2: tuple[float, float]
    length_mm: float
    displacement_mm: float
    standard_error_mm: float
    z: float
    n_stations: int
    end_shifts_mm: tuple[float, float]
    allowance_mm: float
    effective_mm: float
    effective_z: float
    state: str
    candidate_mm: float = 0.0
    camera: str = ""
    segments: list[MovedSegment] = field(default_factory=list)

    @property
    def confirmed(self) -> bool:
        return self.state == MOVE_CONFIRMED


@dataclass
class UnmeasuredCandidate:
    """A stage-1 candidate on which no clean stretch could be measured (listed, not judged)."""

    p1: tuple[float, float]
    p2: tuple[float, float]
    candidate_mm: float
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
    largest_reading_mm: float | None = None
    largest_displacement_mm: float | None = None
    largest_z: float | None = None
    thresholds: dict[str, float] = field(default_factory=dict)
    camera: str = ""
    stills: dict[str, Any] = field(default_factory=dict)
    # images for drawing (not serialised)
    before: np.ndarray | None = field(default=None, repr=False)
    after_aligned: np.ndarray | None = field(default=None, repr=False)

    @property
    def points(self) -> int:
        return self.taken[0].points if self.status == STATUS_OK and self.taken else 0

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


def load_points(classes_path: str | Path) -> dict[str, int]:
    """Points per colour name from configs/classes.yaml."""
    data = yaml.safe_load(Path(classes_path).read_text()) or {}
    return {str(k): int(v) for k, v in (data.get("points") or {}).items()}


def prepare_turn(before_bgr: np.ndarray, after_bgr: np.ndarray, config: dict[str, Any]) -> PreparedTurn:
    """Hand check, alignment, mat masks and the per-turn scale estimate."""
    stills_cfg = StillsConfig.from_config(config)
    change_cfg = ChangeConfig.from_config(config)
    before = np.asarray(before_bgr, np.float32)
    hand = (hand_radius_mm(before, stills_cfg), hand_radius_mm(np.asarray(after_bgr, np.float32), stills_cfg))
    alignment = align_stills(before, after_bgr, FineAlignConfig.from_config(config))
    masks = compute_masks(before, alignment.aligned_after, alignment.valid_mask, change_cfg)
    reference = change_cfg.fallback_px_per_mm
    first = find_taken_sticks(before, alignment.aligned_after, alignment.valid_mask, reference, change_cfg, masks,
                              length_slack=change_cfg.scale_length_slack)
    estimate = estimate_scale(masks, change_cfg, first)
    return PreparedTurn(before, alignment, masks, estimate, hand)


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
    of the config, else the per-turn estimate, else ``change.fallback_px_per_mm``.

    ``measure_all`` also measures every measurable stretch of the still (not only the
    candidates) for ``largest_displacement_mm`` / ``largest_z``: the null check uses it.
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
        "centre_shift_px": float(np.hypot(shift[0] / shift[2] - prep.before.shape[1] / 2.0,
                                          shift[1] / shift[2] - prep.before.shape[0] / 2.0)),
        "exposure": al.exposure,
    }
    estimate, est_source, n_est = prep.scale_estimate
    if px_per_mm is not None:
        scale, source = float(px_per_mm), px_per_mm_source or "given"
    elif change_cfg.px_per_mm:
        scale, source = float(change_cfg.px_per_mm), "config scale.px_per_mm"
    elif estimate is not None:
        scale, source = estimate, f"this turn ({est_source}, {n_est} sticks)"
    else:
        scale, source = change_cfg.fallback_px_per_mm, "fallback (assumed camera scale)"
    thresholds = {"candidate_displacement_mm": change_cfg.candidate_displacement_mm,
                  "min_displacement_mm": move_cfg.min_displacement_mm,
                  "min_significance": move_cfg.min_significance}
    result = TurnResult(STATUS_NOT_JUDGED, "", px_per_mm=scale, px_per_mm_source=source,
                        px_per_mm_turn_estimate=estimate, alignment=alignment, thresholds=thresholds,
                        before=prep.before, after_aligned=al.aligned_after)
    result.stills["hand_radius_mm"] = [round(h, 1) for h in prep.hand_mm]
    if prep.hand_mm[0] >= stills_cfg.hand_min_radius_mm or prep.hand_mm[1] >= stills_cfg.hand_min_radius_mm:
        result.reason = "A hand is in one of the stills."
        return result
    if not al.ok:
        result.reason = f"The stills could not be aligned reliably (correlation {al.correlation:.3f})."
        return result

    taken = find_taken_sticks(prep.before, al.aligned_after, al.valid_mask, scale, change_cfg, prep.masks)
    dmap = displacement_map(prep.before, al.aligned_after, prep.masks, scale, taken, change_cfg)
    candidates = group_segments(dmap, change_cfg.candidate_displacement_mm, scale, change_cfg)
    result.largest_reading_mm = largest_reading(dmap, scale, change_cfg)
    result.taken = [_describe(t, prep.before, scale, classifier, points or {}, turn_cfg) for t in taken]
    result.moved = candidates

    usable = al.valid_mask & ~taken_footprint(prep.before.shape, taken, scale, change_cfg)
    grey_b, grey_a = to_grey(prep.before), to_grey(al.aligned_after)
    coverage = survey_coverage(grey_b, prep.masks.nonmat_before, usable, scale, measure_cfg)
    result.checked_fraction = coverage.fraction
    centre = _picture_centre(prep.before)
    shift_px = float(alignment["centre_shift_px"])
    focal = focal_px(prep.before.shape[1], turn_cfg.fov_deg)
    rater = _Rater(scale, centre, shift_px, focal, move_cfg)
    measured, unmeasured = measure_candidates(grey_b, grey_a, candidates, coverage.stretches, ~usable, scale,
                                              measure_cfg, turn_cfg, prep.masks.nonmat_before)
    result.measured = sorted((rater.rate(m, segs) for m, segs in measured), key=lambda m: -m.displacement_mm)
    result.unmeasured = strong_unmeasured(
        unmeasured, group_segments(dmap, change_cfg.unmeasured_unclear_mm, scale, change_cfg), result.measured,
        scale, measure_cfg, turn_cfg)
    result.moved_sticks = [m for m in result.measured if m.state != MOVE_NONE]
    logger.debug("%d candidate segments, %d measured sticks (%d moved), %d unmeasured; checked %.0f%%",
                 len(candidates), len(result.measured), len(result.moved_sticks), len(result.unmeasured),
                 100 * coverage.fraction)
    readings = [(m.displacement_mm, m.z) for m in result.measured]
    if measure_all:
        for st in coverage.stretches:
            m = measure_stretch(grey_b, grey_a, st, scale, measure_cfg)
            if m is not None:
                readings.append((m.displacement_mm, m.z))
    result.largest_displacement_mm = max((d for d, _ in readings), default=0.0)
    result.largest_z = max((z for _, z in readings), default=0.0)
    result.status, result.reason = verdict(len(taken), result.moved_sticks, move_cfg, shift_px, result.unmeasured,
                                           change_cfg.unmeasured_unclear_mm)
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
    prep = prepare_turn(before_bgr, after_bgr, config)
    return judge_prepared(prep, config, px_per_mm, classifier, points)


def focal_px(width_px: int, fov_deg: float) -> float:
    """Focal length in pixels from the horizontal field of view across ``width_px``."""
    return (width_px / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def tilt_allowance_px(shift_px: float, r_px: float, focal: float) -> float:
    """Worst-case residual (px) a camera tilt can leave at distance ``r_px`` from the
    picture centre after a similarity alignment, if the whole shift came from tilt."""
    return shift_px * (r_px / focal) ** 2


def group_candidates(segments: list[MovedSegment], px_per_mm: float,
                     cfg: TurnConfig | None = None) -> list[list[MovedSegment]]:
    """Candidate segments that lie on one line (both edges of a stick, pieces between
    crossings) as one candidate stick."""
    cfg = cfg or TurnConfig()
    groups: list[list[MovedSegment]] = []
    for seg in sorted(segments, key=lambda sg: -sg.length_mm):
        for group in groups:
            if any(_same_line(seg, other, cfg.merge_angle_deg, cfg.merge_offset_mm * px_per_mm) for other in group):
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
    for group in group_candidates(segments, px_per_mm, turn_cfg):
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
            unmeasured.append(UnmeasuredCandidate(p1, p2, max(sg.displacement_mm for sg in group)))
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
            unmeasured.append(UnmeasuredCandidate(p1, p2, max(sg.displacement_mm for sg in segs)))
        else:
            out.append((m, segs))
    return out, unmeasured


def strong_unmeasured(
    unmeasured: list[UnmeasuredCandidate], strong: list[MovedSegment], measured: list[MovedStick], px_per_mm: float,
    measure_cfg: MeasureConfig | None = None, turn_cfg: TurnConfig | None = None,
) -> list[UnmeasuredCandidate]:
    """Give the unmeasured candidates their stage-1 reading as the first version of the
    judge defined it: segments of at least ``min_segment_mm`` above
    ``change.unmeasured_unclear_mm`` (``strong``). At the lower candidate threshold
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
            host.candidate_mm = max(host.candidate_mm, seg.displacement_mm)
        else:
            out.append(UnmeasuredCandidate(seg.p1, seg.p2, seg.displacement_mm))
    return out


def _near_line(point: Any, p1: Any, p2: Any, tol: float) -> bool:
    """True when ``point`` lies within ``tol`` of the segment ``p1 - p2``."""
    a, b, q = (np.asarray(v, np.float64) for v in (p1, p2, point))
    v = b - a
    t = float(np.clip((q - a) @ v / max(float(v @ v), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(q - (a + t * v))) <= tol


@dataclass
class _Rater:
    """Rates a measurement against the thresholds and the camera-tilt allowance."""

    px_per_mm: float
    centre: tuple[float, float]
    shift_px: float
    focal: float
    cfg: MovementConfig

    def rate(self, m: StretchMeasurement, segments: list[MovedSegment] | None = None) -> MovedStick:
        end = m.p1 if abs(m.end_shifts_mm[0]) >= abs(m.end_shifts_mm[1]) else m.p2
        r = math.hypot(end[0] - self.centre[0], end[1] - self.centre[1])
        allowance = tilt_allowance_px(self.shift_px, r, self.focal) / self.px_per_mm
        effective = max(0.0, m.displacement_mm - allowance)
        eff_z = effective / max(m.standard_error_mm, 1e-12)
        state = rate_state(m.displacement_mm, effective, eff_z, self.cfg)
        segs = segments or []
        return MovedStick(
            p1=m.p1, p2=m.p2, length_mm=m.stretch_length_mm, displacement_mm=m.displacement_mm,
            standard_error_mm=m.standard_error_mm, z=m.z, n_stations=m.n_stations,
            end_shifts_mm=m.end_shifts_mm, allowance_mm=allowance, effective_mm=effective, effective_z=eff_z,
            state=state, candidate_mm=max((sg.displacement_mm for sg in segs), default=0.0), segments=segs,
        )


def rate_state(displacement_mm: float, effective_mm: float, effective_z: float, cfg: MovementConfig) -> str:
    """confirmed / weak / tilt / none (see module docstring)."""
    if displacement_mm < cfg.min_displacement_mm:
        return MOVE_NONE
    if effective_mm < cfg.min_displacement_mm:
        return MOVE_TILT
    if effective_z < cfg.min_significance:
        return MOVE_WEAK
    return MOVE_CONFIRMED


def verdict(
    n_taken: int, moved: list[MovedStick], cfg: MovementConfig | None = None, shift_px: float = 0.0,
    unmeasured: list[UnmeasuredCandidate] | None = None, unmeasured_unclear_mm: float = float("inf"),
) -> tuple[str, str]:
    """Status and a one-sentence reason (see the module docstring)."""
    cfg = cfg or MovementConfig()
    strong_unmeasured = [u for u in unmeasured or [] if u.candidate_mm >= unmeasured_unclear_mm]
    if n_taken >= 2:
        return STATUS_FAULT, f"{n_taken} sticks left their place."
    moved = [m for m in moved if m.state != MOVE_NONE]
    if moved:
        first = "One stick was taken and another" if n_taken == 1 else "No stick was taken, but a"
        confirmed = [m for m in moved if m.state == MOVE_CONFIRMED]
        if confirmed:
            best = max(confirmed, key=lambda m: m.displacement_mm)
            more = f" ({len(confirmed)} sticks)" if len(confirmed) > 1 else ""
            return STATUS_FAULT, (f"{first} stick moved by {best.displacement_mm:.2f} "
                                  f"+- {best.standard_error_mm:.2f} mm{more}.")
        weak = [m for m in moved if m.state == MOVE_WEAK]
        if weak:
            best = max(weak, key=lambda m: m.displacement_mm)
            return STATUS_UNCLEAR, (
                f"Possible movement of {best.displacement_mm:.2f} mm along {best.length_mm:.0f} mm of one stick, "
                f"but the evidence is weak (z {best.effective_z:.0f} after the tilt allowance, "
                f"below {cfg.min_significance:.0f}).")
        best = max(moved, key=lambda m: m.displacement_mm)
        return STATUS_UNCLEAR, (
            f"Possible movement of {best.displacement_mm:.2f} mm, but the camera moved {shift_px:.0f} px "
            f"between the stills and could explain {best.allowance_mm:.2f} mm of it.")
    if strong_unmeasured:
        best_u = max(strong_unmeasured, key=lambda u: u.candidate_mm)
        return STATUS_UNCLEAR, (
            f"Possible movement of about {best_u.candidate_mm:.1f} mm on a stick that cannot be measured "
            f"(no stretch free of crossings).")
    if n_taken == 1:
        return STATUS_OK, "One stick was taken and nothing else moved."
    return STATUS_UNFINISHED, "No stick was taken and nothing moved."


_SEVERITY = {STATUS_FAULT: 3, STATUS_UNCLEAR: 2, STATUS_OK: 1, STATUS_UNFINISHED: 0}


def combine_cameras(results: dict[str, TurnResult], primary: str) -> TurnResult:
    """One verdict from the results of several cameras of the same turn.

    The taken stick, its colour and the points come from the ``primary`` camera. The
    status is the most severe over the cameras that judged (fault > unclear > ok;
    ``unfinished`` only when all of them say so); cameras that are ``not_judged`` are
    ignored unless all are. Moved sticks are kept with the name of their camera.
    Points follow the primary camera's taken stick: when the primary camera did not
    see a taken stick, an ``ok`` from another camera scores nothing.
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
    points: dict[str, int], cfg: TurnConfig,
) -> TakenInfo:
    p1, p2 = t.stick.endpoints
    info = TakenInfo(
        p1=(float(p1[0]), float(p1[1])), p2=(float(p2[0]), float(p2[1])),
        length_mm=t.length_px / scale, width_mm=t.width_px / scale, pieces=t.pieces,
        clean_ends=t.clean_ends,
    )
    if classifier is None:
        return info
    image = np.clip(before, 0, 255).astype(np.uint8)
    feature = tip_features(image, t.stick, [t.stick], scale, classifier.config)
    if feature is None:
        return info
    _, name, margin = classifier.predict(feature)
    stds = np.maximum(np.stack([r.std for r in classifier.references]), classifier.config.min_std)
    means = np.stack([r.mean for r in classifier.references])
    distance = float(np.sqrt((((feature[None, :] - means) / stds) ** 2).mean(axis=1)).min())
    info.classifier_colour, info.colour_confidence, info.colour_distance = name, margin, distance
    if margin >= cfg.min_colour_confidence and distance <= cfg.max_colour_distance:
        info.colour = name
        info.points = int(points.get(name, 0))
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
