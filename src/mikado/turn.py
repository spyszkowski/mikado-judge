"""Judge one turn from two stills, from the pixels (no detector).

``judge_stills(before, after, config)`` aligns the after-still onto the
before-still (``mikado.align.align_stills``), finds the taken stick(s) and the
movement of the other sticks (``mikado.change``), reads the colour of the taken
stick and applies the verdict table:

| Taken sticks | Moved segments | Status     |
|--------------|----------------|------------|
| exactly one  | none           | ok         |
| exactly one  | one or more    | fault (or unclear, see below) |
| none         | none           | unfinished |
| none         | one or more    | fault (or unclear, see below) |
| two or more  | any            | fault      |

Moved segments only make a fault when the evidence is firm. A turn is
``unclear`` (the judge cannot tell; no points, not a fault) when

- no segment is *confirmed*: the hand-held camera tilts a little between the
  stills; after a similarity alignment this leaves a residual that grows with
  the distance from the picture centre. Worst case, if the whole measured shift
  of the camera came from tilt, ``shift_px * (r / focal_px) ** 2`` at distance
  ``r``; a segment is confirmed when its displacement minus this allowance is
  still at or above the movement threshold;
- or the confirmed segments are *weak*: together shorter than
  ``min_confirmed_length_mm`` and none above ``strong_factor`` times the threshold.

A turn is ``not_judged`` when a still is missing, a hand is in a still, or the
alignment is not reliable.

This is the second, pixel-based path next to the interim box judge
(``mikado.pipeline.judge_turn``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mikado.align import FineAlignConfig, StillAlignment, align_stills
from mikado.change import (
    ChangeConfig, ChangeMasks, MovedSegment, TakenStick, compute_masks, displacement_map,
    estimate_scale, find_taken_sticks, group_segments, largest_reading,
)
from mikado.colour import ColourClassifier, tip_features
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
    min_confirmed_length_mm: float = 20.0
    strong_factor: float = 1.5
    merge_angle_deg: float = 5.0
    merge_offset_mm: float = 4.0
    saturation_mm: float = 2.0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TurnConfig":
        section = config.get("turn", {}) or {}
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


@dataclass
class MovedStick:
    """Moved segments that lie on one line (usually both edges of one stick), as reported.

    ``displacement_mm`` is the largest segment displacement; ``allowance_mm`` what a
    tilt of the camera could explain there (worst case); ``effective_mm`` the
    largest ``displacement - allowance`` of its segments; ``confirmed`` whether
    that is still at or above the movement threshold.
    """

    p1: tuple[float, float]
    p2: tuple[float, float]
    length_mm: float
    displacement_mm: float
    allowance_mm: float
    effective_mm: float
    confirmed: bool
    confirmed_length_mm: float
    segments: list[MovedSegment] = field(default_factory=list)


@dataclass
class TurnResult:
    """Verdict of one turn and what it is based on."""

    status: str
    reason: str
    taken: list[TakenInfo] = field(default_factory=list)
    moved: list[MovedSegment] = field(default_factory=list)
    moved_sticks: list[MovedStick] = field(default_factory=list)
    px_per_mm: float | None = None
    px_per_mm_source: str = ""
    px_per_mm_turn_estimate: float | None = None
    alignment: dict[str, Any] = field(default_factory=dict)
    largest_reading_mm: float | None = None
    threshold_mm: float | None = None
    stills: dict[str, Any] = field(default_factory=dict)
    # images for drawing (not serialised)
    before: np.ndarray | None = field(default=None, repr=False)
    after_aligned: np.ndarray | None = field(default=None, repr=False)

    @property
    def points(self) -> int:
        return self.taken[0].points if self.status == STATUS_OK and self.taken else 0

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
) -> TurnResult:
    """Judge a prepared turn. Scale: ``px_per_mm`` argument, else ``scale.px_per_mm``
    of the config, else the per-turn estimate, else ``change.fallback_px_per_mm``."""
    stills_cfg = StillsConfig.from_config(config)
    change_cfg = ChangeConfig.from_config(config)
    turn_cfg = TurnConfig.from_config(config)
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
    result = TurnResult(STATUS_NOT_JUDGED, "", px_per_mm=scale, px_per_mm_source=source,
                        px_per_mm_turn_estimate=estimate, alignment=alignment,
                        threshold_mm=change_cfg.threshold_mm,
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
    moved = group_segments(dmap, change_cfg.threshold_mm, scale, change_cfg)
    result.largest_reading_mm = largest_reading(dmap, scale, change_cfg)
    result.taken = [_describe(t, prep.before, scale, classifier, points or {}, turn_cfg) for t in taken]
    result.moved = moved
    centre = _picture_centre(prep.before)
    shift = float(alignment["centre_shift_px"])
    focal = focal_px(prep.before.shape[1], turn_cfg.fov_deg)
    result.moved_sticks = group_moved(moved, scale, centre, shift, focal, change_cfg.threshold_mm, turn_cfg)
    result.status, result.reason = verdict(len(taken), result.moved_sticks, change_cfg.threshold_mm, turn_cfg,
                                           shift)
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


def group_moved(
    segments: list[MovedSegment], px_per_mm: float, centre: tuple[float, float], shift_px: float,
    focal: float, threshold_mm: float, cfg: TurnConfig | None = None,
) -> list[MovedStick]:
    """Confirm every segment against the tilt allowance and merge the segments that lie
    on one line (both edges of a stick, pieces between crossings) into one moved stick."""
    cfg = cfg or TurnConfig()
    rated = []
    for seg in segments:
        mid = ((seg.p1[0] + seg.p2[0]) / 2.0 - centre[0], (seg.p1[1] + seg.p2[1]) / 2.0 - centre[1])
        allowance = tilt_allowance_px(shift_px, math.hypot(*mid), focal) / px_per_mm
        rated.append((seg, allowance, seg.displacement_mm - allowance))
    groups: list[list[int]] = []
    for i, (seg, _, _) in enumerate(rated):
        for group in groups:
            if any(_same_line(seg, rated[j][0], cfg.merge_angle_deg, cfg.merge_offset_mm * px_per_mm)
                   for j in group):
                group.append(i)
                break
        else:
            groups.append([i])
    out = []
    for group in groups:
        items = [rated[i] for i in group]
        p1, p2 = _extent([it[0] for it in items])
        confirmed = [it for it in items if it[2] >= threshold_mm]
        conf_len = 0.0
        if confirmed:
            c1, c2 = _extent([it[0] for it in confirmed])
            conf_len = math.dist(c1, c2) / px_per_mm
        best = max(items, key=lambda it: it[2])
        out.append(MovedStick(
            p1=p1, p2=p2, length_mm=math.dist(p1, p2) / px_per_mm,
            displacement_mm=max(it[0].displacement_mm for it in items),
            allowance_mm=best[1], effective_mm=best[2], confirmed=bool(confirmed),
            confirmed_length_mm=conf_len, segments=[it[0] for it in items],
        ))
    out.sort(key=lambda m: -m.displacement_mm)
    return out


def verdict(
    n_taken: int, moved: list[MovedStick], threshold_mm: float, cfg: TurnConfig | None = None,
    shift_px: float = 0.0,
) -> tuple[str, str]:
    """Status and a one-sentence reason (see the module docstring)."""
    cfg = cfg or TurnConfig()
    if n_taken >= 2:
        return STATUS_FAULT, f"{n_taken} sticks left their place."
    if moved:
        confirmed = [m for m in moved if m.confirmed]
        strong = any(m.effective_mm >= cfg.strong_factor * threshold_mm for m in confirmed)
        long_enough = sum(m.confirmed_length_mm for m in confirmed) >= cfg.min_confirmed_length_mm
        first = "One stick was taken and another" if n_taken == 1 else "No stick was taken, but a"
        if confirmed and (strong or long_enough):
            size = max(m.displacement_mm for m in confirmed)
            # the edge measurement saturates above about 2 mm: larger values are lower bounds
            amount = f"at least {size:.1f} mm" if size >= cfg.saturation_mm else f"about {size:.1f} mm"
            return STATUS_FAULT, f"{first} stick moved by {amount}."
        largest = max(moved, key=lambda m: m.displacement_mm)
        if not confirmed:
            return STATUS_UNCLEAR, (
                f"Possible movement of {largest.displacement_mm:.1f} mm, but the camera moved {shift_px:.0f} px "
                f"between the stills and could explain {largest.allowance_mm:.1f} mm of it.")
        total = sum(m.confirmed_length_mm for m in confirmed)
        return STATUS_UNCLEAR, (
            f"Possible movement of {largest.displacement_mm:.1f} mm, but only along {total:.0f} mm of one stick: "
            f"too little to call a fault.")
    if n_taken == 1:
        return STATUS_OK, "One stick was taken and nothing else moved."
    return STATUS_UNFINISHED, "No stick was taken and nothing moved."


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
