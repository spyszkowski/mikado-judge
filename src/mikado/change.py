"""What changed between two aligned stills: the taken stick(s) and movement of the rest.

Inputs are the before-still and the after-still warped onto it
(``mikado.align.align_stills``), plus the mask of pixels valid in both.

- **Taken sticks** come from the region that is stick (not mat) before and mat
  after (``mikado.mat`` masks of both stills). A stick that crossed other sticks
  leaves a broken line there (the crossed sticks are still not mat after), so
  pieces that lie on one line are collected into one candidate. A candidate is
  a taken stick when it is about one stick wide and not longer than a stick.
  Thin slivers along a stick that merely shifted sideways are too narrow.
- **Movement candidates** (stage 1) of the remaining sticks come from the *normal
  flow*: at an edge the brightness difference between the stills divided by the
  edge gradient is the displacement across the edge, in pixels. Only pixels on or
  next to a stick (in either still) are used, outside the footprint of the taken
  sticks and inside the valid mask. Pixels above ``candidate_displacement_mm`` are
  grouped into segments along sticks; a segment needs a minimum length, so noise
  speckles and the soft shading of the cloth are not proposed. This one linear step
  saturates near 2 mm and has no error estimate: it only proposes where to look.
  Stage 2 (``mikado.measure``, called from ``mikado.turn``) measures each candidate.
- **Pixel scale** from the sticks of the before-still with the known length
  (isolated sticks, and taken sticks with two clean ends), unless configured.

All lengths are in mm in the configuration and converted with the scale; pixel
floors are named.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from mikado.detect import Stick
from mikado.mat import MatConfig, MatModel, estimate_mat, mat_mask

logger = logging.getLogger(__name__)


@dataclass
class ChangeConfig:
    """Tunables of change detection (``change`` section; ``sticks`` and ``scale`` too)."""

    length_mm: float = 180.0
    width_mm: float = 3.0
    px_per_mm: float | None = None
    fallback_px_per_mm: float = 2.0
    # taken sticks
    open_px: int = 1
    sliver_width: float = 0.6
    net_angle_deg: float = 5.0
    net_band_mm: float = 30.0
    net_min_width: float = 0.6
    net_max_width: float = 1.6
    min_piece_mm: float = 8.0
    max_piece_width: float = 4.0
    join_angle_deg: float = 3.0
    join_offset_mm: float = 1.5
    taken_min_width: float = 0.6
    taken_max_width: float = 3.0
    taken_min_length: float = 0.3
    length_tolerance: float = 0.08
    clean_end_probe_mm: float = 3.0
    # scale from isolated sticks
    scale_min_aspect: float = 30.0
    scale_min_fill: float = 0.6
    scale_min_sticks: int = 1
    scale_width_range: tuple[float, float] = (0.6, 1.5)
    scale_length_slack: float = 1.5
    # movement
    smooth_px: float = 1.0
    min_gradient: float = 6.0
    edge_margin_mm: float = 1.0
    footprint_margin_mm: float = 1.5
    candidate_displacement_mm: float = 0.2
    unmeasured_unclear_mm: float = 1.04
    min_segment_mm: float = 8.0
    segment_join_px: int = 2
    mat: MatConfig = field(default_factory=MatConfig)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ChangeConfig":
        """Build from a judge.yaml dict; missing keys keep their defaults."""
        section = config.get("change", {}) or {}
        values: dict[str, Any] = {k: v for k, v in section.items() if k in cls.__dataclass_fields__ and k != "mat"}
        if "scale_width_range" in values:
            values["scale_width_range"] = tuple(float(v) for v in values["scale_width_range"])
        sticks = config.get("sticks", {}) or {}
        for key in ("length_mm", "width_mm"):
            if key in sticks:
                values[key] = sticks[key]
        scale = config.get("scale", {}) or {}
        if "px_per_mm" in scale:
            values["px_per_mm"] = scale["px_per_mm"]
        return cls(mat=MatConfig.from_config(config), **values)

    @property
    def mat_config(self) -> MatConfig:
        return self.mat


@dataclass
class TakenStick:
    """A stick that was there before and is gone after (before-still coordinates).

    Attributes:
        stick: The stick as a line (``Stick.from_line``); colour filled in later.
        length_px: Extent of the vanished pieces along the line.
        width_px: Mean width of the vanished region (area / covered length).
        pieces: Number of pieces collected on the line.
        clean_ends: Whether each end lies on the mat in the before-still.
        approximate: Found by net loss (a neighbour slid into its place): the line
            is the middle of the vanished region and the length the stick length.
    """

    stick: Stick
    length_px: float
    width_px: float
    pieces: int
    clean_ends: tuple[bool, bool]
    approximate: bool = False


@dataclass
class MovedSegment:
    """A stretch of stick edge whose normal flow is above the candidate threshold.

    Attributes:
        p1, p2: Ends of the segment (before-still coordinates, pixels).
        length_mm: Length of the segment.
        displacement_mm: Robust (median) displacement across the edge.
        max_displacement_mm: 90th percentile of the displacement in the segment.
        n_pixels: Number of pixels above the threshold in the segment.
    """

    p1: tuple[float, float]
    p2: tuple[float, float]
    length_mm: float
    displacement_mm: float
    max_displacement_mm: float
    n_pixels: int


@dataclass
class _Piece:
    centre: np.ndarray
    direction: np.ndarray
    lo: float
    hi: float
    area: int
    points: np.ndarray

    @property
    def length(self) -> float:
        return self.hi - self.lo

    @property
    def width(self) -> float:
        return self.area / max(self.length, 1.0)


@dataclass
class ChangeMasks:
    """Mat masks of both stills (computed once per turn)."""

    nonmat_before: np.ndarray
    nonmat_after: np.ndarray
    mat_before: MatModel
    valid: np.ndarray


def compute_masks(
    before_bgr: np.ndarray, aligned_after_bgr: np.ndarray, valid: np.ndarray, config: ChangeConfig
) -> ChangeMasks:
    """Not-mat masks of both stills, each with its own mat model, limited to ``valid``."""
    b = _u8(before_bgr)
    a = _u8(aligned_after_bgr)
    model_b = estimate_mat(b, config.mat_config)
    model_a = estimate_mat(a, config.mat_config)
    return ChangeMasks(~mat_mask(b, model_b) & valid, ~mat_mask(a, model_a) & valid, model_b, valid)


# ---------------------------------------------------------------------------
# taken sticks
# ---------------------------------------------------------------------------

def find_taken_sticks(
    before_bgr: np.ndarray,
    aligned_after_bgr: np.ndarray,
    valid: np.ndarray,
    px_per_mm: float,
    config: ChangeConfig | None = None,
    masks: ChangeMasks | None = None,
    length_slack: float = 0.0,
) -> list[TakenStick]:
    """Sticks that were there before and are gone after (see module docstring).

    ``length_slack`` allows candidates that much (fraction) longer than a stick:
    used for a first pass with an assumed scale, before the scale is measured.
    """
    cfg = config or ChangeConfig()
    masks = masks or compute_masks(before_bgr, aligned_after_bgr, valid, cfg)
    width = cfg.width_mm * px_per_mm
    nominal = cfg.length_mm * px_per_mm * (1.0 + length_slack)
    vanished = (masks.nonmat_before & ~masks.nonmat_after & masks.valid).astype(np.uint8)
    raw = vanished.copy()
    appeared_mask = (masks.nonmat_after & ~masks.nonmat_before & masks.valid).astype(np.uint8)
    # opening with a disc of ``sliver_width`` stick widths: speckles and the thin
    # slivers that a stick leaves when it shifts sideways disappear, a taken stick stays
    radius = max(cfg.open_px, int(round(cfg.sliver_width * width / 2.0)))
    if radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        vanished = cv2.morphologyEx(vanished, cv2.MORPH_OPEN, k)
        appeared_mask = cv2.morphologyEx(appeared_mask, cv2.MORPH_OPEN, k)
    appeared = [p for p in _pieces(appeared_mask) if p.length >= cfg.min_piece_mm * px_per_mm]
    pieces = [p for p in _pieces(vanished) if p.length >= cfg.min_piece_mm * px_per_mm
              and p.width <= cfg.max_piece_width * width]
    logger.debug("%d vanished pieces", len(pieces))
    out: list[TakenStick] = []
    used = [False] * len(pieces)
    order = sorted(range(len(pieces)), key=lambda i: -pieces[i].length)
    for i in order:
        if used[i]:
            continue
        group = [i]
        used[i] = True
        line = pieces[i]
        for j in order:
            if used[j]:
                continue
            if _on_line(line, pieces[j], cfg.join_angle_deg, cfg.join_offset_mm * px_per_mm):
                trial = _merge([pieces[k] for k in group + [j]])
                if trial.length <= nominal * (1.0 + cfg.length_tolerance):
                    group.append(j)
                    used[j] = True
                    line = trial
        merged = _merge([pieces[k] for k in group])
        covered = sum(pieces[k].length for k in group)
        mean_width = sum(pieces[k].area for k in group) / max(covered, 1.0)
        length = merged.length
        ok = (
            cfg.taken_min_width * width <= mean_width <= cfg.taken_max_width * width
            and length <= nominal * (1.0 + cfg.length_tolerance)
            and length >= cfg.taken_min_length * nominal
        )
        logger.debug("candidate: %d pieces, length %.1f px, width %.1f px -> %s", len(group), length, mean_width,
                     "taken" if ok else "rejected")
        too_big = length > nominal * (1.0 + cfg.length_tolerance) or mean_width > cfg.taken_max_width * width
        if not ok and too_big and length >= cfg.taken_min_length * nominal:
            net = _net_loss_stick(merged, sum(pieces[k].area for k in group), appeared, width,
                                  cfg.length_mm * px_per_mm, px_per_mm, cfg)
            if net is not None:
                out.append(net)
                continue
        if not ok:
            # the pieces of a rejected candidate may still belong to another line
            for k in group[1:]:
                used[k] = False
            continue
        lo, hi = _raw_extent(raw, merged, width, 2 * radius)
        length = hi - lo
        p1 = merged.centre + merged.direction * lo
        p2 = merged.centre + merged.direction * hi
        probe = cfg.clean_end_probe_mm * px_per_mm
        clean = (_end_on_mat(masks.nonmat_before, masks.valid, p1, -merged.direction, probe),
                 _end_on_mat(masks.nonmat_before, masks.valid, p2, merged.direction, probe))
        out.append(TakenStick(Stick.from_line(p1, p2, width), length, mean_width, len(group), clean))
    return out


def _pieces(mask: np.ndarray) -> list[_Piece]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: list[_Piece] = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 2:
            continue
        x, y, w, h = stats[k, :4]
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == k)
        pts = np.stack([xs + x, ys + y], axis=1).astype(np.float64)
        out.append(_fit_piece(pts))
    return out


def _fit_piece(pts: np.ndarray) -> _Piece:
    centre = pts.mean(axis=0)
    if len(pts) < 2:
        return _Piece(centre, np.array([1.0, 0.0]), -0.5, 0.5, len(pts), pts)
    cov = np.cov((pts - centre).T)
    vals, vecs = np.linalg.eigh(cov)
    direction = vecs[:, int(np.argmax(vals))]
    s = (pts - centre) @ direction
    # half a pixel at each end: pixel centres to pixel edges
    return _Piece(centre, direction, float(s.min()) - 0.5, float(s.max()) + 0.5, len(pts), pts)


def _net_loss_stick(
    region: _Piece, area: float, appeared: list[_Piece], width: float, nominal: float, px_per_mm: float,
    cfg: ChangeConfig,
) -> TakenStick | None:
    """One stick left a region that is too long or too wide for one stick, because a
    neighbour moved as well: subtract the stick area that appeared nearby on a
    parallel line (where the neighbour went). If the net loss is about one stick
    (``net_min_width`` .. ``net_max_width`` stick widths over the region), one
    stick was taken; its line is approximately the middle of the region."""
    if not appeared:
        return None
    normal = np.array([-region.direction[1], region.direction[0]])
    gained = 0.0
    for piece in appeared:
        cos = abs(float(region.direction @ piece.direction))
        if math.degrees(math.acos(min(1.0, cos))) > cfg.net_angle_deg:
            continue
        if abs(float((piece.centre - region.centre) @ normal)) > cfg.net_band_mm * px_per_mm:
            continue
        s = (piece.centre - region.centre) @ region.direction
        if not region.lo <= s <= region.hi:
            continue
        gained += piece.area
    if gained <= 0.0:
        return None
    net_width = (area - gained) / max(region.length, 1.0)
    logger.debug("net loss: region %.0f px long, %.0f px lost, %.0f px appeared nearby -> %.2f widths",
                 region.length, area, gained, net_width / width)
    if not cfg.net_min_width * width <= net_width <= cfg.net_max_width * width:
        return None
    half = min(region.length, nominal) / 2.0
    mid = (region.lo + region.hi) / 2.0
    p1 = region.centre + region.direction * (mid - half)
    p2 = region.centre + region.direction * (mid + half)
    return TakenStick(Stick.from_line(p1, p2, width), 2 * half, region.width, 1, (False, False), approximate=True)


def _raw_extent(raw: np.ndarray, line: _Piece, width: float, reach: float) -> tuple[float, float]:
    """Extent along ``line`` of the unopened mask pixels within one stick width of the
    line and at most ``reach`` beyond the opened ends (the opening rounds the ends off)."""
    h, w = raw.shape
    ends = [line.centre + line.direction * s for s in (line.lo - reach, line.hi + reach)]
    xs = [e[0] for e in ends]
    ys = [e[1] for e in ends]
    x0, x1 = max(0, int(min(xs) - width)), min(w, int(max(xs) + width) + 1)
    y0, y1 = max(0, int(min(ys) - width)), min(h, int(max(ys) + width) + 1)
    yy, xx = np.nonzero(raw[y0:y1, x0:x1])
    if len(xx) == 0:
        return line.lo, line.hi
    pts = np.stack([xx + x0, yy + y0], axis=1).astype(np.float64) - line.centre
    s = pts @ line.direction
    t = np.abs(pts @ np.array([-line.direction[1], line.direction[0]]))
    keep = (t <= width) & (s >= line.lo - reach) & (s <= line.hi + reach)
    if not keep.any():
        return line.lo, line.hi
    return min(line.lo, float(s[keep].min()) - 0.5), max(line.hi, float(s[keep].max()) + 0.5)


def _merge(pieces: list[_Piece]) -> _Piece:
    return _fit_piece(np.concatenate([p.points for p in pieces]))


def _on_line(line: _Piece, piece: _Piece, max_angle_deg: float, max_offset: float) -> bool:
    """True when ``piece`` is parallel to ``line`` and both its ends lie close to it."""
    cos = abs(float(line.direction @ piece.direction))
    if piece.length > 4 * max_offset and math.degrees(math.acos(min(1.0, cos))) > max_angle_deg:
        return False
    normal = np.array([-line.direction[1], line.direction[0]])
    for s in (piece.lo, piece.hi):
        end = piece.centre + piece.direction * s
        if abs(float((end - line.centre) @ normal)) > max_offset:
            return False
    return True


def _end_on_mat(nonmat: np.ndarray, valid: np.ndarray, end: np.ndarray, outward: np.ndarray, probe: float) -> bool:
    """True when the before-still is valid mat just beyond a stick end (up to ``probe``
    pixels out); an end at the border of the valid area is not clean."""
    h, w = nonmat.shape
    for f in np.linspace(0.5, 1.0, 3):
        p = end + outward * probe * f
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < w and 0 <= y < h) or not valid[y, x] or nonmat[y, x]:
            return False
    return True


# ---------------------------------------------------------------------------
# pixel scale
# ---------------------------------------------------------------------------

def isolated_sticks(
    nonmat: np.ndarray, valid: np.ndarray, config: ChangeConfig | None = None
) -> list[tuple[float, float]]:
    """``(length_px, mean_width_px)`` of single sticks lying alone on the mat.

    A component of the not-mat mask is a single stick when it is long and thin
    (length / mean width at least ``scale_min_aspect``), fills its rotated box
    well (``scale_min_fill``: straight, no branches) and does not touch the
    border of the valid area (a cut stick is too short).
    """
    cfg = config or ChangeConfig()
    mask = nonmat.astype(np.uint8)
    near_invalid = cv2.dilate((~valid).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: list[tuple[float, float]] = []
    for k in range(1, n):
        x, y, bw, bh = stats[k, :4]
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < 2:
            continue
        ys, xs = np.nonzero(labels[y:y + bh, x:x + bw] == k)
        if near_invalid[ys + y, xs + x].any():
            continue
        pts = np.stack([xs + x, ys + y], axis=1).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_side, short_side = max(rw, rh) + 1.0, min(rw, rh) + 1.0
        mean_width = area / long_side
        if long_side / max(mean_width, 1e-6) < cfg.scale_min_aspect:
            continue
        if area / (long_side * short_side) < cfg.scale_min_fill:
            continue
        out.append((_fit_piece(pts.astype(np.float64)).length, mean_width))
    return out


def estimate_scale(
    masks: ChangeMasks,
    config: ChangeConfig | None = None,
    taken: list[TakenStick] | None = None,
) -> tuple[float | None, str, int]:
    """Pixel scale from the known stick length: ``(px_per_mm or None, source, n_sticks)``.

    Candidates: isolated sticks of the before- and the after-still and taken
    sticks with two clean ends. A candidate must be as wide as a stick of its
    own length would be (``scale_width_range`` times the width implied by
    ``length_px / length_mm``): a vanished region made of a taken stick and the
    sliver of a neighbour, or two sticks touching end to end, fails this test.
    The scale is the median over the candidates.
    """
    cfg = config or ChangeConfig()
    candidates = [(L, w, "isolated") for L, w in isolated_sticks(masks.nonmat_before, masks.valid, cfg)]
    candidates += [(L, w, "isolated after") for L, w in isolated_sticks(masks.nonmat_after, masks.valid, cfg)]
    candidates += [(t.length_px, t.width_px, "taken") for t in taken or [] if all(t.clean_ends)]
    lo, hi = cfg.scale_width_range
    keep = []
    for length, width, source in candidates:
        implied = cfg.width_mm * length / cfg.length_mm
        if lo <= width / implied <= hi:
            keep.append((length, source))
    if len(keep) < cfg.scale_min_sticks:
        return None, "none", 0
    scale = float(np.median([L for L, _ in keep])) / cfg.length_mm
    return scale, "+".join(sorted({src for _, src in keep})), len(keep)


# ---------------------------------------------------------------------------
# movement
# ---------------------------------------------------------------------------

@dataclass
class DisplacementMap:
    """Per-pixel displacement reading (mm) and the pixels where it is defined."""

    displacement_mm: np.ndarray
    usable: np.ndarray


def displacement_map(
    before_bgr: np.ndarray,
    aligned_after_bgr: np.ndarray,
    masks: ChangeMasks,
    px_per_mm: float,
    taken: list[TakenStick],
    config: ChangeConfig | None = None,
) -> DisplacementMap:
    """Normal-flow displacement ``|after - before| / |gradient|`` in mm on stick edges.

    Both stills are smoothed a little (``smooth_px``): this widens the edge
    profile and with it the range of displacements the linear estimate follows.
    The gradient is that of the mean of both stills (symmetric estimate).
    Pixels used: near a stick in either still (``edge_margin_mm``), gradient at
    least ``min_gradient`` grey levels per pixel, inside the valid mask, and
    outside the footprint of the taken sticks widened by ``footprint_margin_mm``.
    A taken stick seen shorter than a stick continued under other sticks: its
    footprint is extended along its line to the full length at the ends that
    are not clean (the other sticks there change where it used to lie on them).
    """
    cfg = config or ChangeConfig()
    gb = cv2.cvtColor(np.asarray(before_bgr, np.float32), cv2.COLOR_BGR2GRAY)
    ga = cv2.cvtColor(np.asarray(aligned_after_bgr, np.float32), cv2.COLOR_BGR2GRAY)
    if cfg.smooth_px > 0:
        gb = cv2.GaussianBlur(gb, (0, 0), cfg.smooth_px)
        ga = cv2.GaussianBlur(ga, (0, 0), cfg.smooth_px)
    mean = (gb + ga) / 2.0
    gx = cv2.Sobel(mean, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    gy = cv2.Sobel(mean, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    grad = cv2.magnitude(gx, gy)
    disp_px = np.abs(ga - gb) / np.maximum(grad, 1e-3)

    sticks = (masks.nonmat_before | masks.nonmat_after).astype(np.uint8)
    r = max(1, int(round(cfg.edge_margin_mm * px_per_mm)))
    sticks = cv2.dilate(sticks, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    footprint = taken_footprint(gb.shape, taken, px_per_mm, cfg)
    usable = sticks & masks.valid & (grad >= cfg.min_gradient) & ~footprint
    return DisplacementMap((disp_px / px_per_mm).astype(np.float32), usable)


def taken_footprint(
    shape: tuple[int, ...], taken: list[TakenStick], px_per_mm: float, config: ChangeConfig | None = None
) -> np.ndarray:
    """Boolean mask of where the taken sticks lay, widened by ``footprint_margin_mm``
    (round caps: the ends shift along the axis too). A taken stick seen shorter than a
    stick is extended along its line at the ends that are not clean."""
    cfg = config or ChangeConfig()
    footprint = np.zeros(shape[:2], np.uint8)
    margin = cfg.footprint_margin_mm * px_per_mm
    nominal = cfg.length_mm * px_per_mm
    for t in taken:
        p1, p2 = _extended_ends(t, nominal)
        thickness = max(1, int(round(t.width_px + 2 * margin)))
        cv2.line(footprint, _pt(p1), _pt(p2), 1, thickness=thickness)
        for p in (p1, p2):
            cv2.circle(footprint, _pt(p), int(round(thickness / 2 + margin)), 1, -1)
    return footprint > 0


def group_segments(
    dmap: DisplacementMap, threshold_mm: float, px_per_mm: float, config: ChangeConfig | None = None
) -> list[MovedSegment]:
    """Group usable pixels with a reading above ``threshold_mm`` into segments along
    sticks; keep segments at least ``min_segment_mm`` long."""
    cfg = config or ChangeConfig()
    moving = (dmap.usable & (dmap.displacement_mm > threshold_mm)).astype(np.uint8)
    if cfg.segment_join_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.segment_join_px + 1,) * 2)
        joined = cv2.morphologyEx(moving, cv2.MORPH_CLOSE, k)
    else:
        joined = moving
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    out: list[MovedSegment] = []
    min_len = cfg.min_segment_mm * px_per_mm
    for k in range(1, n):
        x, y, w, h = stats[k, :4]
        if max(w, h) < min_len / math.sqrt(2.0):
            continue
        sub = (labels[y:y + h, x:x + w] == k) & (moving[y:y + h, x:x + w] > 0)
        ys, xs = np.nonzero(sub)
        if len(xs) < 2:
            continue
        piece = _fit_piece(np.stack([xs + x, ys + y], axis=1).astype(np.float64))
        if piece.length < min_len:
            continue
        values = dmap.displacement_mm[y:y + h, x:x + w][sub]
        p1 = piece.centre + piece.direction * piece.lo
        p2 = piece.centre + piece.direction * piece.hi
        out.append(MovedSegment(
            p1=(float(p1[0]), float(p1[1])), p2=(float(p2[0]), float(p2[1])),
            length_mm=piece.length / px_per_mm,
            displacement_mm=float(np.median(values)),
            max_displacement_mm=float(np.percentile(values, 90)),
            n_pixels=int(len(values)),
        ))
    out.sort(key=lambda s: -s.displacement_mm)
    return out


def movement_candidates(
    before_bgr: np.ndarray,
    aligned_after_bgr: np.ndarray,
    masks: ChangeMasks,
    px_per_mm: float,
    taken: list[TakenStick],
    config: ChangeConfig | None = None,
) -> list[MovedSegment]:
    """Stage 1: segments of the remaining sticks whose normal flow is above
    ``candidate_displacement_mm`` (proposals for ``mikado.measure``)."""
    cfg = config or ChangeConfig()
    dmap = displacement_map(before_bgr, aligned_after_bgr, masks, px_per_mm, taken, cfg)
    return group_segments(dmap, cfg.candidate_displacement_mm, px_per_mm, cfg)


def largest_reading(dmap: DisplacementMap, px_per_mm: float, config: ChangeConfig | None = None,
                    resolution_mm: float = 0.005) -> float:
    """The largest stage-1 reading (mm) that still forms a segment of the minimum
    length: the smallest threshold at which ``group_segments`` reports nothing
    (bisection). Reported for comparison with the first version of the judge."""
    cfg = config or ChangeConfig()
    values = dmap.displacement_mm[dmap.usable]
    if values.size == 0:
        return 0.0
    lo, hi = 0.0, float(values.max())
    if not group_segments(dmap, lo, px_per_mm, cfg):
        return 0.0
    while hi - lo > resolution_mm:
        mid = (lo + hi) / 2.0
        if group_segments(dmap, mid, px_per_mm, cfg):
            lo = mid
        else:
            hi = mid
    return hi


def _extended_ends(t: TakenStick, nominal: float) -> tuple[np.ndarray, np.ndarray]:
    """Ends of the footprint: the seen ends, extended by the missing length at every
    end that is not clean (both ends when neither is clean)."""
    p1, p2 = (np.asarray(p, np.float64) for p in t.stick.endpoints)
    missing = max(0.0, nominal - float(np.linalg.norm(p2 - p1)))
    if missing <= 0.0:
        return p1, p2
    u = (p2 - p1) / max(float(np.linalg.norm(p2 - p1)), 1e-9)
    if not t.clean_ends[0]:
        p1 = p1 - u * missing
    if not t.clean_ends[1]:
        p2 = p2 + u * missing
    return p1, p2


def _pt(p: np.ndarray) -> tuple[int, int]:
    return int(round(float(p[0]))), int(round(float(p[1])))


def _u8(image: np.ndarray) -> np.ndarray:
    return image if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)
