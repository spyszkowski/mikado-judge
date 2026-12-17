"""What changed between two aligned stills: the taken stick(s) and movement of the rest.

Inputs are the before-still and the after-still warped onto it
(``mikado.align.align_stills``), plus the mask of pixels valid in both.

- **Taken sticks** come from the region that is stick (not mat) before and mat
  after (``mikado.mat`` masks of both stills), *lost support*, always together with
  the region that is mat before and stick after, *gained support* (``find_changes``).
  A stick that crossed other sticks leaves a broken line there (the crossed sticks
  are still not mat after), so pieces that lie on one line are collected into one
  candidate. A candidate about one stick wide and not longer than a stick is a taken
  stick, unless gained support of the same length and direction lies nearby: then
  the stick moved (``FarMove``). Two sticks wide: two taken, or (with gained support)
  one taken and one moved. Thin slivers along a stick that merely shifted sideways
  are too narrow. A taken stick whose ends are not both found stays ``approximate``;
  where it may have continued is ``uncertain_footprint``, not a known footprint.
- **Movement candidates** (stage 1) of the remaining sticks come from the *normal
  flow*: at an edge the brightness difference between the stills divided by the
  edge gradient approximates the displacement across the edge for small movements. Only pixels on or
  next to a stick (in either still) are used, outside the footprint of the taken
  sticks and inside the valid mask. Pixels whose reading is above ``candidate_score``
  are grouped into segments along sticks; a segment needs a minimum length, so noise
  speckles and the soft shading of the cloth are not proposed. The reading is a
  *change score* (in the units of a one-step normal flow, mm), not a displacement: it
  saturates, it is not monotonic in the movement (a true 2 mm push can read 3.3), and it
  has no error estimate. It only proposes where to look; never print it as millimetres.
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
    single_max_width: float = 1.6
    pair_min_width: float = 1.8
    taken_max_width: float = 3.0
    far_min_overlap: float = 0.5
    far_length_ratio: float = 0.5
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
    candidate_score: float = 0.29
    unmeasured_unclear_score: float = 1.04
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
        ambiguous: Which stick was taken is not certain (net loss: the taken stick and
            the neighbour that slid into its place cannot be told apart by position).
    """

    stick: Stick
    length_px: float
    width_px: float
    pieces: int
    clean_ends: tuple[bool, bool]
    approximate: bool = False
    ambiguous: bool = False


@dataclass
class MovedSegment:
    """A stretch of stick edge whose normal-flow change score is above the candidate threshold.

    Attributes:
        p1, p2: Ends of the segment (before-still coordinates, pixels).
        length_mm: Length of the segment.
        score: Median change score of the segment (normal flow; not a displacement).
        max_score: 90th percentile of the change score in the segment.
        n_pixels: Number of pixels above the threshold in the segment.
    """

    p1: tuple[float, float]
    p2: tuple[float, float]
    length_mm: float
    score: float
    max_score: float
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

@dataclass
class FarMove:
    """A stick that moved by about a stick width or more: lost support ("stick before, mat
    after") and gained support ("mat before, stick after") of about the same length and
    direction nearby. Not a taken stick.

    Attributes:
        lost_p1, lost_p2: Centre line of the lost region (before-still coordinates).
        gained_p1, gained_p2: Centre line of the gained region.
        distance_mm: Distance between the two centre lines (for a push smaller than a stick
            width the regions are slivers on both sides and this is about one width; the
            precise measurement of ``mikado.measure`` reads the push itself).
        standard_error_mm: Standard error of that distance from the two line fits.
        length_mm: Length over which both regions overlap along the stick.
        ambiguous: The lost region is two sticks wide (a touching pair): which of the two
            moved is not known; ``alternatives_mm`` gives the distance for each.
        origins: Line of the stick in the before-still for each alternative.
    """

    lost_p1: tuple[float, float]
    lost_p2: tuple[float, float]
    gained_p1: tuple[float, float]
    gained_p2: tuple[float, float]
    distance_mm: float
    standard_error_mm: float
    length_mm: float
    ambiguous: bool = False
    alternatives_mm: tuple[float, ...] = ()
    origins: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)


@dataclass
class Changes:
    """What left its place: taken sticks and sticks that moved far."""

    taken: list[TakenStick]
    moved_far: list[FarMove]


def find_taken_sticks(
    before_bgr: np.ndarray,
    aligned_after_bgr: np.ndarray,
    valid: np.ndarray,
    px_per_mm: float,
    config: ChangeConfig | None = None,
    masks: ChangeMasks | None = None,
    length_slack: float = 0.0,
) -> list[TakenStick]:
    """Sticks that were there before and are gone after (``find_changes(...).taken``)."""
    return find_changes(before_bgr, aligned_after_bgr, valid, px_per_mm, config, masks, length_slack).taken


def find_changes(
    before_bgr: np.ndarray,
    aligned_after_bgr: np.ndarray,
    valid: np.ndarray,
    px_per_mm: float,
    config: ChangeConfig | None = None,
    masks: ChangeMasks | None = None,
    length_slack: float = 0.0,
) -> Changes:
    """Taken sticks and sticks that moved far (see module docstring).

    Lost support ("stick before, mat after") and gained support ("mat before, stick after")
    are used together, always:

    - a lost region about one stick wide (``taken_min_width`` .. ``single_max_width``) with
      a gained region of about the same length and direction nearby (``FarMove``) is a stick
      that moved; without one it is a taken stick;
    - a lost region about two sticks wide (``pair_min_width`` .. ``taken_max_width``) with
      gained support is one taken stick and one that moved (net loss; which is which is not
      known: ``ambiguous``); without gained support it is two taken sticks (a touching pair);
    - a lost region between one and two widths (``single_max_width`` .. ``pair_min_width``)
      is one taken stick, ``ambiguous`` (the verdict cannot be ok, and it is not two);
    - a region longer than a stick: net loss (a neighbour slid along into its place).

    ``length_slack`` allows candidates that much (fraction) longer than a stick: used for a
    first pass with an assumed scale, before the scale is measured.
    """
    cfg = config or ChangeConfig()
    masks = masks or compute_masks(before_bgr, aligned_after_bgr, valid, cfg)
    width = cfg.width_mm * px_per_mm
    nominal = cfg.length_mm * px_per_mm * (1.0 + length_slack)
    vanished = (masks.nonmat_before & ~masks.nonmat_after & masks.valid).astype(np.uint8)
    raw = vanished.copy()
    appeared_mask = (masks.nonmat_after & ~masks.nonmat_before & masks.valid).astype(np.uint8)
    # opening with a disc of ``sliver_width`` stick widths: speckles and the thin
    # slivers that a stick leaves when it shifts sideways a little disappear
    radius = max(cfg.open_px, int(round(cfg.sliver_width * width / 2.0)))
    if radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        vanished = cv2.morphologyEx(vanished, cv2.MORPH_OPEN, k)
    if cfg.open_px > 0:
        # gained support is only a partner of lost support: only speckles are removed, so the
        # sliver on the leading side of a stick pushed by less than a width is kept
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.open_px + 1,) * 2)
        appeared_mask = cv2.morphologyEx(appeared_mask, cv2.MORPH_OPEN, k)
    limit = nominal * (1.0 + cfg.length_tolerance)
    gained = [g for g in _line_groups([p for p in _pieces(appeared_mask) if p.length >= cfg.min_piece_mm * px_per_mm
                                       and p.width <= cfg.max_piece_width * width], limit, px_per_mm, cfg)]
    pieces = [p for p in _pieces(vanished) if p.length >= cfg.min_piece_mm * px_per_mm
              and p.width <= cfg.max_piece_width * width]
    logger.debug("%d vanished pieces, %d gained regions", len(pieces), len(gained))
    taken: list[TakenStick] = []
    far: list[FarMove] = []
    used_gained = [False] * len(gained)
    for group in _line_group_indices(pieces, limit, px_per_mm, cfg):
        merged = _merge([pieces[k] for k in group])
        covered = sum(pieces[k].length for k in group)
        area = sum(pieces[k].area for k in group)
        mean_width = area / max(covered, 1.0)
        length = merged.length
        long_enough = length >= cfg.taken_min_length * nominal
        too_long = length > limit
        partner = _gained_partner(merged, gained, used_gained, cfg, px_per_mm) if long_enough else None
        one_wide = cfg.taken_min_width * width <= mean_width <= cfg.single_max_width * width
        two_wide = cfg.pair_min_width * width <= mean_width <= cfg.taken_max_width * width
        # between one and two widths (e.g. one stick widened by the registration error or a
        # shadow): one taken stick, but ambiguous (a person should look), never two
        between = cfg.single_max_width * width < mean_width < cfg.pair_min_width * width
        logger.debug("lost region: %d pieces, length %.1f px, width %.2f stick widths, gained partner %s",
                     len(group), length, mean_width / width, partner is not None)
        if long_enough and not too_long and one_wide and partner is not None:
            used_gained[partner] = True
            far.append(_far_move(merged, gained[partner], [(merged.centre, merged.direction)], px_per_mm))
            continue
        if long_enough and not too_long and two_wide and partner is not None:
            used_gained[partner] = True
            normal = np.array([-merged.direction[1], merged.direction[0]])
            half = mean_width / 4.0
            origins = [(merged.centre + normal * half, merged.direction), (merged.centre - normal * half,
                                                                            merged.direction)]
            move = _far_move(merged, gained[partner], origins, px_per_mm)
            far.append(move)
            p1 = merged.centre + merged.direction * merged.lo
            p2 = merged.centre + merged.direction * merged.hi
            taken.append(TakenStick(Stick.from_line(p1, p2, width), length, mean_width / 2.0, len(group),
                                    (False, False), approximate=True, ambiguous=True))
            continue
        if too_long and long_enough:
            net = _net_loss_stick(merged, area, gained, width, cfg.length_mm * px_per_mm, px_per_mm, cfg)
            if net is not None:
                taken.append(net)
                continue
        if not long_enough or too_long or not (one_wide or two_wide or between):
            continue
        lo, hi = _raw_extent(raw, merged, width, 2 * radius)
        probe = cfg.clean_end_probe_mm * px_per_mm
        normal = np.array([-merged.direction[1], merged.direction[0]])
        offsets = [-mean_width / 4.0, mean_width / 4.0] if two_wide else [0.0]
        for off in offsets:
            centre = merged.centre + normal * off
            p1 = centre + merged.direction * lo
            p2 = centre + merged.direction * hi
            clean = (_end_on_mat(masks.nonmat_before, masks.valid, p1, -merged.direction, probe),
                     _end_on_mat(masks.nonmat_before, masks.valid, p2, merged.direction, probe))
            seen = hi - lo
            approximate = not all(clean) or seen < cfg.length_mm * px_per_mm * (1.0 - cfg.length_tolerance)
            taken.append(TakenStick(Stick.from_line(p1, p2, width), seen, mean_width / len(offsets), len(group),
                                    clean, approximate=approximate or between, ambiguous=between))
    return Changes(taken, far)


def _line_group_indices(pieces: list[_Piece], limit: float, px_per_mm: float, cfg: ChangeConfig) -> list[list[int]]:
    """Indices of pieces that lie on one line (longest first; a group never longer than ``limit``)."""
    out: list[list[int]] = []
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
                if trial.length <= limit:
                    group.append(j)
                    used[j] = True
                    line = trial
        out.append(group)
    return out


def _line_groups(pieces: list[_Piece], limit: float, px_per_mm: float, cfg: ChangeConfig) -> list[_Piece]:
    """Pieces on one line merged into one region each."""
    return [_merge([pieces[k] for k in g]) for g in _line_group_indices(pieces, limit, px_per_mm, cfg)]


def _gained_partner(lost: _Piece, gained: list[_Piece], used: list[bool], cfg: ChangeConfig,
                    px_per_mm: float) -> int | None:
    """Index of a gained region that matches ``lost``: parallel (``net_angle_deg``), within
    ``net_band_mm`` sideways, overlapping at least ``far_min_overlap`` of the shorter one
    along the stick and ``far_length_ratio`` .. 1 / that as long. The nearest one wins."""
    best: tuple[float, int] | None = None
    normal = np.array([-lost.direction[1], lost.direction[0]])
    for i, g in enumerate(gained):
        if used[i]:
            continue
        cos = abs(float(lost.direction @ g.direction))
        if math.degrees(math.acos(min(1.0, cos))) > cfg.net_angle_deg:
            continue
        offset = abs(float((g.centre - lost.centre) @ normal))
        if offset > cfg.net_band_mm * px_per_mm:
            continue
        ratio = g.length / max(lost.length, 1.0)
        if not cfg.far_length_ratio <= ratio <= 1.0 / cfg.far_length_ratio:
            continue
        s = (g.points - lost.centre) @ lost.direction
        overlap = min(lost.hi, float(s.max())) - max(lost.lo, float(s.min()))
        if overlap < cfg.far_min_overlap * min(lost.length, g.length):
            continue
        if best is None or offset < best[0]:
            best = (offset, i)
    return None if best is None else best[1]


def _far_move(lost: _Piece, gained: _Piece, origins: list[tuple[np.ndarray, np.ndarray]],
              px_per_mm: float) -> FarMove:
    """A ``FarMove`` from a lost and a gained region; ``origins`` are the possible lines of
    the stick in the before-still (one, or two for a touching pair)."""
    normal = np.array([-lost.direction[1], lost.direction[0]])

    def spread(piece: _Piece) -> float:
        t = (piece.points - piece.centre) @ np.array([-piece.direction[1], piece.direction[0]])
        return float(np.var(t)) / max(len(t), 1)

    se = math.sqrt(spread(lost) + spread(gained)) / px_per_mm
    s = (gained.points - lost.centre) @ lost.direction
    overlap = (min(lost.hi, float(s.max())) - max(lost.lo, float(s.min()))) / px_per_mm
    alternatives = tuple(abs(float((gained.centre - c) @ normal)) / px_per_mm for c, _ in origins)
    lines = []
    for c, d in origins:
        lines.append((tuple(float(v) for v in c + d * lost.lo), tuple(float(v) for v in c + d * lost.hi)))
    lp1, lp2 = lost.centre + lost.direction * lost.lo, lost.centre + lost.direction * lost.hi
    gp1, gp2 = gained.centre + gained.direction * gained.lo, gained.centre + gained.direction * gained.hi
    return FarMove(
        lost_p1=(float(lp1[0]), float(lp1[1])), lost_p2=(float(lp2[0]), float(lp2[1])),
        gained_p1=(float(gp1[0]), float(gp1[1])), gained_p2=(float(gp2[0]), float(gp2[1])),
        distance_mm=min(alternatives), standard_error_mm=se, length_mm=max(0.0, overlap),
        ambiguous=len(origins) > 1, alternatives_mm=alternatives, origins=lines,
    )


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
    return TakenStick(Stick.from_line(p1, p2, width), 2 * half, region.width, 1, (False, False), approximate=True,
                      ambiguous=True)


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
    """Per-pixel normal-flow change score (mm units, not a displacement) and the pixels
    where it is defined."""

    score: np.ndarray
    usable: np.ndarray


def displacement_map(
    before_bgr: np.ndarray,
    aligned_after_bgr: np.ndarray,
    masks: ChangeMasks,
    px_per_mm: float,
    taken: list[TakenStick],
    config: ChangeConfig | None = None,
    exclude: np.ndarray | None = None,
) -> DisplacementMap:
    """Normal-flow change score ``|after - before| / |gradient|`` (in mm units) on stick edges.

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
    if exclude is not None:
        usable &= ~exclude
    return DisplacementMap((disp_px / px_per_mm).astype(np.float32), usable)


def taken_footprint(
    shape: tuple[int, ...], taken: list[TakenStick], px_per_mm: float, config: ChangeConfig | None = None,
    uncertain: bool = True,
) -> np.ndarray:
    """Boolean mask of where the taken sticks lay, widened by ``footprint_margin_mm``
    (round caps: the ends shift along the axis too). With ``uncertain`` (default) it also
    contains ``uncertain_footprint``: where a taken stick seen shorter than a stick may
    have continued. Both are left out of the movement measurement."""
    cfg = config or ChangeConfig()
    footprint = np.zeros(shape[:2], np.uint8)
    margin = cfg.footprint_margin_mm * px_per_mm
    for t in taken:
        p1, p2 = (np.asarray(p, np.float64) for p in t.stick.endpoints)
        _band(footprint, p1, p2, t.width_px + 2 * margin, margin)
    out = footprint > 0
    if uncertain:
        out |= uncertain_footprint(shape, taken, px_per_mm, cfg)
    return out


def uncertain_footprint(
    shape: tuple[int, ...], taken: list[TakenStick], px_per_mm: float, config: ChangeConfig | None = None
) -> np.ndarray:
    """Where taken sticks seen shorter than a stick may have continued: beyond every end
    that is not clean, by the missing length (beyond both ends when neither is clean: the
    union of the possible footprints, not a known one)."""
    cfg = config or ChangeConfig()
    mask = np.zeros(shape[:2], np.uint8)
    margin = cfg.footprint_margin_mm * px_per_mm
    nominal = cfg.length_mm * px_per_mm
    for t in taken:
        p1, p2 = (np.asarray(p, np.float64) for p in t.stick.endpoints)
        e1, e2 = _extended_ends(t, nominal)
        for a, b in ((e1, p1), (p2, e2)):
            if float(np.linalg.norm(b - a)) > 0.5:
                _band(mask, a, b, t.width_px + 2 * margin, margin)
    return mask > 0


def far_footprint(
    shape: tuple[int, ...], moves: list[FarMove], px_per_mm: float, config: ChangeConfig | None = None
) -> np.ndarray:
    """Boolean mask around the lost and the gained line of every stick that moved far."""
    cfg = config or ChangeConfig()
    mask = np.zeros(shape[:2], np.uint8)
    margin = cfg.footprint_margin_mm * px_per_mm
    width = cfg.width_mm * px_per_mm
    for m in moves:
        lines = [(m.gained_p1, m.gained_p2)] + list(m.origins)
        for a, b in lines:
            _band(mask, np.asarray(a, np.float64), np.asarray(b, np.float64), width + 2 * margin, margin)
    return mask > 0


def _band(mask: np.ndarray, p1: np.ndarray, p2: np.ndarray, thickness: float, margin: float) -> None:
    t = max(1, int(round(thickness)))
    cv2.line(mask, _pt(p1), _pt(p2), 1, thickness=t)
    for p in (p1, p2):
        cv2.circle(mask, _pt(p), int(round(t / 2 + margin)), 1, -1)


def group_segments(
    dmap: DisplacementMap, threshold: float, px_per_mm: float, config: ChangeConfig | None = None
) -> list[MovedSegment]:
    """Group usable pixels with a change score above ``threshold`` into segments along
    sticks; keep segments at least ``min_segment_mm`` long."""
    cfg = config or ChangeConfig()
    moving = (dmap.usable & (dmap.score > threshold)).astype(np.uint8)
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
        values = dmap.score[y:y + h, x:x + w][sub]
        p1 = piece.centre + piece.direction * piece.lo
        p2 = piece.centre + piece.direction * piece.hi
        out.append(MovedSegment(
            p1=(float(p1[0]), float(p1[1])), p2=(float(p2[0]), float(p2[1])),
            length_mm=piece.length / px_per_mm,
            score=float(np.median(values)),
            max_score=float(np.percentile(values, 90)),
            n_pixels=int(len(values)),
        ))
    out.sort(key=lambda s: -s.score)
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
    ``candidate_score`` (proposals for ``mikado.measure``)."""
    cfg = config or ChangeConfig()
    dmap = displacement_map(before_bgr, aligned_after_bgr, masks, px_per_mm, taken, cfg)
    return group_segments(dmap, cfg.candidate_score, px_per_mm, cfg)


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
