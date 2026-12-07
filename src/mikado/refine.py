"""Measure stick geometry from the pixels, starting from detector proposals.

The detector only proposes where a stick is. Its boxes are a few percent too
short and slightly rotated, and the same stick can be proposed twice. For every
proposal the refiner

1. snaps the line sideways onto the stick (centres of the non-mat run across
   the line at many stations, robust line fit),
2. finds both ends by walking along the snapped line until it leaves the stick
   onto the mat (ends that cannot be seen are placed with the known length),
3. drops proposals whose line is mostly mat,
4. removes duplicates (nearly the same line),
5. estimates the pixel scale from the refined lengths when it is not configured.

All lengths are configured in millimetres and converted with the scale.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

from mikado.detect import Stick
from mikado.mat import MatConfig, MatModel, estimate_mat, mat_distance

logger = logging.getLogger(__name__)

# Sampling resolution along and across lines, in pixels. Half a pixel keeps
# sub-pixel edge interpolation meaningful without oversampling.
SAMPLE_STEP_PX = 0.5
# Mat distance values above this are "not mat" (mat_distance is normalised).
_MAT_LIMIT = 1.0
# Value used for samples outside the image (treated as border, not as mat).
_OUTSIDE = -1.0


@dataclass
class RefineConfig:
    """Parameters of the refiner (``sticks``, ``scale`` and ``refine`` sections)."""

    length_mm: float = 180.0
    width_mm: float = 3.0
    px_per_mm: float | None = None
    station_step_mm: float = 2.0
    search_halfwidth_mm: float = 4.0
    min_run_width: float = 0.5
    max_run_width: float = 1.5
    min_stations: int = 8
    max_bundle: int = 3
    bundle_tolerance: float = 0.25
    snap_iterations: int = 2
    end_probe_offset: float = 0.2
    max_gap_mm: float = 2.0
    length_tolerance: float = 0.08
    guess_length_tolerance: float = 0.5
    scale_guess_percentile: float = 75.0
    max_snap_mm: float = 1.5
    max_snap_deg: float = 3.0
    end_match_mm: float = 40.0
    end_check_step_mm: float = 0.5
    clean_end_mm: float = 1.5
    max_lone_width: float = 1.3
    max_lone_offset: float = 0.25
    min_foreign_offset: float = 0.5
    min_coverage: float = 0.75
    duplicate_offset_mm: float = 1.0
    duplicate_angle_deg: float = 2.0
    duplicate_overlap: float = 0.5
    rescale_tolerance: float = 0.02
    min_scale_sticks: int = 1
    mat: MatConfig = field(default_factory=MatConfig)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "RefineConfig":
        """Build from a judge.yaml dict; missing keys keep their defaults."""
        sticks = config.get("sticks", {}) or {}
        scale = config.get("scale", {}) or {}
        refine = config.get("refine", {}) or {}
        values: dict[str, Any] = {k: v for k, v in refine.items() if k in cls.__dataclass_fields__}
        for key in ("length_mm", "width_mm"):
            if key in sticks:
                values[key] = sticks[key]
        if "px_per_mm" in scale:
            values["px_per_mm"] = scale["px_per_mm"]
        return cls(mat=MatConfig.from_config(config), **values)


@dataclass
class RefineResult:
    """Refined sticks of one frame, the scale used and the mat model."""

    sticks: list[Stick]
    px_per_mm: float
    mat: MatModel


@dataclass
class _Line:
    """Working representation of a stick line: start point, unit direction, length."""

    origin: np.ndarray
    direction: np.ndarray
    length: float

    @classmethod
    def through(cls, p1: np.ndarray, p2: np.ndarray) -> "_Line":
        v = np.asarray(p2, np.float64) - np.asarray(p1, np.float64)
        length = float(np.linalg.norm(v))
        return cls(np.asarray(p1, np.float64), v / max(length, 1e-9), length)

    @property
    def normal(self) -> np.ndarray:
        return np.array([-self.direction[1], self.direction[0]])

    def point(self, s: float) -> np.ndarray:
        return self.origin + self.direction * s


@dataclass
class _End:
    """One end of a stick: ``inner`` = last position seen as this stick alone,
    ``outer`` = where the non-mat area ends; ``sign`` = walking direction."""

    sign: float
    inner: float
    outer: float
    state: str
    clean: bool


@dataclass
class _Refined:
    stick: Stick
    both_ends_on_mat: bool


class StickRefiner:
    """Refines detector proposals against the pixels of the frame."""

    def __init__(self, config: RefineConfig | None = None) -> None:
        self.config = config or RefineConfig()

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "StickRefiner":
        """Create a refiner from a judge.yaml dict."""
        return cls(RefineConfig.from_config(config))

    # ------------------------------------------------------------------ API

    def refine(self, image_bgr: np.ndarray, sticks: list[Stick]) -> RefineResult:
        """Refine all proposals of one frame.

        When ``px_per_mm`` is not configured the scale is first guessed from a
        high percentile of the proposal lengths (proposals are too short or cut
        by occlusion, rarely too long), and this first pass allows sticks to be
        ``guess_length_tolerance`` longer than the guess.
        The scale is then measured as the median refined length of sticks whose
        two ends were both found on the mat, and the frame is refined again with
        the measured scale and the normal length tolerance.
        """
        cfg = self.config
        mat = estimate_mat(image_bgr, cfg.mat)
        distance = mat_distance(image_bgr, mat)
        proposals = [s for s in sticks if s.length >= 1.0]

        if cfg.px_per_mm:
            scale = float(cfg.px_per_mm)
            refined = self._refine_all(distance, mat, proposals, scale, cfg.length_tolerance)
            return RefineResult(self._deduplicate([r.stick for r in refined], scale), scale, mat)

        if not proposals:
            return RefineResult([], float("nan"), mat)
        guess = float(np.percentile([s.length for s in proposals], cfg.scale_guess_percentile)) / cfg.length_mm
        measured = self._measure_scale(
            self._refine_all(distance, mat, proposals, guess, cfg.guess_length_tolerance)
        )
        scale = measured if measured is not None else guess
        logger.debug("Scale guess %.3f px/mm, measured %s px/mm", guess, measured)
        refined = self._refine_all(distance, mat, proposals, scale, cfg.length_tolerance)
        final = self._measure_scale(refined)
        if final is not None and abs(final / scale - 1.0) > cfg.rescale_tolerance:
            scale = final
            refined = self._refine_all(distance, mat, proposals, scale, cfg.length_tolerance)
        return RefineResult(self._deduplicate([r.stick for r in refined], scale), scale, mat)

    # ------------------------------------------------------------ per frame

    def _refine_all(
        self, distance: np.ndarray, mat: MatModel, proposals: list[Stick], scale: float, tolerance: float
    ) -> list[_Refined]:
        out: list[_Refined] = []
        for stick in proposals:
            result = self._refine_one(distance, mat, stick, scale, tolerance)
            if result is not None:
                out.append(result)
        return out

    def _measure_scale(self, refined: list[_Refined]) -> float | None:
        lengths = [r.stick.length for r in refined if r.both_ends_on_mat]
        if len(lengths) < self.config.min_scale_sticks:
            return None
        return float(np.median(lengths)) / self.config.length_mm

    # ------------------------------------------------------------ per stick

    def _refine_one(
        self, distance: np.ndarray, mat: MatModel, stick: Stick, scale: float, tolerance: float
    ) -> _Refined | None:
        cfg = self.config
        p1, p2 = stick.endpoints
        line = _Line.through(p1, p2)
        stations: np.ndarray = np.empty(0)
        for _ in range(cfg.snap_iterations):
            snapped, stations = self._snap(distance, line, scale)
            if snapped is None:
                break
            line = snapped

        anchor = float(np.median(stations)) if len(stations) else line.length / 2.0
        ends = self._find_ends(distance, mat, line, anchor, scale, tolerance)
        if ends is None:
            return None
        lo, hi, hidden, cut, on_mat = ends
        coverage = self._coverage(distance, line, lo, hi)
        if coverage < cfg.min_coverage:
            logger.debug("Dropping proposal %s: line coverage %.2f", stick, coverage)
            return None
        new = Stick.from_line(
            line.point(lo), line.point(hi), cfg.width_mm * scale,
            class_id=stick.class_id, confidence=stick.confidence, class_name=stick.class_name,
        )
        new = replace(new, colour_confidence=stick.colour_confidence, hidden_ends=hidden, cut_by_border=cut)
        return _Refined(new, on_mat)

    def _snap(self, distance: np.ndarray, line: _Line, scale: float) -> tuple[_Line | None, np.ndarray]:
        """Move the line sideways onto the stick; returns (line or None, usable stations).

        A fit that moves the middle of the line by more than ``max_snap_mm`` or
        turns it by more than ``max_snap_deg`` is rejected: proposals are rarely
        that far off, so the fit has latched onto a neighbour.
        """
        cfg = self.config
        step = max(cfg.station_step_mm * scale, SAMPLE_STEP_PX)
        stations = np.arange(0.0, line.length + 1e-9, step)
        half = cfg.search_halfwidth_mm * scale
        offsets = np.arange(-half, half + 1e-9, SAMPLE_STEP_PX)
        grid = _sample_grid(distance, line, stations, offsets)          # (len(offsets), len(stations))
        width = cfg.width_mm * scale
        centres = np.full(len(stations), np.nan)
        for j in range(len(stations)):
            run = _nearest_run(grid[:, j], offsets)
            if run is None:
                continue
            centres[j] = self._station_centre(run, width)
        ok = ~np.isnan(centres)
        if ok.sum() < cfg.min_stations:
            return None, stations[ok]
        intercept, slope = _robust_line_fit(stations[ok], centres[ok])
        shift = abs(intercept + slope * line.length / 2.0)
        if shift > cfg.max_snap_mm * scale or math.degrees(abs(math.atan(slope))) > cfg.max_snap_deg:
            return None, stations[ok]
        n = line.normal
        start = line.origin + n * intercept
        end = line.point(line.length) + n * (intercept + slope * line.length)
        return _Line.through(start, end), stations[ok]

    def _station_centre(self, run: tuple[float, float], width: float) -> float:
        """Centre of this stick in one cross-section run, or NaN when unusable.

        A run of about one stick width is the stick. A run of ``k`` touching
        parallel sticks (``k * width`` wide, up to ``max_bundle``) gives the
        candidates ``left + width / 2 + i * width``; the one nearest to the
        current line is used. Other widths (crossings) are skipped.
        """
        cfg = self.config
        left, right = run
        run_width = right - left
        if cfg.min_run_width * width <= run_width <= cfg.max_run_width * width:
            return (left + right) / 2.0
        k = int(round(run_width / width))
        if 2 <= k <= cfg.max_bundle and abs(run_width - k * width) <= cfg.bundle_tolerance * width:
            candidates = left + width / 2.0 + width * np.arange(k)
            return float(candidates[np.argmin(np.abs(candidates))])
        return float("nan")

    def _find_ends(
        self, distance: np.ndarray, mat: MatModel, line: _Line, anchor: float, scale: float, tolerance: float
    ) -> tuple[float, float, tuple[bool, bool], bool, bool] | None:
        """Find both ends of the stick on ``line``.

        Each end is an interval: from where the cross-section last looked like
        this stick alone (``inner``) to where the walk left the non-mat area
        (``outer``). The end is *clean* when the two are close (the tip lies on
        the mat). Otherwise the stick ran into another stick at that end and
        the end is placed inside the interval using the known stick length.

        Returns ``(s_lo, s_hi, hidden_ends, cut_by_border, both_ends_on_mat)``
        with positions along ``line`` (``s_lo`` is the end near ``line.origin``).
        """
        cfg = self.config
        nominal = cfg.length_mm * scale
        max_len = nominal * (1.0 + tolerance)
        lo, hi = (self._end(distance, mat, line, anchor, sign, max_len, scale) for sign in (-1.0, 1.0))
        cut = lo.state == "border" or hi.state == "border"
        if lo.clean and hi.clean:
            s_lo, s_hi, hidden = lo.outer, hi.outer, (False, False)
            if s_hi - s_lo > max_len:
                s_lo, s_hi, hidden = self._trust_one_end(lo, hi, line, nominal, scale)
        elif lo.clean or hi.clean:
            clean, other = (lo, hi) if lo.clean else (hi, lo)
            if clean.state == "border":
                placed = other.inner   # true length unknown: keep what is seen as this stick
            else:
                placed = clean.outer + other.sign * _hidden_length(clean, other, nominal)
            s_lo, s_hi = (clean.outer, placed) if lo.clean else (placed, clean.outer)
            hidden = (not lo.clean, not hi.clean)
        else:
            s_lo, s_hi = _split_slack(lo, hi, nominal, max_len)
            hidden = (True, True)
        if s_hi - s_lo < 1.0:
            return None
        on_mat = lo.clean and hi.clean and not hidden[0] and not hidden[1] and not cut
        return s_lo, s_hi, hidden, cut, on_mat

    def _trust_one_end(
        self, lo: "_End", hi: "_End", line: _Line, nominal: float, scale: float
    ) -> tuple[float, float, tuple[bool, bool]]:
        """Both ends look clean but the stick is too long (e.g. two sticks end to end):
        keep the end closer to where the proposal put it, place the other one
        with the known length."""
        lo_dev = abs(lo.outer - 0.0)
        hi_dev = abs(hi.outer - line.length)
        if min(lo_dev, hi_dev) > self.config.end_match_mm * scale:
            mid = (max(lo.outer, 0.0) + min(hi.outer, line.length)) / 2.0
            return mid - nominal / 2.0, mid + nominal / 2.0, (True, True)
        if lo_dev <= hi_dev:
            return lo.outer, lo.outer + nominal, (False, True)
        return hi.outer - nominal, hi.outer, (True, False)

    def _end(
        self, distance: np.ndarray, mat: MatModel, line: _Line, anchor: float, sign: float,
        max_len: float, scale: float,
    ) -> "_End":
        """Walk to one end and measure where the stick was last seen alone."""
        cfg = self.config
        outer, state = _walk(
            distance, mat, line, anchor, sign, max_len,
            cfg.max_gap_mm * scale, cfg.end_probe_offset * cfg.width_mm * scale,
        )
        inner = self._last_lone_position(distance, line, anchor, outer, scale)
        clean = state == "border" or (state == "mat" and abs(outer - inner) <= cfg.clean_end_mm * scale)
        return _End(sign=sign, inner=inner, outer=outer, state=state, clean=clean)

    def _last_lone_position(
        self, distance: np.ndarray, line: _Line, anchor: float, outer: float, scale: float
    ) -> float:
        """Outermost position between ``anchor`` and ``outer`` whose cross-section looks
        like this stick alone: a run ``min_run_width`` .. ``max_lone_width`` stick widths
        wide whose centre is within ``max_lone_offset`` stick widths of the line.
        (Narrower runs are noise, e.g. sheen speckles along the edge of a crossing
        stick, and must not make the end look clean.)

        The search stops at the first cross-section, walking outwards from the
        anchor, that shows a *different* single stick: a run of one stick width whose
        centre is more than ``min_foreign_offset`` widths off the line. That happens
        when the walk ran on into a neighbour that continues almost in line with
        this stick; the neighbour's own end must not count as this stick's end.
        """
        cfg = self.config
        width = cfg.width_mm * scale
        step = max(cfg.end_check_step_mm * scale, SAMPLE_STEP_PX)
        span = outer - anchor
        positions = anchor + np.sign(span) * np.arange(0.0, abs(span) + 1e-9, step)   # from anchor outwards
        if len(positions) == 0:
            return anchor
        half = cfg.search_halfwidth_mm * scale
        offsets = np.arange(-half, half + 1e-9, SAMPLE_STEP_PX)
        grid = _sample_grid(distance, line, positions, offsets)
        last_lone = anchor
        for j, pos in enumerate(positions):
            run = _nearest_run(grid[:, j], offsets)
            if run is None:
                continue
            left, right = run
            run_width = right - left
            if not cfg.min_run_width * width <= run_width <= cfg.max_lone_width * width:
                continue
            offset = abs(left + right) / 2.0
            if offset <= cfg.max_lone_offset * width:
                last_lone = float(pos)
            elif offset > cfg.min_foreign_offset * width:
                break
        return last_lone

    def _coverage(self, distance: np.ndarray, line: _Line, lo: float, hi: float) -> float:
        """Fraction of the line between ``lo`` and ``hi`` that is not mat (inside the image)."""
        s = np.arange(lo, hi + 1e-9, SAMPLE_STEP_PX)
        values = _sample_line(distance, line, s, 0.0)
        inside = values != _OUTSIDE
        if not inside.any():
            return 0.0
        return float((values[inside] > _MAT_LIMIT).mean())

    # ---------------------------------------------------------- duplicates

    def _deduplicate(self, sticks: list[Stick], scale: float) -> list[Stick]:
        """Keep one stick per physical stick: nearly identical lines are duplicates;
        the one with the higher confidence survives. Parallel touching sticks are
        one stick width apart and are kept."""
        cfg = self.config
        kept: list[Stick] = []
        for stick in sorted(sticks, key=lambda s: -s.confidence):
            if not any(
                _same_line(stick, other, cfg.duplicate_offset_mm * scale, cfg.duplicate_angle_deg, cfg.duplicate_overlap)
                for other in kept
            ):
                kept.append(stick)
        return kept


# ---------------------------------------------------------------------------
# sampling helpers
# ---------------------------------------------------------------------------

def _remap(distance: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear samples of the mat distance; outside the image gives ``_OUTSIDE``."""
    return cv2.remap(
        distance, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=_OUTSIDE,
    )


def _sample_grid(distance: np.ndarray, line: _Line, stations: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    s, t = np.meshgrid(stations, offsets, indexing="xy")
    u, n = line.direction, line.normal
    xs = line.origin[0] + s * u[0] + t * n[0]
    ys = line.origin[1] + s * u[1] + t * n[1]
    return _remap(distance, xs, ys)


def _sample_line(distance: np.ndarray, line: _Line, s: np.ndarray, offset: float) -> np.ndarray:
    pts = line.origin[None, :] + s[:, None] * line.direction[None, :] + offset * line.normal[None, :]
    return _remap(distance, pts[:, 0][None, :], pts[:, 1][None, :])[0]


def _crossing(v0: float, v1: float, x0: float, x1: float) -> float:
    """Position between x0 and x1 where the sampled distance crosses the mat limit."""
    if v1 == v0:
        return (x0 + x1) / 2.0
    f = (_MAT_LIMIT - v0) / (v1 - v0)
    return x0 + min(max(f, 0.0), 1.0) * (x1 - x0)


def _nearest_run(profile: np.ndarray, offsets: np.ndarray) -> tuple[float, float] | None:
    """Sub-pixel edges of the non-mat run nearest to offset 0, or None.

    Runs that touch the end of the search window (unknown width) or the image
    border are ignored.
    """
    if (profile == _OUTSIDE).any():
        return None
    nonmat = profile > _MAT_LIMIT
    if not nonmat.any():
        return None
    padded = np.concatenate([[False], nonmat, [False]])
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts, ends = changes[0::2], changes[1::2] - 1                     # inclusive indices
    best: tuple[float, float] | None = None
    best_dist = math.inf
    for i0, i1 in zip(starts, ends):
        if i0 == 0 or i1 == len(profile) - 1:
            continue
        left = _crossing(profile[i0 - 1], profile[i0], offsets[i0 - 1], offsets[i0])
        right = _crossing(profile[i1], profile[i1 + 1], offsets[i1], offsets[i1 + 1])
        dist = 0.0 if left <= 0.0 <= right else min(abs(left), abs(right))
        if dist < best_dist:
            best, best_dist = (left, right), dist
    return best


def _walk(
    distance: np.ndarray,
    mat: MatModel,
    line: _Line,
    anchor: float,
    sign: float,
    max_len: float,
    gap: float,
    probe: float,
) -> tuple[float, str]:
    """Walk from ``anchor`` along ``sign * direction`` until the stick ends.

    The stick continues while the line (or one of two probes ``probe`` pixels to
    either side) is not mat; mat stretches up to ``gap`` pixels are tolerated.
    Returns the end position and why the walk stopped: ``"mat"`` (end found),
    ``"border"`` (left the picture) or ``"open"`` (still on non-mat after
    ``max_len``).
    """
    steps = np.arange(0.0, max_len + 1e-9, SAMPLE_STEP_PX)
    s = anchor + sign * steps
    samples = np.stack([_sample_line(distance, line, s, off) for off in (-probe, 0.0, probe)])
    outside = (samples == _OUTSIDE).any(axis=0) | ~_inside_box(line, s, mat.content_box)
    value = samples.max(axis=0)
    gap_steps = max(1, int(round(gap / SAMPLE_STEP_PX)))
    last_on = 0
    for i in range(len(steps)):
        if outside[i]:
            return float(anchor + sign * steps[max(i - 1, 0)]), "border"
        if value[i] > _MAT_LIMIT:
            last_on = i
        elif i - last_on > gap_steps:
            j = last_on
            edge = _crossing(value[j], value[j + 1], steps[j], steps[j + 1])
            return float(anchor + sign * edge), "mat"
    return float(anchor + sign * steps[-1]), "open"


def _inside_box(line: _Line, s: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    pts = line.origin[None, :] + s[:, None] * line.direction[None, :]
    return (pts[:, 0] >= x0) & (pts[:, 0] <= x1 - 1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1 - 1)


def _hidden_length(clean: _End, other: _End, nominal: float) -> float:
    """Length of a stick with one clean end: the known length, but never beyond
    where the non-mat area ends. (Where the stick was last seen alone is not
    used: near touching neighbours that position can lie on the neighbour.)"""
    return min(nominal, abs(other.outer - clean.outer))


def _split_slack(lo: _End, hi: _End, nominal: float, max_len: float) -> tuple[float, float]:
    """Both ends ambiguous: choose positions inside both end intervals so that the
    length is as close to ``nominal`` as possible, sharing the extra length in
    proportion to the interval sizes."""
    slack_lo = abs(lo.inner - lo.outer)
    slack_hi = abs(hi.outer - hi.inner)
    shortest = hi.inner - lo.inner
    if shortest > max_len:  # the inner positions ran onto other sticks: centre the known length
        mid = (lo.inner + hi.inner) / 2.0
        return mid - nominal / 2.0, mid + nominal / 2.0
    extra = min(max(nominal - shortest, 0.0), slack_lo + slack_hi)
    f = extra / (slack_lo + slack_hi) if slack_lo + slack_hi > 0 else 0.0
    return lo.inner - f * slack_lo, hi.inner + f * slack_hi


def _robust_line_fit(s: np.ndarray, d: np.ndarray, iterations: int = 8) -> tuple[float, float]:
    """Huber-weighted least-squares fit ``d = a + b * s``; returns ``(a, b)``."""
    w = np.ones_like(d)
    coef = np.zeros(2)
    for _ in range(iterations):
        a = np.stack([np.ones_like(s), s], axis=1) * w[:, None]
        coef = np.linalg.lstsq(a, d * w, rcond=None)[0]
        r = d - (coef[0] + coef[1] * s)
        k = 1.5 * (1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6)
        w = np.sqrt(np.where(np.abs(r) <= k, 1.0, k / (np.abs(r) + 1e-12)))
    return float(coef[0]), float(coef[1])


def _same_line(a: Stick, b: Stick, max_offset: float, max_angle_deg: float, min_overlap: float) -> bool:
    """True when ``b`` lies on nearly the same line as ``a`` over a large common part."""
    a1, a2 = a.endpoints
    b1, b2 = b.endpoints
    la, lb = _Line.through(a1, a2), _Line.through(b1, b2)
    cos = abs(float(la.direction @ lb.direction))
    if math.degrees(math.acos(min(1.0, cos))) > max_angle_deg:
        return False
    u, n = la.direction, la.normal
    (t1, o1), (t2, o2) = sorted(((float((p - a1) @ u), float((p - a1) @ n)) for p in (b1, b2)))
    lo, hi = max(0.0, t1), min(la.length, t2)
    if hi - lo < min_overlap * min(la.length, lb.length):
        return False
    # mean sideways offset of b from a over the common part (a neighbour lying
    # next to a is a whole stick width away everywhere)
    offsets = [o1 + (t - t1) / max(t2 - t1, 1e-9) * (o2 - o1) for t in (lo, hi)]
    if offsets[0] * offsets[1] >= 0:
        mean_offset = abs(offsets[0] + offsets[1]) / 2.0
    else:  # the lines cross inside the common part
        mean_offset = (offsets[0] ** 2 + offsets[1] ** 2) / (2.0 * (abs(offsets[0]) + abs(offsets[1])))
    return mean_offset <= max_offset
