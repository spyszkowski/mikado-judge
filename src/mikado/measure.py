"""Precise sideways movement of one stick stretch between two aligned stills.

Method (ported from ``docs/prototypes/edge_measurement_sim.py``, functions ``lk``,
``wls_line`` and ``measure``):

1. **Stations.** Along the stick, every ``station_step_mm`` a profile across the
   stick is sampled in the before-still. A station is used only when the
   before-profile is a stick edge pair (two opposite edges about one stick width
   apart, both steeper than ``min_edge_gradient`` and of similar strength), no other
   edge lies inside the profile window (no crossing stick), the brightness step to
   both sides is similar (no touching stick), and the window is not blocked (outside
   the valid area, footprint of a taken stick). The centre of the edge pair is
   tracked from station to station and followed with a gentle polynomial (sticks bow
   a little), so the profiles stay centred and never jump to a neighbour.
2. **Bounded search.** Per station the after-profile is searched over ``search_mm``
   (wider than a stick) for the best normalised profile correlation. The best must
   reach ``min_correlation`` and the best peak farther than half a stick width from it
   must be at least ``search_margin`` worse; when fewer than ``min_distinct_fraction``
   of the stations are distinct the stretch is not measured (a neighbour of the same
   wood could be taken for the stick). A robust line through these shifts is the start.
   This lets the measurement follow movements of several millimetres (a 4 mm push
   reads 4 mm, not the 2 mm of a Lucas-Kanade step from zero).
3. **Refine.** Gain/offset-normalised 1-D Lucas-Kanade per station, iterated: the
   after-profile is re-sampled at the current estimate of ``shift(s) = a + b*s``
   until the update is negligible; ``a, b`` come from a robust (Huber) weighted
   least-squares fit with the gradient energy of each station as weight.
4. **Consistency.** The same fit on each edge alone (half profiles) and in the
   reverse direction (after -> before) must agree with the result at both ends of the
   stretch within ``consistency_mm`` (or three combined standard errors); otherwise the
   stretch is not measured (a shadow, a neighbour or a deformed edge, not one rigid stick).
5. **Report.** The displacement is evaluated only inside the observed stretch: at
   its two ends, the larger one is reported (never extrapolated beyond it), with
   its standard error from the fit and the ratio ``score`` = displacement / standard
   error. The score is a *measurement score*, not a statistical significance or a
   probability: errors shared by all stations (registration, scale) are not in it.
   Neighbouring stations are not independent (interpolation, video compression
   blocks): the covariance is scaled by ``correlation_length_mm / station_step_mm``
   when that is above one. The residual scale has a floor from the noise of the
   stills (``noise_grey``, difference of two stills), so that a few stations that
   agree by chance do not give a vanishing standard error.

``find_stretch`` snaps a rough line (a stage-1 candidate) onto its stick and tracks
the stick in both directions while the before-still shows it, bridging crossings;
it returns the stretch with its clean stations. ``all_stretches`` finds every
measurable stretch of a still (seeded from its edges) and ``survey_coverage`` says
how much of the stick edges lies on them.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# station status codes of ``survey``; HIDDEN: no edge pair, but not mat (under another stick)
CLEAN, CROSSED, OFF, BLOCKED, HIDDEN = 0, 1, 2, 3, 4


@dataclass
class MeasureConfig:
    """Tunables of the stretch measurement (``measure`` section; ``sticks`` too)."""

    length_mm: float = 180.0
    width_mm: float = 3.0
    station_step_mm: float = 1.0
    sample_step_px: float = 0.5
    profile_margin_mm: float = 1.5
    foreign_guard_mm: float = 0.5
    centre_search_mm: float = 1.5
    find_search_mm: float = 4.0
    search_mm: float = 6.0
    min_correlation: float = 0.7
    search_margin: float = 0.1
    min_distinct_fraction: float = 0.5
    consistency_mm: float = 0.1
    min_edge_gradient: float = 6.0
    min_pair_width: float = 0.6
    max_pair_width: float = 1.5
    centre_degree: int = 2
    max_iterations: int = 12
    stop_px: float = 0.003
    huber_k: float = 1.5
    correlation_length_mm: float = 4.8
    noise_grey: float = 1.0
    min_stations: int = 5
    min_stretch_mm: float = 5.0
    max_gap_mm: float = 2.0
    max_bridge_mm: float = 15.0
    track_tolerance_mm: float = 0.5
    track_window_mm: float = 20.0
    track_chunk_mm: float = 8.0
    length_tolerance: float = 0.08
    foreign_gradient_ratio: float = 0.5
    min_step_balance: float = 0.5
    min_edge_balance: float = 0.4
    seed_coherence: float = 0.8
    seed_window_mm: float = 2.0
    seed_angle_deg: float = 15.0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MeasureConfig":
        """Read the ``measure`` section (and ``sticks``) of a judge.yaml dict."""
        section = config.get("measure", {}) or {}
        values: dict[str, Any] = {k: v for k, v in section.items() if k in cls.__dataclass_fields__}
        sticks = config.get("sticks", {}) or {}
        for key in ("length_mm", "width_mm"):
            if key in sticks:
                values[key] = sticks[key]
        return cls(**values)


@dataclass
class StretchMeasurement:
    """Sideways movement of one stick stretch (before-still coordinates).

    Attributes:
        p1, p2: Ends of the observed stretch (first and last used station), pixels.
        displacement_mm: Largest |shift| at the two ends of the stretch.
        standard_error_mm: Standard error of that value (nominal: from the fit, inflated for
            correlated stations; not a calibrated uncertainty).
        score: ``displacement_mm / standard_error_mm``, a measurement score (not a
            statistical significance: shared registration errors are not in it).
        end_shifts_mm: Signed shift (along the stick normal) at ``p1`` and ``p2``.
        n_stations: Stations used (clean, see module docstring).
        stretch_length_mm: Distance between the first and the last used station.
        observed_mm: Length actually observed: used stations times the station step.
        rotation_deg: Turn of the stretch implied by the fit (``atan(b)``).
        iterations: Lucas-Kanade iterations until convergence.
    """

    p1: tuple[float, float]
    p2: tuple[float, float]
    displacement_mm: float
    standard_error_mm: float
    score: float
    end_shifts_mm: tuple[float, float]
    n_stations: int
    stretch_length_mm: float
    rotation_deg: float = 0.0
    iterations: int = 0
    observed_mm: float = 0.0


@dataclass
class Survey:
    """Stations along a line: position, status code and centre offset (pixels)."""

    s: np.ndarray
    status: np.ndarray
    centre: np.ndarray
    strength: np.ndarray = field(default_factory=lambda: np.zeros(0))


@dataclass
class Stretch:
    """A stick stretch found around a candidate: a line and its stations."""

    origin: np.ndarray
    direction: np.ndarray
    survey: Survey

    @property
    def clean(self) -> np.ndarray:
        return self.survey.status == CLEAN

    def ends(self) -> tuple[np.ndarray, np.ndarray]:
        s = self.survey.s[self.clean]
        n = np.array([-self.direction[1], self.direction[0]])
        c = self.survey.centre[self.clean]
        return (self.origin + self.direction * s[0] + n * c[0], self.origin + self.direction * s[-1] + n * c[-1])


# ---------------------------------------------------------------------------
# profiles and stations
# ---------------------------------------------------------------------------

def to_grey(image: np.ndarray) -> np.ndarray:
    """float32 grey image (BGR input or already grey)."""
    img = np.asarray(image, np.float32)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _sample(image: np.ndarray, origin: np.ndarray, u: np.ndarray, s: np.ndarray, t: np.ndarray,
            interpolation: int = cv2.INTER_CUBIC) -> np.ndarray:
    """Samples at ``origin + s*u + t*n`` (``s``, ``t`` broadcastable 2-D arrays)."""
    n = np.array([-u[1], u[0]])
    s, t = np.broadcast_arrays(s, t)
    xs = (origin[0] + s * u[0] + t * n[0]).astype(np.float32)
    ys = (origin[1] + s * u[1] + t * n[1]).astype(np.float32)
    src = image if image.dtype in (np.float32, np.uint8) else image.astype(np.float32)
    return cv2.remap(src, xs, ys, interpolation, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _half_width(px_per_mm: float, cfg: MeasureConfig) -> float:
    return (cfg.width_mm / 2.0 + cfg.profile_margin_mm) * px_per_mm


def survey(
    before_grey: np.ndarray, origin: np.ndarray, u: np.ndarray, s_values: np.ndarray, px_per_mm: float,
    blocked: np.ndarray | None = None, config: MeasureConfig | None = None,
    centre_guess: np.ndarray | float = 0.0, centre_search_mm: float | None = None,
) -> Survey:
    """Classify the stations ``s_values`` along the line ``origin + s*u``.

    Per station: the strongest edge pair of a stick (within ``centre_search_mm`` of
    ``centre_guess``; opposite signs, ``min_pair_width`` .. ``max_pair_width`` stick
    widths apart, the weaker edge at least ``min_edge_balance`` of the stronger: a
    seam to a touching stick is much weaker than an edge to the mat); ``OFF`` when
    there is none, ``BLOCKED`` when the profile window touches ``blocked``,
    ``CROSSED`` when another edge (a local gradient peak of at least
    ``foreign_gradient_ratio`` of the pair) lies inside the window more than
    ``foreign_guard_mm`` outside the stick edges (a crossing stick), or when the
    brightness step from the stick to one side is below ``min_step_balance`` of the
    step to the other side (a touching stick of the same wood on that side), else
    ``CLEAN``. Edges, not the mat mask, decide: the mask also contains the shadows
    next to the sticks.
    """
    cfg = config or MeasureConfig()
    s_values = np.asarray(s_values, np.float64)
    n_st = len(s_values)
    status = np.full(n_st, OFF, np.int8)
    centre = np.zeros(n_st)
    strength = np.zeros(n_st)
    if n_st == 0:
        return Survey(s_values, status, centre, strength)
    width = cfg.width_mm * px_per_mm
    half = _half_width(px_per_mm, cfg)
    search = (cfg.centre_search_mm if centre_search_mm is None else centre_search_mm) * px_per_mm
    step = cfg.sample_step_px
    guess = np.broadcast_to(np.asarray(centre_guess, np.float64), (n_st,))
    reach = half + search
    t = np.arange(-reach, reach + 1e-9, step)
    tt = guess[:, None] + t[None, :]
    prof = _sample(before_grey, origin, u, s_values[:, None], tt)
    grad = np.gradient(prof, step, axis=1)
    block_prof = None if blocked is None else _sample(blocked.astype(np.uint8), origin, u, s_values[:, None], tt,
                                                      cv2.INTER_NEAREST) > 0
    guard = width / 2.0 + cfg.foreign_guard_mm * px_per_mm
    lo_w, hi_w = cfg.min_pair_width * width, cfg.max_pair_width * width
    for i in range(n_st):
        g = grad[i]
        ag = np.abs(g)
        peaks = np.nonzero((ag >= cfg.min_edge_gradient) & (ag >= np.roll(ag, 1)) & (ag >= np.roll(ag, -1)))[0]
        best = None
        for a_idx in range(len(peaks)):
            ia = peaks[a_idx]
            for ib in peaks[a_idx + 1:]:
                w = (ib - ia) * step
                if w > hi_w:
                    break
                if w < lo_w or np.sign(g[ia]) == np.sign(g[ib]):
                    continue
                c = (t[ia] + t[ib]) / 2.0
                if abs(c) > search:
                    continue
                score = min(ag[ia], ag[ib])
                if score < cfg.min_edge_balance * max(ag[ia], ag[ib]):
                    continue          # one side is a seam to a touching stick, not mat
                if best is None or score > best[0]:
                    best = (score, c, ia, ib)
        if best is None:
            continue
        score, c, ia, ib = best
        centre[i] = guess[i] + _subsample(t, ag, ia, ib)
        strength[i] = score
        rel = np.abs(t - c)
        window = rel <= half
        if block_prof is not None and block_prof[i][window].any():
            status[i] = BLOCKED
            continue
        outside = window[peaks] & (rel[peaks] > guard)
        foreign = bool((ag[peaks][outside] >= max(cfg.min_edge_gradient, cfg.foreign_gradient_ratio * score)).any())
        if not foreign:
            # a touching stick: hardly any brightness step from the stick to its side
            p = prof[i]
            inner = p[rel <= width / 4.0].mean()
            left = p[(t < c) & (rel > guard) & window]
            right = p[(t > c) & (rel > guard) & window]
            if len(left) and len(right):
                steps = (abs(inner - left.mean()), abs(inner - right.mean()))
                foreign = min(steps) < cfg.min_step_balance * max(steps)
        status[i] = CROSSED if foreign else CLEAN
    return Survey(s_values, status, centre, strength)


def _subsample(t: np.ndarray, ag: np.ndarray, ia: int, ib: int) -> float:
    """Centre of an edge pair with each edge located to a fraction of a sample (parabola)."""
    def peak(i: int) -> float:
        if 0 < i < len(ag) - 1:
            den = ag[i - 1] - 2 * ag[i] + ag[i + 1]
            if den < 0:
                return t[i] + 0.5 * (ag[i - 1] - ag[i + 1]) / den * (t[1] - t[0])
        return t[i]
    return (peak(ia) + peak(ib)) / 2.0


def _fit_centre(s: np.ndarray, c: np.ndarray, degree: int, k: float = 1.5) -> np.ndarray:
    """Robust polynomial coefficients (``np.polyval`` order) of the centre offsets."""
    degree = int(min(degree, max(0, len(s) // 6)))
    w = np.ones_like(c)
    coef = np.polyfit(s, c, degree)
    for _ in range(5):
        coef = np.polyfit(s, c, degree, w=np.sqrt(w))
        r = c - np.polyval(coef, s)
        sigma = 1.4826 * np.median(np.abs(r)) + 1e-3
        w = np.where(np.abs(r) <= k * sigma, 1.0, k * sigma / (np.abs(r) + 1e-12))
    return coef


# ---------------------------------------------------------------------------
# finding the stretch around a candidate
# ---------------------------------------------------------------------------

def find_stretch(
    before_grey: np.ndarray, p1: Any, p2: Any, px_per_mm: float, blocked: np.ndarray | None = None,
    config: MeasureConfig | None = None, extend: bool = True, nonmat: np.ndarray | None = None,
) -> Stretch | None:
    """The stick stretch around the rough line ``p1 - p2`` (e.g. a stage-1 candidate,
    which may lie on one edge of the stick or on the edge of where it went).

    The line is snapped onto the stick of the before-still (edge pairs within
    ``find_search_mm``; the majority offset wins), then, with ``extend``, the stick is
    *tracked* station by station in both directions: the centre of each station is
    predicted from the stations accepted over the last ``track_window_mm`` and a station
    whose edge pair lies more than ``track_tolerance_mm`` from it belongs to another
    stick. Crossed, blocked or hidden stations (no edge pair, but not mat in ``nonmat``:
    under another stick) are bridged up to ``max_bridge_mm``, mat (the stick ended) up to
    ``max_gap_mm``; never longer than a stick. Returns None when fewer than
    ``min_stations`` clean stations remain.
    """
    cfg = config or MeasureConfig()
    a, b = np.asarray(p1, np.float64), np.asarray(p2, np.float64)
    length = float(np.linalg.norm(b - a))
    if length < 1e-6:
        return None
    u = (b - a) / length
    origin = (a + b) / 2.0
    step = cfg.station_step_mm * px_per_mm
    s_core = np.arange(-length / 2.0, length / 2.0 + 1e-9, step)
    first = survey(before_grey, origin, u, s_core, px_per_mm, blocked, cfg, centre_search_mm=cfg.find_search_mm)
    found = first.status != OFF
    if found.sum() < 3:
        return None
    # the found centres may belong to two sticks (candidate between them): keep the majority
    cs = first.centre[found]
    keep = np.abs(cs - np.median(cs)) <= 0.5 * cfg.width_mm * px_per_mm
    ss, cs = first.s[found][keep], cs[keep]
    if len(ss) < 3:
        return None
    slope, intercept = np.polyfit(ss, cs, 1) if np.ptp(ss) > 0 else (0.0, float(cs.mean()))
    n = np.array([-u[1], u[0]])
    origin = origin + n * intercept
    u = u + n * slope
    u = u / np.linalg.norm(u)
    tol = cfg.track_tolerance_mm * px_per_mm
    core = survey(before_grey, origin, u, s_core, px_per_mm, blocked, cfg, centre_search_mm=cfg.track_tolerance_mm)
    core = _hide(core, before_grey, origin, u, nonmat, np.zeros(len(s_core)))
    if extend:
        sv = _track(before_grey, origin, u, core, px_per_mm, blocked, nonmat, cfg)
    else:
        sv = core
    clean = sv.status == CLEAN
    if clean.sum() < cfg.min_stations:
        return None
    # final check of the tracked centres against a gentle curve (sticks bow a little)
    coef = _fit_centre(sv.s[clean], sv.centre[clean], cfg.centre_degree)
    off = clean & (np.abs(sv.centre - np.polyval(coef, sv.s)) > tol)
    sv.status[off] = CROSSED
    if (sv.status == CLEAN).sum() < cfg.min_stations:
        return None
    return Stretch(origin, u, _trim(sv))


def _hide(sv: Survey, grey: np.ndarray, origin: np.ndarray, u: np.ndarray, nonmat: np.ndarray | None,
          guess: np.ndarray) -> Survey:
    """Stations without an edge pair whose predicted centre is not mat lie under another
    stick (``HIDDEN``): the stick goes on there."""
    if nonmat is None:
        return sv
    off = np.nonzero(sv.status == OFF)[0]
    if len(off):
        m = _sample(nonmat.astype(np.uint8), origin, u, sv.s[off][:, None], guess[off][:, None],
                    cv2.INTER_NEAREST)[:, 0] > 0
        sv.status[off[m]] = HIDDEN
    return sv


def _track(grey: np.ndarray, origin: np.ndarray, u: np.ndarray, core: Survey, px_per_mm: float,
           blocked: np.ndarray | None, nonmat: np.ndarray | None, cfg: MeasureConfig) -> Survey:
    """Follow the stick from the core stations outwards (see ``find_stretch``)."""
    step = cfg.station_step_mm * px_per_mm
    tol = cfg.track_tolerance_mm * px_per_mm
    window = max(3, int(round(cfg.track_window_mm / cfg.station_step_mm)))
    max_gap = max(1, int(round(cfg.max_gap_mm / cfg.station_step_mm)))
    max_bridge = max(1, int(round(cfg.max_bridge_mm / cfg.station_step_mm)))
    limit = cfg.length_mm * (1.0 + cfg.length_tolerance) * px_per_mm
    chunk = max(2, int(round(cfg.track_chunk_mm / cfg.station_step_mm)))
    s_list = list(core.s)
    status = list(core.status)
    centre = list(core.centre)
    clean_s = [s for s, st in zip(core.s, core.status) if st == CLEAN]
    if not clean_s:
        return core
    for direction in (-1, 1):
        acc_s = [s for s, st in zip(core.s, core.status) if st == CLEAN]
        acc_c = [c for c, st in zip(core.centre, core.status) if st == CLEAN]
        if direction < 0:
            acc_s, acc_c = acc_s[::-1], acc_c[::-1]
        s_edge = core.s[0] if direction < 0 else core.s[-1]
        gap = bridge = 0
        new_s, new_st, new_c = [], [], []
        done = False
        while not done:
            s_next = s_edge + direction * step * np.arange(1, chunk + 1)
            span_lo = min(min(s_list + new_s), s_next.min())
            span_hi = max(max(s_list + new_s), s_next.max())
            if span_hi - span_lo > limit:
                break
            ref_s = np.array(acc_s[-window:])
            ref_c = np.array(acc_c[-window:])
            if len(ref_s) >= 4 and np.ptp(ref_s) > 0:
                k, c0 = np.polyfit(ref_s, ref_c, 1)
                pred = k * s_next + c0
            else:
                pred = np.full(len(s_next), ref_c.mean())
            sv = survey(grey, origin, u, s_next, px_per_mm, blocked, cfg, centre_guess=pred,
                        centre_search_mm=cfg.centre_search_mm)
            sv = _hide(sv, grey, origin, u, nonmat, pred)
            for i in range(len(s_next)):
                st = int(sv.status[i])
                if st in (CLEAN, CROSSED, BLOCKED) and abs(sv.centre[i] - pred[i]) > tol:
                    st = HIDDEN          # the edges of another stick: ours may lie under it
                if st == CLEAN:
                    gap = bridge = 0
                    acc_s.append(float(s_next[i]))
                    acc_c.append(float(sv.centre[i]))
                elif st == OFF:
                    gap += 1
                else:
                    gap = 0
                    bridge += 1
                new_s.append(float(s_next[i]))
                new_st.append(st)
                new_c.append(float(sv.centre[i]) if st != OFF else float(pred[i]))
                if gap > max_gap or bridge > max_bridge:
                    done = True
                    break
            s_edge = s_next[-1]
        s_list += new_s
        status += new_st
        centre += new_c
    order = np.argsort(s_list)
    return Survey(np.asarray(s_list)[order], np.asarray(status, np.int8)[order], np.asarray(centre)[order],
                  np.zeros(len(order)))


def _trim(sv: Survey) -> Survey:
    """Drop leading and trailing stations that are not clean."""
    idx = np.nonzero(sv.status == CLEAN)[0]
    sel = slice(int(idx[0]), int(idx[-1]) + 1)
    return Survey(sv.s[sel], sv.status[sel], sv.centre[sel], sv.strength[sel])


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------

def lk(pb: np.ndarray, pa: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Shift per station (rows) from ``pa`` to ``pb`` with 1-D Lucas-Kanade after
    normalising gain and offset (exposure); returns ``(shift, gradient energy)``."""
    pb = pb - pb.mean(axis=1, keepdims=True)
    pa = pa - pa.mean(axis=1, keepdims=True)
    pa = pa * (np.sqrt((pb ** 2).sum(axis=1, keepdims=True)) / (np.sqrt((pa ** 2).sum(axis=1, keepdims=True)) + 1e-9))
    g = 0.5 * (np.gradient(pb, step, axis=1) + np.gradient(pa, step, axis=1))
    e = (g * g).sum(axis=1)
    return -(g * (pa - pb)).sum(axis=1) / (e + 1e-9), e


def wls_line(s: np.ndarray, d: np.ndarray, e: np.ndarray, k: float = 1.5,
             iterations: int = 8, min_sig2: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Robust (Huber) weighted least squares ``d = a + b*s`` with weights ``e``.
    Returns the coefficients and their covariance. The residual scale comes from the
    data (median of ``e * r**2``), but not below ``min_sig2``: with few stations the
    median can be near zero by chance."""
    hub = np.ones_like(d)
    a_mat = np.stack([np.ones_like(s), s], axis=1)
    normal = np.eye(2)
    coef = np.zeros(2)
    sig2 = 1e-12
    for _ in range(iterations):
        w = e * hub
        normal = a_mat.T @ (a_mat * w[:, None]) + 1e-12 * np.eye(2)
        coef = np.linalg.solve(normal, a_mat.T @ (w * d))
        r = d - a_mat @ coef
        sig2 = max(float(np.median(e * r * r)) / 0.4549, min_sig2) + 1e-12
        lim = k * math.sqrt(sig2) / np.sqrt(e + 1e-12)
        hub = np.where(np.abs(r) <= lim, 1.0, lim / (np.abs(r) + 1e-12))
    return coef, sig2 * np.linalg.inv(normal)


@dataclass
class _ShiftFit:
    a: float
    b: float
    cov: np.ndarray
    iterations: int


def _fit_shift(
    tmpl_img: np.ndarray, target_img: np.ndarray, origin: np.ndarray, u: np.ndarray, s: np.ndarray,
    c_tmpl: np.ndarray, c_target: np.ndarray, t: np.ndarray, cfg: MeasureConfig, start: tuple[float, float],
    columns: np.ndarray | None = None,
) -> _ShiftFit:
    """Lucas-Kanade of the target profiles (centred at ``c_target + a + b*s``) onto the
    template profiles (centred at ``c_tmpl``), from ``start = (a, b)``; ``columns``
    restricts the profile samples (one edge only)."""
    step = cfg.sample_step_px
    pb = _sample(tmpl_img, origin, u, s[:, None], c_tmpl[:, None] + t[None, :]).astype(np.float64)
    if columns is not None:
        pb = pb[:, columns]
    a, b = start
    cov = np.eye(2)
    it = 0
    for it in range(1, cfg.max_iterations + 1):
        pa = _sample(target_img, origin, u, s[:, None], (c_target + a + b * s)[:, None] + t[None, :]).astype(np.float64)
        if columns is not None:
            pa = pa[:, columns]
        d, e = lk(pb, pa, step)
        (da, db), cov = wls_line(s, d, e, cfg.huber_k, min_sig2=2.0 * cfg.noise_grey ** 2)
        a += da
        b += db
        if abs(da) < cfg.stop_px and abs(db) * max(np.abs(s).max(), 1.0) < cfg.stop_px:
            break
    inflate = max(1.0, cfg.correlation_length_mm / cfg.station_step_mm)
    return _ShiftFit(float(a), float(b), cov * inflate, it)


def _at(fit: _ShiftFit, s_end: float) -> tuple[float, float]:
    """Shift and its standard error at ``s_end``."""
    var = fit.cov[0, 0] + 2 * s_end * fit.cov[0, 1] + s_end ** 2 * fit.cov[1, 1]
    return fit.a + fit.b * s_end, math.sqrt(max(var, 1e-12))


def measure_stretch(
    before_grey: np.ndarray, after_grey: np.ndarray, stretch: Stretch, px_per_mm: float,
    config: MeasureConfig | None = None,
) -> StretchMeasurement | None:
    """Measure the sideways movement of a stretch (see module docstring).

    Returns None (the stretch is not measured) when too few stations remain, when the
    bounded search is ambiguous (the second-best correlation peak is not clearly worse
    than the best), or when the two edges or the reverse direction (after -> before)
    disagree with the result."""
    cfg = config or MeasureConfig()
    clean = stretch.clean
    s = stretch.survey.s[clean]
    if len(s) < cfg.min_stations:
        return None
    coef = _fit_centre(s, stretch.survey.centre[clean], cfg.centre_degree)
    c = np.polyval(coef, s)
    origin, u = stretch.origin, stretch.direction
    step = cfg.sample_step_px
    half = _half_width(px_per_mm, cfg)
    t = np.arange(-half, half + 1e-9, step)
    pb = _sample(before_grey, origin, u, s[:, None], c[:, None] + t[None, :]).astype(np.float64)
    # 1. bounded search: normalised correlation over +- search_mm (wider than a stick) per
    # station; the second-best peak (more than half a stick width away) must be clearly worse
    search = cfg.search_mm * px_per_mm
    k_max = int(math.ceil(search / step))
    t_wide = np.arange(-half - k_max * step, half + k_max * step + 1e-9, step)
    pa_wide = _sample(after_grey, origin, u, s[:, None], c[:, None] + t_wide[None, :]).astype(np.float64)
    shift0, best, second = _ncc_shift(pb, pa_wide, len(t), step, 0.5 * cfg.width_mm * px_per_mm)
    distinct = (best >= cfg.min_correlation) & (best - second >= cfg.search_margin)
    if distinct.sum() < max(cfg.min_stations, cfg.min_distinct_fraction * len(s)):
        logger.debug("stretch not measured: search ambiguous at %d of %d stations", int((~distinct).sum()), len(s))
        return None
    (a0, b0), _ = wls_line(s[distinct], shift0[distinct], np.ones(int(distinct.sum())), cfg.huber_k)
    # 2. refine (Lucas-Kanade), 3. check both edges and the reverse direction
    fit = _fit_shift(before_grey, after_grey, origin, u, s, c, c, t, cfg, (a0, b0))
    tol = cfg.consistency_mm * px_per_mm
    checks = [_fit_shift(before_grey, after_grey, origin, u, s, c, c, t, cfg, (fit.a, fit.b), t < 0),
              _fit_shift(before_grey, after_grey, origin, u, s, c, c, t, cfg, (fit.a, fit.b), t > 0)]
    rev = _fit_shift(after_grey, before_grey, origin, u, s, c + fit.a + fit.b * s, c + fit.a + fit.b * s, t, cfg,
                     (-fit.a, -fit.b))
    checks.append(_ShiftFit(-rev.a, -rev.b, rev.cov, rev.iterations))
    for s_end in (s[0], s[-1]):
        v, se = _at(fit, s_end)
        for name, other in zip(("first edge", "second edge", "reverse"), checks):
            w, se_o = _at(other, s_end)
            if abs(w - v) > max(tol, 3.0 * math.hypot(se, se_o)):
                logger.debug("stretch not measured: %s reads %.3f mm, both edges together %.3f mm",
                             name, w / px_per_mm, v / px_per_mm)
                return None
    best_end = None
    ends = []
    for s_end in (s[0], s[-1]):
        v, se = _at(fit, s_end)
        ends.append(v)
        if best_end is None or abs(v) > best_end[0]:
            best_end = (abs(v), se)
    disp, se = best_end
    n = np.array([-u[1], u[0]])
    q1 = origin + u * s[0] + n * c[0]
    q2 = origin + u * s[-1] + n * c[-1]
    logger.debug("stretch %.0f mm, %d stations: shift %.3f / %.3f mm at the ends, s.e. %.4f mm, %d iterations",
                 (s[-1] - s[0]) / px_per_mm, len(s), ends[0] / px_per_mm, ends[1] / px_per_mm, se / px_per_mm,
                 fit.iterations)
    return StretchMeasurement(
        p1=(float(q1[0]), float(q1[1])), p2=(float(q2[0]), float(q2[1])),
        displacement_mm=disp / px_per_mm, standard_error_mm=se / px_per_mm, score=disp / se,
        end_shifts_mm=(float(ends[0] / px_per_mm), float(ends[1] / px_per_mm)),
        n_stations=int(len(s)), stretch_length_mm=float((s[-1] - s[0]) / px_per_mm),
        rotation_deg=math.degrees(math.atan(fit.b)), iterations=fit.iterations,
        observed_mm=float(len(s) * cfg.station_step_mm),
    )


def _ncc_shift(pb: np.ndarray, pa_wide: np.ndarray, m: int, step: float,
               exclusion_px: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per station, the shift (px) of the after-profile with the best normalised
    cross-correlation against the before-profile (``m`` samples), to a fraction of a
    sample; also the best correlation and the best one farther than ``exclusion_px`` from it."""
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(pa_wide, m, axis=1)                    # (n, K, m)
    bz = pb - pb.mean(axis=1, keepdims=True)
    bz /= np.linalg.norm(bz, axis=1, keepdims=True) + 1e-9
    wz = win - win.mean(axis=2, keepdims=True)
    wz = wz / (np.linalg.norm(wz, axis=2, keepdims=True) + 1e-9)
    ncc = np.einsum("nkm,nm->nk", wz, bz)
    k_best = np.argmax(ncc, axis=1)
    rows_all = np.arange(len(k_best))
    best = ncc[rows_all, k_best]
    far = np.abs(np.arange(ncc.shape[1])[None, :] - k_best[:, None]) * step > exclusion_px
    second = np.where(far, ncc, -1.0).max(axis=1)
    frac = np.zeros(len(k_best))
    inner = (k_best > 0) & (k_best < ncc.shape[1] - 1)
    rows = np.nonzero(inner)[0]
    l, c0, r = ncc[rows, k_best[rows] - 1], ncc[rows, k_best[rows]], ncc[rows, k_best[rows] + 1]
    den = l - 2 * c0 + r
    frac[rows] = np.where(den < 0, 0.5 * (l - r) / np.where(den < 0, den, -1.0), 0.0)
    k_centre = (ncc.shape[1] - 1) / 2.0
    return (k_best + frac - k_centre) * step, best, second


def measure_stick(
    before_grey: np.ndarray, after_grey: np.ndarray, p1: Any, p2: Any, px_per_mm: float,
    blocked: np.ndarray | None = None, config: MeasureConfig | None = None, extend: bool = True,
    nonmat: np.ndarray | None = None,
) -> StretchMeasurement | None:
    """``find_stretch`` then ``measure_stretch`` (grey or BGR stills)."""
    bg, ag = to_grey(before_grey), to_grey(after_grey)
    stretch = find_stretch(bg, p1, p2, px_per_mm, blocked, config, extend, nonmat)
    if stretch is None:
        return None
    return measure_stretch(bg, ag, stretch, px_per_mm, config)


# ---------------------------------------------------------------------------
# every stretch of a still, and coverage
# ---------------------------------------------------------------------------

@dataclass
class Coverage:
    """How much of the stick edges can be checked.

    Attributes:
        fraction: Measurable stick-edge length (both edges of every measurable
            stretch: clean stations times the station step) over the length of the
            edges of the not-mat mask of the before-still (outside the taken sticks,
            inside the valid area); at most 1.
        edge_mm: The edge length of the not-mat mask considered.
        stretches: Every measurable stretch, once.
    """

    fraction: float
    edge_mm: float
    stretches: list[Stretch]


def edge_gradient(grey: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grey gradient (grey levels per pixel) of a lightly smoothed still: ``(gx, gy, magnitude)``."""
    g = cv2.GaussianBlur(grey, (0, 0), 0.7)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    return gx, gy, cv2.magnitude(gx, gy)


def thin_edges(grey: np.ndarray, config: MeasureConfig | None = None) -> np.ndarray:
    """One-pixel stick edges (Canny with ``min_edge_gradient`` and twice that as the
    hysteresis thresholds, on a lightly smoothed still)."""
    cfg = config or MeasureConfig()
    g8 = np.clip(cv2.GaussianBlur(grey, (0, 0), 0.7), 0, 255).astype(np.uint8)
    low = 8.0 * cfg.min_edge_gradient          # Canny works on the unscaled 3x3 Sobel (8x the gradient)
    return cv2.Canny(g8, low, 2.0 * low, L2gradient=True) > 0


def seed_lines(
    before_grey: np.ndarray, near_sticks: np.ndarray, px_per_mm: float, config: MeasureConfig | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rough lines of stick pieces, from the edges of the still.

    Thin edges inside ``near_sticks`` whose local direction is coherent
    (structure-tensor coherence at least ``seed_coherence`` over ``seed_window_mm``)
    are split by direction (bins of ``seed_angle_deg``, twice with the bins shifted
    by half a bin), so that sticks that cross at an angle fall apart; within a bin the
    two edges of a stick are joined across the stick. Pieces at least
    ``min_stretch_mm`` long are seeds; longest first. The mat mask alone is not used:
    on the light side of a mat it can be ragged along a lone stick.
    """
    cfg = config or MeasureConfig()
    grey = to_grey(before_grey)
    width = cfg.width_mm * px_per_mm
    gx, gy, _ = edge_gradient(grey)
    sigma = max(1.0, cfg.seed_window_mm * px_per_mm)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9)
    theta = (0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))) % 180.0
    edges = thin_edges(grey, cfg) & near_sticks & (coherence >= cfg.seed_coherence)
    r = max(1, int(round(width / 2.0)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    n_bins = max(1, int(round(180.0 / cfg.seed_angle_deg)))
    min_len = cfg.min_stretch_mm * px_per_mm
    out = []
    for shift in (0.0, 0.5):
        bins = np.floor(theta / (180.0 / n_bins) + shift).astype(np.int32) % n_bins
        for b in range(n_bins):
            mask = (edges & (bins == b)).astype(np.uint8)
            if mask.sum() < min_len:
                continue
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for k in range(1, n):
                x, y, w, h = stats[k, :4]
                if max(w, h) < min_len / math.sqrt(2.0):
                    continue
                ys, xs = np.nonzero(labels[y:y + h, x:x + w] == k)
                pts = np.stack([xs + x, ys + y], axis=1).astype(np.float64)
                centre = pts.mean(axis=0)
                vals, vecs = np.linalg.eigh(np.cov((pts - centre).T))
                d = vecs[:, int(np.argmax(vals))]
                proj = (pts - centre) @ d
                if proj.max() - proj.min() < min_len:
                    continue
                out.append((centre + d * proj.min(), centre + d * proj.max()))
    out.sort(key=lambda line: -float(np.linalg.norm(line[1] - line[0])))
    return out


def on_stretch(stretch: Stretch, point: Any, px_per_mm: float, config: MeasureConfig | None = None,
               direction: Any | None = None, max_angle_deg: float = 5.0) -> bool:
    """True when ``point`` lies on the stick of ``stretch`` (within one stick width of
    its line, inside its extent) and ``direction`` (if given) is parallel to it."""
    cfg = config or MeasureConfig()
    v = np.asarray(point, np.float64) - stretch.origin
    s = float(v @ stretch.direction)
    t = float(v @ np.array([-stretch.direction[1], stretch.direction[0]]))
    lo, hi = stretch.survey.s[0], stretch.survey.s[-1]
    if not (lo - cfg.width_mm * px_per_mm <= s <= hi + cfg.width_mm * px_per_mm):
        return False
    if abs(t) > cfg.width_mm * px_per_mm:
        return False
    if direction is not None:
        d = np.asarray(direction, np.float64)
        d = d / max(float(np.linalg.norm(d)), 1e-9)
        if abs(float(d @ stretch.direction)) < math.cos(math.radians(max_angle_deg)):
            return False
    return True


def near_sticks_mask(nonmat: np.ndarray, usable: np.ndarray, px_per_mm: float,
                     config: MeasureConfig | None = None) -> np.ndarray:
    """Usable pixels within one stick width of the not-mat mask."""
    cfg = config or MeasureConfig()
    r = max(1, int(round(cfg.width_mm * px_per_mm)))
    near = cv2.dilate(nonmat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
    return near & usable


def all_stretches(
    before_grey: np.ndarray, nonmat: np.ndarray, usable: np.ndarray, px_per_mm: float,
    config: MeasureConfig | None = None,
) -> list[Stretch]:
    """Every measurable stretch of the before-still, once: ``find_stretch`` from every
    seed line that does not already lie on a stretch found from an earlier seed."""
    cfg = config or MeasureConfig()
    grey = to_grey(before_grey)
    blocked = ~usable
    out: list[Stretch] = []
    for a, b in seed_lines(grey, near_sticks_mask(nonmat, usable, px_per_mm, cfg), px_per_mm, cfg):
        mid = (a + b) / 2.0
        if any(on_stretch(st, mid, px_per_mm, cfg, b - a) for st in out):
            continue
        st = find_stretch(grey, a, b, px_per_mm, blocked, cfg, extend=True, nonmat=nonmat)
        if st is None or (st.survey.s[-1] - st.survey.s[0]) < cfg.min_stretch_mm * px_per_mm:
            continue
        q1, q2 = st.ends()
        if any(on_stretch(o, (q1 + q2) / 2.0, px_per_mm, cfg, q2 - q1) for o in out):
            continue
        out.append(st)
    return out


def survey_coverage(
    before_grey: np.ndarray, nonmat: np.ndarray, usable: np.ndarray, px_per_mm: float,
    config: MeasureConfig | None = None, stretches: list[Stretch] | None = None,
) -> Coverage:
    """Share of the stick edges of the before-still that lie on measurable stretches
    (see ``Coverage``). In the middle of a dense pile no stretch is free of crossings:
    that part cannot be checked, and this number makes it visible.

    Stick-edge length: ``thin_edges`` within one stick width of the not-mat mask, in
    the usable area.
    """
    cfg = config or MeasureConfig()
    grey = to_grey(before_grey)
    if stretches is None:
        stretches = all_stretches(grey, nonmat, usable, px_per_mm, cfg)
    edges = thin_edges(grey, cfg) & near_sticks_mask(nonmat, usable, px_per_mm, cfg)
    edge_mm = float(edges.sum()) / px_per_mm
    checked_mm = sum(2.0 * int(st.clean.sum()) * cfg.station_step_mm for st in stretches)
    fraction = min(1.0, checked_mm / edge_mm) if edge_mm > 0 else 0.0
    return Coverage(fraction, edge_mm, stretches)
