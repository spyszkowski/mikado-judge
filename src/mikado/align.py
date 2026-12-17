"""Frame alignment: sub-pixel alignment of two stills (``align_stills``, used by the
turn judge) and ORB features + homography (``FrameAligner``, its fallback start)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AlignmentResult:
    """Result of aligning two frames."""

    aligned_frame: np.ndarray   # The 'after' frame warped to match 'before'
    homography: np.ndarray      # 3×3 homography matrix (or identity on failure)
    n_inliers: int              # Number of RANSAC inliers
    success: bool               # Whether alignment was considered reliable


class FrameAligner:
    """Aligns a pair of frames using ORB feature matching and RANSAC homography.

    Corrects for small camera movements between the before and after shots.

    Args:
        min_features: Minimum number of inliers for reliable alignment.
        ransac_threshold: RANSAC reprojection error threshold in pixels.
        warn_if_features_below: Log a warning when inlier count is below this.
        max_features: Maximum ORB keypoints to detect per frame.
    """

    def __init__(
        self,
        min_features: int = 20,
        ransac_threshold: float = 5.0,
        warn_if_features_below: int = 50,
        max_features: int = 5000,
    ) -> None:
        self.min_features = min_features
        self.ransac_threshold = ransac_threshold
        self.warn_if_features_below = warn_if_features_below
        self._orb = cv2.ORB_create(nfeatures=max_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FrameAligner":
        """Create a FrameAligner from a judge.yaml alignment config block."""
        alignment = config.get("alignment", {})
        return cls(
            min_features=alignment.get("min_features", 20),
            ransac_threshold=alignment.get("ransac_threshold", 5.0),
            warn_if_features_below=alignment.get("warn_if_features_below", 50),
        )

    def align(self, frame_before: np.ndarray, frame_after: np.ndarray) -> AlignmentResult:
        """Align `frame_after` to `frame_before` using ORB + RANSAC homography.

        Args:
            frame_before: Reference frame (before player's turn).
            frame_after: Frame to warp (after player's turn).

        Returns:
            AlignmentResult with the warped frame and alignment quality info.
        """
        gray_before = self._to_gray(frame_before)
        gray_after = self._to_gray(frame_after)

        kp_before, desc_before = self._orb.detectAndCompute(gray_before, None)
        kp_after, desc_after = self._orb.detectAndCompute(gray_after, None)

        if desc_before is None or desc_after is None or len(kp_before) < 4 or len(kp_after) < 4:
            logger.warning("Too few keypoints for alignment (before=%d, after=%d)", len(kp_before), len(kp_after))
            return self._identity_result(frame_after)

        matches = self._matcher.match(desc_before, desc_after)
        matches = sorted(matches, key=lambda m: m.distance)

        if len(matches) < 4:
            logger.warning("Too few feature matches (%d) for homography", len(matches))
            return self._identity_result(frame_after)

        pts_before = np.float32([kp_before[m.queryIdx].pt for m in matches])
        pts_after = np.float32([kp_after[m.trainIdx].pt for m in matches])

        H, mask = cv2.findHomography(
            pts_after,
            pts_before,
            cv2.RANSAC,
            self.ransac_threshold,
        )

        if H is None:
            logger.warning("Homography estimation failed")
            return self._identity_result(frame_after)

        n_inliers = int(mask.sum()) if mask is not None else 0

        if n_inliers < self.warn_if_features_below:
            logger.warning(
                "Only %d homography inliers — camera may have moved significantly",
                n_inliers,
            )

        if n_inliers < self.min_features:
            logger.error(
                "Alignment unreliable: %d inliers < minimum %d. "
                "Consider recalibrating the camera.",
                n_inliers, self.min_features,
            )
            return AlignmentResult(
                aligned_frame=frame_after,
                homography=H,
                n_inliers=n_inliers,
                success=False,
            )

        h, w = frame_before.shape[:2]
        aligned = cv2.warpPerspective(frame_after, H, (w, h))

        logger.debug("Alignment succeeded with %d inliers", n_inliers)
        return AlignmentResult(
            aligned_frame=aligned,
            homography=H,
            n_inliers=n_inliers,
            success=True,
        )

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    @staticmethod
    def _identity_result(frame: np.ndarray) -> AlignmentResult:
        return AlignmentResult(
            aligned_frame=frame,
            homography=np.eye(3, dtype=np.float64),
            n_inliers=0,
            success=False,
        )


# ---------------------------------------------------------------------------
# Fine alignment of two stills (pixel-based turn judging, mikado.change)
# ---------------------------------------------------------------------------

@dataclass
class FineAlignConfig:
    """Tunables of the sub-pixel still alignment (``fine_alignment`` section of judge.yaml)."""

    ecc_iterations: int = 200
    ecc_epsilon: float = 1e-7
    ecc_gauss_size: int = 5
    ecc_levels: int = 3
    phase_blur_px: float = 1.5
    border_margin_px: int = 4
    change_level: float = 25.0
    change_dilate_px: int = 5
    min_correlation: float = 0.95
    max_homography_px: float = 30.0
    stick_region_px: int = 8
    min_stick_fraction: float = 0.01
    robust_levels: int = 1
    robust_model: str = "similarity"
    robust_edge_gradient: float = 6.0
    robust_sigma_grey: float = 3.0
    robust_iterations: int = 30
    robust_tukey: float = 4.685
    robust_blur_px: float = 1.0
    robust_max_pixels: int = 60000
    robust_max_condition: float = 1e8
    robust_stop_px: float = 0.002
    exposure_iterations: int = 3
    exposure_outlier_sigma: float = 3.0
    letterbox_level: int = 16
    # reference of the coordinate system (see align_stills)
    reference: str = "mat"
    mat_guard_mm: float = 3.0
    mat_highpass_mm: float = 3.0
    mat_search_mm: float = 8.0
    texture_min_gradient: float = 0.3
    min_texture_fraction: float = 0.02
    min_texture_cells: int = 5
    reference_max_error_mm: float = 0.03
    model_min_change_mm: float = 0.02
    cell_min_pixels: int = 2000

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FineAlignConfig":
        """Read the ``fine_alignment`` section (missing keys keep defaults)."""
        section = config.get("fine_alignment", {}) or {}
        known = {k: v for k, v in section.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class StillAlignment:
    """The after-still warped onto the before-still.

    Attributes:
        aligned_after: After-still in before-still coordinates, exposure matched
            to the before-still (float32 BGR).
        homography: 3x3 map from after-still to before-still coordinates.
        correlation: Correlation coefficient of the two grey stills over the valid
            pixels that did not change (1 = identical; not an independent check of
            the alignment: changed pixels are left out).
        valid_mask: True where both stills have picture data (not letterbox, not
            the empty border left by the warp).
        ok: False when the correlation is below ``min_correlation``: the turn is
            not judged.
        method: How the warp was found (e.g. "phase+ecc rigid+mat similarity").
        exposure: Per-channel (gain, offset) applied to the after-still.
        reference: What defines the coordinate system: "mat", "identity" or "sticks".
        reference_ok: The reference is independent of the sticks and strong enough
            to fix the transform (always True for "identity", always False for
            "sticks"; for "mat" see ``quality``).
        model: The transform model used ("translation", "rigid", "similarity", ...).
        quality: Numbers behind ``reference_ok`` (textured mat share, grid cells
            with texture, nominal corner precision in px, search peak), the
            common residual of the stick pixels after the mat alignment
            (``stick_shift_px``) and the largest local residual of the mat in a
            3x3 grid (``mat_residual_px``, the registration-error envelope).
    """

    aligned_after: np.ndarray
    homography: np.ndarray
    correlation: float
    valid_mask: np.ndarray
    ok: bool
    method: str = "phase"
    exposure: list[tuple[float, float]] | None = None
    reference: str = "sticks"
    reference_ok: bool = False
    model: str = ""
    quality: dict[str, Any] = field(default_factory=dict)


REFERENCES = ("mat", "identity", "sticks")


def align_stills(
    before_bgr: np.ndarray, after_bgr: np.ndarray, config: dict[str, Any] | FineAlignConfig | None = None,
    px_per_mm: float = 2.0,
) -> StillAlignment:
    """Sub-pixel warp of the after-still onto the before-still.

    The sticks are what may have moved: they must not define the coordinate system.
    ``reference`` (``fine_alignment.reference``) chooses what does:

    - ``mat`` (default): the camera motion is estimated from mat pixels only.
      Everything that is not mat in either still is masked out, grown by
      ``mat_guard_mm`` (a stick width: edges, shadows). On the texture of the cloth
      (grey minus a Gaussian of ``mat_highpass_mm``) an integer search over
      ``mat_search_mm`` around the whole-picture start (phase correlation + rigid
      ECC, which a moved stick can pull) finds the shift, then a robust (Tukey)
      Lucas-Kanade fit refines it, so that cloth the hand disturbed gets weight zero.
      The least flexible model the data support is used: translation, then rigid,
      then similarity, each only when it moves a picture corner by more than
      ``model_min_change_mm`` and three times its uncertainty. No homography: there
      is no planar reference of known geometry.
      The reference is usable (``reference_ok``) when textured mat pixels cover at
      least ``min_texture_fraction`` of the picture, lie in at least
      ``min_texture_cells`` cells of a 3x3 grid, and the nominal precision of the
      picture corners (white-noise model, optimistic) is within
      ``reference_max_error_mm``; otherwise ``reference_ok`` is False and the judge cannot
      call the turn ok. With enough texture but too little precision (e.g. a camera tilt
      the similarity cannot follow) the mat warp is still used (its local residuals are
      the review hint); without enough texture the legacy stick fit is used for the pixels.
      After aligning on the mat the sticks are a check: the common shift of all
      stick pixels (``quality.stick_shift_px``) and the local residuals of the mat
      (``quality.mat_residual_px``) are reported.
    - ``identity``: the camera is known to be fixed; only the exposure is matched.
    - ``sticks`` (legacy, for comparison only): rigid ECC on the whole picture, then
      a robust similarity fit on the neighbourhood of the sticks (follows the
      majority of the sticks; a lone stick that moved can be absorbed).

    When ECC does not converge, the ORB + RANSAC homography of ``FrameAligner`` is
    the start (its warp is reported as "orb homography", not as rigid).
    ``px_per_mm`` is the camera scale (order of magnitude) for the mm settings.
    """
    cfg = config if isinstance(config, FineAlignConfig) else FineAlignConfig.from_config(config or {})
    if cfg.reference not in REFERENCES:
        raise ValueError(f"fine_alignment.reference must be one of {REFERENCES}, not {cfg.reference!r}")
    before = np.asarray(before_bgr, np.float32)
    after = np.asarray(after_bgr, np.float32)
    h, w = before.shape[:2]
    shape = (h, w)
    grey_b = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    grey_a = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    box_b = _picture_box(before, cfg.letterbox_level)
    box_a = _picture_box(after, cfg.letterbox_level)
    quality: dict[str, Any] = {}
    model = ""
    reference_ok = False

    if cfg.reference == "identity":
        warp = np.eye(3, dtype=np.float32)
        method, model, reference_ok = "identity (fixed camera)", "identity", True
    else:
        warp, method, model = _whole_picture_start(before, after, grey_b, grey_a, box_b, box_a, cfg)
        if cfg.reference == "sticks":
            legacy, legacy_method, legacy_model = _stick_refinement(before, grey_b, grey_a, warp, box_b, box_a, cfg)
            warp, method, model = legacy, method + legacy_method, legacy_model or model
        else:
            masks = _mat_masks(before, after)
            mat = _mat_alignment(before, after, grey_b, grey_a, warp, box_b, box_a, cfg, px_per_mm, masks)
            quality = mat.quality
            reference_ok = mat.ok
            if mat.ok:
                warp, method, model = mat.warp, method + f"+mat {mat.model}", mat.model
            elif quality.get("usable_texture"):
                warp, method, model = mat.warp, method + f"+mat {mat.model} (imprecise)", mat.model
            else:
                legacy, legacy_method, legacy_model = _stick_refinement(before, grey_b, grey_a, warp, box_b, box_a,
                                                                        cfg, ~masks[0])
                warp, method, model = legacy, method + legacy_method + " (mat reference too weak)", \
                    legacy_model or model
            quality["warp_from"] = "mat" if mat.ok or quality.get("usable_texture") else "sticks"
            quality.update(_stick_check(before, after, grey_b, grey_a, warp, box_b, box_a, cfg, px_per_mm, masks))
    if cfg.reference == "identity":
        quality.update(_stick_check(before, after, grey_b, grey_a, warp, box_b, box_a, cfg, px_per_mm))

    aligned = cv2.warpPerspective(
        after, warp, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    valid = _valid(box_b, box_a, warp, shape, cfg.border_margin_px) > 0
    unchanged = valid & ~(_changed(grey_b, grey_a, warp, cfg) > 0)
    corr = _correlation(grey_b, cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), unchanged)
    aligned, exposure = _match_exposure(before, aligned, valid, cfg)
    homography = np.linalg.inv(warp.astype(np.float64))
    homography /= homography[2, 2]
    ok = bool(np.isfinite(corr) and corr >= cfg.min_correlation)
    if not ok:
        logger.warning("Still alignment not reliable: correlation %.4f < %.3f", corr, cfg.min_correlation)
    return StillAlignment(aligned, homography, float(corr), valid, ok, method, exposure, cfg.reference,
                          reference_ok, model, quality)


def _whole_picture_start(
    before: np.ndarray, after: np.ndarray, grey_b: np.ndarray, grey_a: np.ndarray,
    box_b: tuple[int, int, int, int], box_a: tuple[int, int, int, int], cfg: FineAlignConfig,
) -> tuple[np.ndarray, str, str]:
    """Phase correlation of the gradients, then rigid ECC on the whole picture (the
    ORB homography when ECC does not converge). Returns ``(warp, method, model)``."""
    shape = grey_b.shape
    x0, y0, x1, y1 = box_b
    dx, dy = _phase_shift(grey_b[y0:y1, x0:x1], grey_a[y0:y1, x0:x1], cfg.phase_blur_px)
    warp = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float32)
    rigid = _ecc_pyramid(grey_b, grey_a, warp, _valid(box_b, box_a, warp, shape, cfg.border_margin_px),
                         cfg, cv2.MOTION_EUCLIDEAN)
    if rigid is not None:
        return rigid[0], "phase+ecc rigid", "rigid"
    orb = FrameAligner(min_features=4).align(_u8(before), _u8(after))
    warp = np.linalg.inv(orb.homography).astype(np.float32)
    homog = _ecc_pyramid(grey_b, grey_a, warp, _valid(box_b, box_a, warp, shape, cfg.border_margin_px),
                         cfg, cv2.MOTION_HOMOGRAPHY)
    if homog is not None:
        return homog[0], "orb+ecc homography", "homography"
    return warp, "orb homography only", "homography"


def _stick_refinement(
    before: np.ndarray, grey_b: np.ndarray, grey_a: np.ndarray, warp: np.ndarray,
    box_b: tuple[int, int, int, int], box_a: tuple[int, int, int, int], cfg: FineAlignConfig,
    nonmat: np.ndarray | None = None,
) -> tuple[np.ndarray, str, str]:
    """Legacy: robust fit on the neighbourhood of the sticks (follows their majority)."""
    region = _valid(box_b, box_a, warp, grey_b.shape, cfg.border_margin_px)
    region[~_stick_region(before, cfg, nonmat)] = 0
    if region.sum() < cfg.min_stick_fraction * region.size * 255:
        return warp, "", ""
    robust = robust_homography(grey_b, grey_a, warp, region, cfg)
    if robust is not None and _corner_disagreement(warp, robust[0], box_b) <= cfg.max_homography_px:
        logger.debug("robust refinement kept %.1f%% of the stick pixels", 100 * robust[1])
        return robust[0], f"+sticks {cfg.robust_model}", cfg.robust_model
    logger.info("robust refinement rejected; keeping the start")
    return warp, "", ""


# ---------------------------------------------------------------------------
# the mat as the reference
# ---------------------------------------------------------------------------

@dataclass
class _MatFit:
    warp: np.ndarray
    model: str
    ok: bool
    quality: dict[str, Any]


@dataclass
class _LKFit:
    warp: np.ndarray
    kept: float
    corner_std_px: float
    sigma: float


_MAT_MODELS = ("translation", "rigid", "similarity")


def _highpass(grey: np.ndarray, blur_px: float, sigma_px: float, mask: np.ndarray | None = None) -> np.ndarray:
    """Texture: lightly smoothed grey minus a wide Gaussian of the ``mask`` pixels only
    (normalised convolution: the bright sticks do not leave halos in the mat texture)."""
    g = cv2.GaussianBlur(grey, (0, 0), blur_px) if blur_px > 0 else grey
    if mask is None:
        low = cv2.GaussianBlur(grey, (0, 0), sigma_px)
    else:
        m = mask.astype(np.float32)
        low = cv2.GaussianBlur(grey * m, (0, 0), sigma_px) / np.maximum(cv2.GaussianBlur(m, (0, 0), sigma_px), 1e-3)
    return (g - low).astype(np.float32)


def _mat_masks(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from mikado.mat import estimate_mat, mat_mask  # local import: mat does not depend on align
    b, a = _u8(before), _u8(after)
    return mat_mask(b, estimate_mat(b)), mat_mask(a, estimate_mat(a))


def _reference_mask(
    mat_b: np.ndarray, mat_a: np.ndarray, warp: np.ndarray, valid: np.ndarray, guard_b: int, guard_a: int,
) -> np.ndarray:
    """Mat in both stills (after-mask brought to before coordinates with ``warp``),
    with the not-mat of each grown by its guard (px)."""
    h, w = mat_b.shape
    a_in_b = cv2.warpPerspective(mat_a.astype(np.uint8), warp.astype(np.float32), (w, h),
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0) > 0

    def grow(nonmat: np.ndarray, r: int) -> np.ndarray:
        if r <= 0:
            return nonmat
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.dilate(nonmat.astype(np.uint8), k) > 0

    return valid & ~grow(~mat_b, guard_b) & ~grow(~a_in_b, guard_a)


def _search_shift(
    tmpl: np.ndarray, image: np.ndarray, mask: np.ndarray, max_shift_px: float, max_points: int = 40000,
) -> tuple[np.ndarray, float, float]:
    """Integer shift ``t`` (px) maximising the normalised correlation of ``image(x + t)``
    with ``tmpl(x)`` over the mask pixels, coarse to fine (search radius at most 6 per
    level). Returns ``(t, best correlation, best correlation more than 2 px away)``."""
    levels = 0
    while max_shift_px / 2 ** levels > 6:
        levels += 1
    t = np.zeros(2)
    best = second = float("nan")
    for level in reversed(range(levels + 1)):
        f = 2 ** level
        if level > 0:
            size = (max(1, tmpl.shape[1] // f), max(1, tmpl.shape[0] // f))
            tm = cv2.resize(tmpl, size, interpolation=cv2.INTER_AREA)
            im = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            mk = cv2.erode(mask.astype(np.uint8), np.ones((f + 1, f + 1), np.uint8))
            mk = cv2.resize(mk, size, interpolation=cv2.INTER_NEAREST) > 0
        else:
            tm, im, mk = tmpl, image, mask
        radius = int(math.ceil(max_shift_px / f)) + 1 if level == levels else 2
        centre = np.round(t / f).astype(int)
        ys, xs = np.nonzero(mk)
        hh, ww = tm.shape
        inside = (xs >= radius + abs(centre[0])) & (xs < ww - radius - abs(centre[0])) & \
            (ys >= radius + abs(centre[1])) & (ys < hh - radius - abs(centre[1]))
        xs, ys = xs[inside], ys[inside]
        if len(xs) < 50:
            return t, float("nan"), float("nan")
        step = max(1, len(xs) // max_points)
        xs, ys = xs[::step], ys[::step]
        tv = tm[ys, xs].astype(np.float64)
        tv = (tv - tv.mean()) / (np.linalg.norm(tv - tv.mean()) + 1e-9)
        scores = {}
        for dy in range(centre[1] - radius, centre[1] + radius + 1):
            for dx in range(centre[0] - radius, centre[0] + radius + 1):
                iv = im[ys + dy, xs + dx].astype(np.float64)
                iv = iv - iv.mean()
                scores[(dx, dy)] = float(tv @ iv / (np.linalg.norm(iv) + 1e-9))
        (bx, by), best = max(scores.items(), key=lambda kv: kv[1])
        far = [v for (dx, dy), v in scores.items() if max(abs(dx - bx), abs(dy - by)) > 2]
        second = max(far) if far else float("nan")
        t = np.array([bx, by], np.float64) * f
    return t, best, second


def _robust_lk(
    tmpl: np.ndarray, image: np.ndarray, start: np.ndarray, xs: np.ndarray, ys: np.ndarray, model: str,
    cfg: FineAlignConfig, corners: np.ndarray, sigma_floor: float = 0.0,
) -> _LKFit | None:
    """Robust (Tukey) forward-additive Lucas-Kanade of ``image`` onto ``tmpl`` at the
    template pixels ``xs, ys`` with a translation, rigid or similarity model.
    ``start`` and the result map template to image coordinates. ``corner_std_px`` is the
    nominal standard error (white noise, independent pixels) of the warped ``corners``."""
    w = start.astype(np.float64).copy()
    w /= w[2, 2]
    gx_img = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    gy_img = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    tv = tmpl[ys.astype(int), xs.astype(int)].astype(np.float64)
    weight = np.ones_like(tv)
    hess = np.eye(1)
    sigma = 1.0
    jac = np.zeros((len(xs), 1))
    for _ in range(cfg.robust_iterations):
        den = w[2, 0] * xs + w[2, 1] * ys + w[2, 2]
        xw = (w[0, 0] * xs + w[0, 1] * ys + w[0, 2]) / den
        yw = (w[1, 0] * xs + w[1, 1] * ys + w[1, 2]) / den
        iv = _sample(image, xw, yw)
        gx = _sample(gx_img, xw, yw)
        gy = _sample(gy_img, xw, yw)
        gain, offset = np.polyfit(iv, tv, 1)
        r = gain * iv + offset - tv
        mad = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
        sigma = max(mad, sigma_floor)
        u = r / (cfg.robust_tukey * sigma)
        weight = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        gx, gy = gain * gx, gain * gy
        jac = _model_jacobian(model, gx, gy, xs, ys)
        norm = np.sqrt((jac ** 2 * weight[:, None]).sum(axis=0)) + 1e-12
        jn = jac / norm
        hess_n = (jn * weight[:, None]).T @ jn
        if np.linalg.cond(hess_n) > cfg.robust_max_condition:
            return None
        delta = np.linalg.solve(hess_n, -((jn * weight[:, None]).T @ r)) / norm
        w = w + _increment(model, delta)
        if model == "rigid":
            a = w[:2, :2]
            ang = math.atan2(a[1, 0] - a[0, 1], a[0, 0] + a[1, 1])
            w[:2, :2] = [[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]]
        w /= w[2, 2]
        if np.abs(delta[-2:]).max() < cfg.robust_stop_px and \
                (len(delta) == 2 or np.abs(delta[:-2]).max() * max(tmpl.shape) < cfg.robust_stop_px):
            break
    # information from the signal only: template gradients x image gradients (the noise
    # of the two stills is independent and drops out; plain J'J would count noise as texture)
    tg = cv2.Sobel(tmpl, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0), \
        cv2.Sobel(tmpl, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    tx_, ty_ = (g[ys.astype(int), xs.astype(int)].astype(np.float64) for g in tg)
    jt = _model_jacobian(model, tx_, ty_, xs, ys)
    cross = (jt * weight[:, None]).T @ jac
    hess = 0.5 * (cross + cross.T)
    if np.linalg.eigvalsh(hess).min() <= 0:
        return _LKFit(w.astype(np.float32), float((weight > 0).mean()), float("inf"), sigma)
    cov = sigma ** 2 * np.linalg.inv(hess)
    worst = 0.0
    for cx, cy in corners:
        if model == "translation":
            d = np.eye(2)
        elif model == "rigid":
            d = np.array([[-cy, 1.0, 0.0], [cx, 0.0, 1.0]])
        else:
            d = np.array([[cx, -cy, 1.0, 0.0], [cy, cx, 0.0, 1.0]])
        worst = max(worst, float(np.trace(d @ cov @ d.T)))
    return _LKFit(w.astype(np.float32), float((weight > 0).mean()), math.sqrt(max(worst, 0.0)), sigma)


def _model_jacobian(model: str, gx: np.ndarray, gy: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Columns d(grey)/d(parameter) of the translation / rigid / similarity models."""
    if model == "translation":
        return np.stack([gx, gy], axis=1)
    if model == "rigid":
        return np.stack([gy * xs - gx * ys, gx, gy], axis=1)
    return np.stack([gx * xs + gy * ys, gy * xs - gx * ys, gx, gy], axis=1)


def _increment(model: str, delta: np.ndarray) -> np.ndarray:
    """3x3 additive warp update of a parameter step."""
    if model == "translation":
        tx, ty = delta
        return np.array([[0, 0, tx], [0, 0, ty], [0, 0, 0]], np.float64)
    if model == "rigid":
        b, tx, ty = delta
        return np.array([[0, -b, tx], [b, 0, ty], [0, 0, 0]], np.float64)
    a, b, tx, ty = delta
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 0]], np.float64)


def _pixels(mask: np.ndarray, max_pixels: int) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask)
    step = max(1, len(xs) // max(1, max_pixels))
    return xs[::step].astype(np.float64), ys[::step].astype(np.float64)


def _box_corners(box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)


def _mat_alignment(
    before: np.ndarray, after: np.ndarray, grey_b: np.ndarray, grey_a: np.ndarray, start: np.ndarray,
    box_b: tuple[int, int, int, int], box_a: tuple[int, int, int, int], cfg: FineAlignConfig, px_per_mm: float,
    masks: tuple[np.ndarray, np.ndarray] | None = None,
) -> _MatFit:
    """Camera motion from the mat texture (see ``align_stills``)."""
    shape = grey_b.shape
    guard = max(1, int(round(cfg.mat_guard_mm * px_per_mm)))
    search = max(2.0, cfg.mat_search_mm * px_per_mm)
    hp_sigma = max(2.0, cfg.mat_highpass_mm * px_per_mm)
    mat_b, mat_a = masks if masks is not None else _mat_masks(before, after)
    hp_b = _highpass(grey_b, cfg.robust_blur_px, hp_sigma, mat_b)
    hp_a = _highpass(grey_a, cfg.robust_blur_px, hp_sigma, mat_a)
    valid = _valid(box_b, box_a, start, shape, cfg.border_margin_px + int(search)) > 0
    # 1. integer search around the start (the start may follow a stick that moved)
    wide = _reference_mask(mat_b, mat_a, start, valid, guard, guard + int(math.ceil(search)))
    aligned_hp = cv2.warpPerspective(hp_a, start.astype(np.float32), (shape[1], shape[0]),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    t, peak, second = _search_shift(hp_b, aligned_hp, wide, search)
    warp = start.astype(np.float64) @ np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], np.float64)
    # 2. reference pixels with the improved warp; robust fits, least flexible model first
    valid = _valid(box_b, box_a, warp, shape, cfg.border_margin_px) > 0
    ref = _reference_mask(mat_b, mat_a, warp, valid, guard, guard + 1)
    corners = _box_corners(box_b)
    quality: dict[str, Any] = {"search_shift_px": [float(t[0]), float(t[1])], "search_peak": peak,
                               "search_second": second, "reference_fraction": float(ref.mean())}
    xs, ys = _pixels(ref, cfg.robust_max_pixels)
    fits: dict[str, _LKFit] = {}
    current = warp
    if len(xs) >= 50:
        for model in _MAT_MODELS:
            fit = _robust_lk(hp_b, hp_a, current, xs, ys, model, cfg, corners)
            if fit is None:
                break
            fits[model] = fit
            current = fit.warp
    if not fits:
        quality["reason"] = "too little mat to fit"
        return _MatFit(warp.astype(np.float32), "translation", False, quality)
    chosen = "translation" if "translation" in fits else next(iter(fits))
    min_change = cfg.model_min_change_mm * px_per_mm
    for model in _MAT_MODELS[1:]:
        if model not in fits:
            break
        change = _corner_disagreement(fits[chosen].warp, fits[model].warp, box_b)
        if np.isfinite(fits[model].corner_std_px) and change > max(min_change, 3.0 * fits[model].corner_std_px):
            chosen = model
    fit = fits[chosen]
    # 3. how much texture is there: local signal energy (before x aligned-after gradients)
    textured = _textured(hp_b, hp_a, fit.warp, cfg) & ref
    n_px = float((box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    x0, y0, x1, y1 = box_b
    cells = 0
    for i in range(3):
        for j in range(3):
            cy0, cy1 = y0 + (y1 - y0) * i // 3, y0 + (y1 - y0) * (i + 1) // 3
            cx0, cx1 = x0 + (x1 - x0) * j // 3, x0 + (x1 - x0) * (j + 1) // 3
            cell = textured[cy0:cy1, cx0:cx1]
            cells += int(cell.size > 0 and cell.mean() >= 0.05)
    quality.update({"texture_fraction": float(textured.sum() / n_px), "texture_cells": cells,
                    "corner_error_px": fit.corner_std_px, "residual_grey": fit.sigma, "kept": fit.kept,
                    "models": {m: f.corner_std_px for m, f in fits.items()}})
    reasons = []
    if quality["texture_fraction"] < cfg.min_texture_fraction:
        reasons.append(f"textured mat {100 * quality['texture_fraction']:.1f}% of the picture "
                       f"< {100 * cfg.min_texture_fraction:.1f}%")
    if cells < cfg.min_texture_cells:
        reasons.append(f"texture in {cells} of 9 picture cells < {cfg.min_texture_cells}")
    if not fit.corner_std_px <= cfg.reference_max_error_mm * px_per_mm:
        reasons.append(f"corner precision {fit.corner_std_px / px_per_mm:.3f} mm > {cfg.reference_max_error_mm} mm")
    quality["reason"] = "; ".join(reasons)
    ok = not reasons
    # enough texture to fit (only the precision gate may fail): the mat warp is still the
    # better coordinate system than the sticks; its local residuals show where it is off
    quality["usable_texture"] = len(reasons) == int(not fit.corner_std_px <= cfg.reference_max_error_mm * px_per_mm)
    if quality["usable_texture"]:
        cells_res = _cell_residuals(hp_b, hp_a, fit.warp, ref, box_b, cfg)
        quality["mat_cells"] = cells_res
        quality["mat_residual_px"] = max((math.hypot(c[2], c[3]) for c in cells_res), default=None)
    return _MatFit(fit.warp, chosen, ok, quality)


def _textured(hp_b: np.ndarray, hp_a: np.ndarray, warp: np.ndarray, cfg: FineAlignConfig) -> np.ndarray:
    """Pixels whose texture is seen in both stills: the local mean (Gaussian, 2 px) of the
    product of the before and the aligned after gradients is at least
    ``texture_min_gradient`` squared (noise is independent in the two stills and averages out)."""
    h, w = hp_b.shape
    aligned = cv2.warpPerspective(hp_a, warp.astype(np.float32), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
    bx = cv2.Sobel(hp_b, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    by = cv2.Sobel(hp_b, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    ax = cv2.Sobel(aligned, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    ay = cv2.Sobel(aligned, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    energy = cv2.GaussianBlur(bx * ax + by * ay, (0, 0), 2.0)
    return energy >= cfg.texture_min_gradient ** 2


def _cell_residuals(
    hp_b: np.ndarray, hp_a: np.ndarray, warp: np.ndarray, ref: np.ndarray, box: tuple[int, int, int, int],
    cfg: FineAlignConfig,
) -> list[list[float]]:
    """Local translation of the mat left after the global fit, per cell of a 3x3 grid
    with at least ``cell_min_pixels`` reference pixels: ``[x, y, dx, dy]`` (cell centre and
    residual, px). The spread of these is the registration-error envelope (a camera tilt,
    the lens, cloth that was pulled)."""
    x0, y0, x1, y1 = box
    out: list[list[float]] = []
    for i in range(3):
        for j in range(3):
            cell = np.zeros_like(ref)
            cy0, cy1 = y0 + (y1 - y0) * i // 3, y0 + (y1 - y0) * (i + 1) // 3
            cx0, cx1 = x0 + (x1 - x0) * j // 3, x0 + (x1 - x0) * (j + 1) // 3
            cell[cy0:cy1, cx0:cx1] = ref[cy0:cy1, cx0:cx1]
            if cell.sum() < cfg.cell_min_pixels:
                continue
            xs, ys = _pixels(cell, cfg.robust_max_pixels // 4)
            centre = np.array([[(cx0 + cx1) / 2.0, (cy0 + cy1) / 2.0]])
            fit = _robust_lk(hp_b, hp_a, warp, xs, ys, "translation", cfg, centre)
            if fit is None:
                continue
            c = np.array([centre[0, 0], centre[0, 1], 1.0])
            p1, p2 = warp.astype(np.float64) @ c, fit.warp.astype(np.float64) @ c
            out.append([float(c[0]), float(c[1]), float(p2[0] / p2[2] - p1[0] / p1[2]),
                        float(p2[1] / p2[2] - p1[1] / p1[2])])
    return out


def residual_at(cells: list[list[float]] | None, point: Any) -> float | None:
    """Registration-error envelope (px) at ``point`` from the cell residuals
    (``quality['mat_cells']``): the larger of the residual of the nearest cell and a
    quadratic vector field fitted to all cells (a camera tilt leaves a residual that grows
    smoothly towards the picture border, also beyond the outer cell centres). With fewer
    than 6 cells: the largest cell residual."""
    if not cells:
        return None
    arr = np.asarray(cells, np.float64)
    mags = np.hypot(arr[:, 2], arr[:, 3])
    if len(arr) < 6:
        return float(mags.max())
    nearest = float(mags[int(np.argmin(np.hypot(arr[:, 0] - point[0], arr[:, 1] - point[1])))])
    cx, cy = arr[:, 0].mean(), arr[:, 1].mean()
    sx = max(float(np.ptp(arr[:, 0])), 1.0)
    sy = max(float(np.ptp(arr[:, 1])), 1.0)

    def basis(x: Any, y: Any) -> np.ndarray:
        u, v = (np.asarray(x, np.float64) - cx) / sx, (np.asarray(y, np.float64) - cy) / sy
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=-1)

    coef, *_ = np.linalg.lstsq(basis(arr[:, 0], arr[:, 1]), arr[:, 2:], rcond=None)
    fitted = basis(point[0], point[1]) @ coef
    return float(max(nearest, float(np.hypot(fitted[0], fitted[1]))))


def _stick_check(
    before: np.ndarray, after: np.ndarray, grey_b: np.ndarray, grey_a: np.ndarray, warp: np.ndarray,
    box_b: tuple[int, int, int, int], box_a: tuple[int, int, int, int], cfg: FineAlignConfig, px_per_mm: float,
    masks: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Common shift (px) of the stick pixels relative to the reference warp
    (``stick_shift_px``): robust (Tukey) translation on the pixels that are stick in both
    stills, so the majority of the sticks decides. Only directions the sticks constrain
    are reported (parallel sticks cannot show a shift along themselves). Small common
    shifts (a few px: cloth that slid, all sticks moved together) are what this checks;
    a single stick that moved far is left to the per-stick measurement."""
    shape = grey_b.shape
    mat_b, mat_a = masks if masks is not None else _mat_masks(before, after)
    h, w = shape
    a_in_b = cv2.warpPerspective((~mat_a).astype(np.uint8), warp.astype(np.float32), (w, h),
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0) > 0
    valid = _valid(box_b, box_a, warp, shape, cfg.border_margin_px) > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sticks = valid & (cv2.dilate(((~mat_b) & a_in_b).astype(np.uint8), k) > 0)
    if sticks.sum() < 100:
        return {"stick_shift_px": None}
    gb = cv2.GaussianBlur(grey_b, (0, 0), max(cfg.robust_blur_px, 1.5))
    ga = cv2.GaussianBlur(grey_a, (0, 0), max(cfg.robust_blur_px, 1.5))
    xs, ys = _pixels(sticks, cfg.robust_max_pixels)
    shift, directions = _constrained_translation(gb, ga, warp, xs, ys, cfg)
    return {"stick_shift_px": float(np.linalg.norm(shift)), "stick_shift_directions": directions}


def _constrained_translation(
    tmpl: np.ndarray, image: np.ndarray, warp: np.ndarray, xs: np.ndarray, ys: np.ndarray, cfg: FineAlignConfig,
    min_ratio: float = 0.2,
) -> tuple[np.ndarray, int]:
    """Robust (Tukey) Lucas-Kanade translation of ``image`` onto ``tmpl`` after ``warp``,
    updated only along the directions whose information is at least ``min_ratio`` of the
    strongest (along nearly parallel sticks nothing can be seen). Returns the shift (px)
    and the number of directions used."""
    w = warp.astype(np.float64)
    tv = tmpl[ys.astype(int), xs.astype(int)].astype(np.float64)
    gx_img = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    gy_img = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    den = w[2, 0] * xs + w[2, 1] * ys + w[2, 2]
    xw0 = (w[0, 0] * xs + w[0, 1] * ys + w[0, 2]) / den
    yw0 = (w[1, 0] * xs + w[1, 1] * ys + w[1, 2]) / den
    t = np.zeros(2)
    used = 0
    for _ in range(cfg.robust_iterations):
        xw, yw = xw0 + t[0], yw0 + t[1]
        iv = _sample(image, xw, yw)
        gx, gy = _sample(gx_img, xw, yw), _sample(gy_img, xw, yw)
        r = iv - tv
        sigma = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), cfg.robust_sigma_grey)
        u = r / (cfg.robust_tukey * sigma)
        wt = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        hess = np.array([[(wt * gx * gx).sum(), (wt * gx * gy).sum()], [(wt * gx * gy).sum(), (wt * gy * gy).sum()]])
        rhs = -np.array([(wt * gx * r).sum(), (wt * gy * r).sum()])
        vals, vecs = np.linalg.eigh(hess)
        if vals.max() <= 0:
            break
        keep = vals >= min_ratio * vals.max()
        used = int(keep.sum())
        delta = sum(vecs[:, i] * (vecs[:, i] @ rhs) / vals[i] for i in range(2) if keep[i])
        t = t + delta
        if np.abs(delta).max() < cfg.robust_stop_px:
            break
    return t, used


def _changed(grey_b: np.ndarray, grey_a: np.ndarray, warp: np.ndarray, cfg: FineAlignConfig,
             dilate: bool = True) -> np.ndarray:
    """uint8 mask of pixels whose grey value differs by more than ``change_level``
    after warping (dilated by ``change_dilate_px`` unless ``dilate`` is False)."""
    h, w = grey_b.shape
    aligned = cv2.warpPerspective(grey_a, warp.astype(np.float32), (w, h),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    changed = (np.abs(aligned - grey_b) > cfg.change_level).astype(np.uint8)
    if dilate and cfg.change_dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.change_dilate_px + 1,) * 2)
        changed = cv2.dilate(changed, k)
    return changed


def _stick_region(before: np.ndarray, cfg: FineAlignConfig, nonmat_mask: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask of the neighbourhood (``stick_region_px``) of the non-mat pixels."""
    from mikado.mat import estimate_mat, mat_mask  # local import: mat does not depend on align
    img = _u8(before)
    if nonmat_mask is None:
        nonmat_mask = ~mat_mask(img, estimate_mat(img))
    nonmat = nonmat_mask.astype(np.uint8)
    x0, y0, x1, y1 = _picture_box(img, cfg.letterbox_level)
    inside = np.zeros_like(nonmat)
    inside[y0:y1, x0:x1] = 1
    nonmat &= inside
    r = cfg.stick_region_px
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(nonmat, k) > 0


def _valid(
    box_b: tuple[int, int, int, int], box_a: tuple[int, int, int, int], warp: np.ndarray,
    shape: tuple[int, int], margin: int,
) -> np.ndarray:
    """uint8 mask (255 = valid) in before coordinates: inside the picture of the
    before-still and of the warped after-still, ``margin`` pixels away from both edges."""
    h, w = shape
    mb = np.zeros((h, w), np.uint8)
    mb[box_b[1]:box_b[3], box_b[0]:box_b[2]] = 255
    ma = np.zeros((h, w), np.uint8)
    ma[box_a[1]:box_a[3], box_a[0]:box_a[2]] = 255
    ma = cv2.warpPerspective(ma, warp.astype(np.float32), (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.bitwise_and(mb, ma)
    if margin > 0:
        valid = cv2.erode(np.pad(valid, 1), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))[1:-1, 1:-1]
    return valid


def _corner_disagreement(w1: np.ndarray, w2: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Largest distance between the images of the picture corners under two warps."""
    x0, y0, x1, y1 = box
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)[None]
    p1 = cv2.perspectiveTransform(corners, w1.astype(np.float64))[0]
    p2 = cv2.perspectiveTransform(corners, w2.astype(np.float64))[0]
    return float(np.linalg.norm(p1 - p2, axis=1).max())


def _phase_shift(grey_b: np.ndarray, grey_a: np.ndarray, blur_px: float) -> tuple[float, float]:
    """Translation start by phase correlation of the gradient magnitude (Hanning
    window). Gradients make the sticks dominate over the smooth shading of the
    mat; plain grey values fail on a nearly empty mat (clip 142552)."""
    def grad(g: np.ndarray) -> np.ndarray:
        g = cv2.GaussianBlur(np.ascontiguousarray(g, np.float32), (0, 0), blur_px)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    window = cv2.createHanningWindow((grey_b.shape[1], grey_b.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(grad(grey_b), grad(grey_a), window)
    return float(dx), float(dy)


def _ecc_pyramid(
    template: np.ndarray, image: np.ndarray, start: np.ndarray, mask: np.ndarray, cfg: FineAlignConfig,
    motion: int = cv2.MOTION_HOMOGRAPHY,
) -> tuple[np.ndarray, float] | None:
    """ECC homography coarse to fine (``ecc_levels`` levels, factor 2): the coarse
    levels capture larger shifts and the small zoom of a hand-held phone."""
    warp = start.astype(np.float32)
    levels = max(1, cfg.ecc_levels)
    result: tuple[np.ndarray, float] | None = None
    for level in reversed(range(levels)):
        f = 2.0 ** level
        s = np.diag([1.0 / f, 1.0 / f, 1.0]).astype(np.float32)
        s_inv = np.diag([f, f, 1.0]).astype(np.float32)
        if level > 0:
            size = (int(round(template.shape[1] / f)), int(round(template.shape[0] / f)))
            t = cv2.resize(template, size, interpolation=cv2.INTER_AREA)
            im = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            mk = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        else:
            t, im, mk = template, image, mask
        res = _ecc(t, im, s @ warp @ s_inv, mk, cfg, motion)
        if res is None:
            if level > 0:
                continue          # a coarse level may fail on little texture; try finer
            return None
        warp = s_inv @ res[0] @ s
        result = (warp, res[1])
    return result


def _ecc(
    template: np.ndarray, image: np.ndarray, start: np.ndarray, mask: np.ndarray, cfg: FineAlignConfig,
    motion: int = cv2.MOTION_HOMOGRAPHY,
) -> tuple[np.ndarray, float] | None:
    """One ECC run; warps are 3x3 in and out (rigid models use the top two rows)."""
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_iterations, cfg.ecc_epsilon)
    init = start.astype(np.float32).copy()
    if motion != cv2.MOTION_HOMOGRAPHY:
        init = np.ascontiguousarray(init[:2] / init[2, 2])
        if motion == cv2.MOTION_EUCLIDEAN:     # project the start onto a rotation
            a = init[:, :2]
            angle = np.arctan2(a[1, 0] - a[0, 1], a[0, 0] + a[1, 1])
            init[:, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    try:
        corr, warp = cv2.findTransformECC(template, image, init, motion, criteria, mask, cfg.ecc_gauss_size)
    except cv2.error as exc:
        logger.info("ECC did not converge: %s", str(exc).splitlines()[0][:120])
        return None
    if warp.shape[0] == 2:
        warp = np.vstack([warp, np.array([[0, 0, 1]], np.float32)])
    return warp, float(corr)


def _match_exposure(
    before: np.ndarray, aligned: np.ndarray, valid: np.ndarray, cfg: FineAlignConfig
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Per-channel ``before ~ gain * after + offset`` on the valid pixels; pixels that
    really changed are dropped as outliers (median absolute deviation)."""
    out = aligned.copy()
    params: list[tuple[float, float]] = []
    for c in range(3):
        b = before[..., c][valid].astype(np.float64)
        a = aligned[..., c][valid].astype(np.float64)
        keep = np.ones_like(a, bool)
        gain, offset = 1.0, 0.0
        for _ in range(cfg.exposure_iterations):
            if keep.sum() < 2:
                break
            gain, offset = np.polyfit(a[keep], b[keep], 1)
            r = b - (gain * a + offset)
            sigma = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-6
            keep = np.abs(r) <= cfg.exposure_outlier_sigma * sigma
        out[..., c] = aligned[..., c] * np.float32(gain) + np.float32(offset)
        params.append((float(gain), float(offset)))
    return out, params


def _correlation(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    x = a[valid].astype(np.float64)
    y = b[valid].astype(np.float64)
    if x.size < 2:
        return float("nan")
    x -= x.mean()
    y -= y.mean()
    return float((x @ y) / max(np.sqrt((x @ x) * (y @ y)), 1e-12))


def _picture_box(image: np.ndarray, level: int) -> tuple[int, int, int, int]:
    from mikado.mat import content_box  # local import: mat does not depend on align
    return content_box(_u8(image), level)


def _u8(image: np.ndarray) -> np.ndarray:
    return image if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)


def robust_homography(
    template: np.ndarray, image: np.ndarray, start: np.ndarray, mask: np.ndarray, cfg: "FineAlignConfig"
) -> tuple[np.ndarray, float] | None:
    """Robust Lucas-Kanade warp (forward additive, Tukey weights), coarse to fine.

    ``robust_model``: "similarity" (shift, rotation, zoom: a phone held roughly
    parallel to the table), "affine" or "homography". More freedom lets the
    warp bend locally around a lone stick that moved and hide it; the
    similarity cannot.

    Least-squares alignment (ECC) lets a minority of moved sticks pull the warp:
    with 8 degrees of freedom a homography can bend the picture locally and hide
    a stick that really moved. Here every residual is weighted with Tukey's
    biweight (scale from the median absolute residual), so pixels of a stick
    that moved get weight zero and the warp follows the majority. Grey gain and
    offset are re-fitted at each iteration (exposure differs between stills).

    ``start`` and the result map before-still coordinates to after-still
    coordinates (the ECC convention). Returns ``(warp, share of pixels kept)``
    or None when the system is singular.
    """
    warp = start.astype(np.float64).copy()
    warp /= warp[2, 2]
    levels = max(1, cfg.robust_levels)
    kept = 0.0
    for level in reversed(range(levels)):
        f = 2.0 ** level
        if level > 0:
            size = (int(round(template.shape[1] / f)), int(round(template.shape[0] / f)))
            t = cv2.resize(template, size, interpolation=cv2.INTER_AREA)
            im = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            mk = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        else:
            t, im, mk = template, image, mask
        s = np.diag([1.0 / f, 1.0 / f, 1.0])
        s_inv = np.diag([f, f, 1.0])
        w = s @ warp @ s_inv
        ys, xs = np.nonzero(mk)
        if len(xs) < 8:
            return None
        step = max(1, len(xs) // cfg.robust_max_pixels)
        xs, ys = xs[::step].astype(np.float64), ys[::step].astype(np.float64)
        tv = t[ys.astype(int), xs.astype(int)].astype(np.float64)
        smooth = cv2.GaussianBlur(im, (0, 0), cfg.robust_blur_px) if cfg.robust_blur_px > 0 else im
        gx_img = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
        gy_img = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
        tv_s = cv2.GaussianBlur(t, (0, 0), cfg.robust_blur_px)[ys.astype(int), xs.astype(int)].astype(np.float64) \
            if cfg.robust_blur_px > 0 else tv
        for _ in range(cfg.robust_iterations):
            den = w[2, 0] * xs + w[2, 1] * ys + w[2, 2]
            xw = (w[0, 0] * xs + w[0, 1] * ys + w[0, 2]) / den
            yw = (w[1, 0] * xs + w[1, 1] * ys + w[1, 2]) / den
            iv = _sample(smooth, xw, yw)
            gx = _sample(gx_img, xw, yw)
            gy = _sample(gy_img, xw, yw)
            gain, offset = np.polyfit(iv, tv_s, 1)
            r = gain * iv + offset - tv_s
            edge = np.hypot(gx, gy) >= cfg.robust_edge_gradient     # scale from edge pixels only
            re = r[edge] if edge.sum() >= 8 else r
            sigma = 1.4826 * np.median(np.abs(re - np.median(re))) + 1e-6
            if level == 0 and cfg.robust_sigma_grey > 0:
                sigma = cfg.robust_sigma_grey
            u = r / (cfg.robust_tukey * sigma)
            weight = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
            kept = float((weight > 0).mean())
            gx, gy = gain * gx, gain * gy
            jac = np.stack([
                gx * xs / den, gx * ys / den, gx / den,
                gy * xs / den, gy * ys / den, gy / den,
                -(gx * xw + gy * yw) * xs / den, -(gx * xw + gy * yw) * ys / den,
            ], axis=1)
            if cfg.robust_model == "similarity":      # (1+a) x - b y + tx, b x + (1+a) y + ty
                jac = np.stack([jac[:, 0] + jac[:, 4], jac[:, 3] - jac[:, 1], jac[:, 2], jac[:, 5]], axis=1)
            elif cfg.robust_model == "affine":
                jac = jac[:, :6]
            norm = np.sqrt((jac ** 2 * weight[:, None]).sum(axis=0)) + 1e-12   # column scaling
            jn = jac / norm
            jw = jn * weight[:, None]
            hess = jw.T @ jn
            if np.linalg.cond(hess) > cfg.robust_max_condition:
                return None
            delta = np.linalg.solve(hess, -(jw.T @ r)) / norm
            if len(delta) == 4:
                a, b, tx, ty = delta
                delta = np.array([a, -b, tx, b, a, ty, 0.0, 0.0])
            elif len(delta) == 6:
                delta = np.concatenate([delta, [0.0, 0.0]])
            w = w + np.array([[delta[0], delta[1], delta[2]], [delta[3], delta[4], delta[5]], [delta[6], delta[7], 0.0]])
            w /= w[2, 2]
            if np.abs(delta[[2, 5]]).max() < cfg.robust_stop_px and np.abs(delta[[0, 1, 3, 4]]).max() < cfg.robust_stop_px / max(t.shape):
                break
        warp = s_inv @ w @ s
        warp /= warp[2, 2]
    return warp.astype(np.float32), kept


def _sample(image: np.ndarray, xs: np.ndarray, ys: np.ndarray, width: int = 1024) -> np.ndarray:
    """Bilinear samples at arbitrary points (remap needs maps smaller than 32767 per side)."""
    n = len(xs)
    rows = -(-n // width)
    mx = np.zeros(rows * width, np.float32)
    my = np.zeros(rows * width, np.float32)
    mx[:n], my[:n] = xs, ys
    out = cv2.remap(image, mx.reshape(rows, width), my.reshape(rows, width), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1)[:n].astype(np.float64)
