"""Frame alignment: sub-pixel alignment of two stills (``align_stills``, used by the
turn judge) and ORB features + homography (``FrameAligner``, its fallback start)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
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
        correlation: ECC correlation coefficient of the final pass (1 = identical).
        valid_mask: True where both stills have picture data (not letterbox, not
            the empty border left by the warp).
        ok: False when the correlation is below ``min_correlation``: the turn is
            not judged.
        method: How the start of the ECC was found ("phase", "orb") or "orb only".
        exposure: Per-channel (gain, offset) applied to the after-still.
    """

    aligned_after: np.ndarray
    homography: np.ndarray
    correlation: float
    valid_mask: np.ndarray
    ok: bool
    method: str = "phase"
    exposure: list[tuple[float, float]] | None = None


def align_stills(
    before_bgr: np.ndarray, after_bgr: np.ndarray, config: dict[str, Any] | FineAlignConfig | None = None
) -> StillAlignment:
    """Sub-pixel warp of the after-still onto the before-still.

    1. Start: phase correlation of the gradient images (the camera mostly shifts).
    2. ECC with a rigid model (rotation + shift), coarse to fine, on the whole
       picture (a homography straight away can run off on a nearly empty mat).
    3. Robust refinement (``robust_homography``): affine Lucas-Kanade with Tukey
       weights on the neighbourhood of the sticks of the before-still. It adds
       the zoom of a hand-held phone and follows the majority of the sticks: a
       stick that moved, the taken stick and cloth the hand touched get weight
       zero instead of pulling the warp (least squares would hide a moved stick).
       The refinement is rejected when it moves a picture corner more than
       ``max_homography_px`` from the rigid fit (too few sticks to constrain it).
    4. When ECC does not converge, the ORB + RANSAC homography of ``FrameAligner``
       is used as the start instead (and alone if everything else fails).
    5. Exposure: per-channel gain and offset that map the aligned after-still to
       the before-still, fitted robustly on the valid pixels.

    ``correlation`` is the correlation coefficient of the two grey stills over
    the valid pixels that did not change by more than ``change_level``.
    """
    cfg = config if isinstance(config, FineAlignConfig) else FineAlignConfig.from_config(config or {})
    before = np.asarray(before_bgr, np.float32)
    after = np.asarray(after_bgr, np.float32)
    h, w = before.shape[:2]
    shape = (h, w)
    grey_b = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    grey_a = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    box_b = _picture_box(before, cfg.letterbox_level)
    box_a = _picture_box(after, cfg.letterbox_level)
    x0, y0, x1, y1 = box_b

    dx, dy = _phase_shift(grey_b[y0:y1, x0:x1], grey_a[y0:y1, x0:x1], cfg.phase_blur_px)
    warp = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float32)
    method = "phase"
    rigid = _ecc_pyramid(grey_b, grey_a, warp, _valid(box_b, box_a, warp, shape, cfg.border_margin_px),
                         cfg, cv2.MOTION_EUCLIDEAN)
    if rigid is None:
        orb = FrameAligner(min_features=4).align(_u8(before), _u8(after))
        warp = np.linalg.inv(orb.homography).astype(np.float32)
        method = "orb"
        rigid = _ecc_pyramid(grey_b, grey_a, warp, _valid(box_b, box_a, warp, shape, cfg.border_margin_px),
                             cfg, cv2.MOTION_HOMOGRAPHY)
    if rigid is not None:
        warp = rigid[0]
        method += "+ecc rigid"
        region = _valid(box_b, box_a, warp, shape, cfg.border_margin_px)
        region[~_stick_region(before, cfg)] = 0
        if region.sum() >= cfg.min_stick_fraction * region.size * 255:
            robust = robust_homography(grey_b, grey_a, warp, region, cfg)
            if robust is not None and _corner_disagreement(warp, robust[0], box_b) <= cfg.max_homography_px:
                warp = robust[0]
                method += f"+robust {cfg.robust_model}"
                logger.debug("robust refinement kept %.1f%% of the stick pixels", 100 * robust[1])
            else:
                logger.info("robust refinement rejected; keeping the rigid fit")
    else:
        method += " only"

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
    return StillAlignment(aligned, homography, float(corr), valid, ok, method, exposure)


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


def _stick_region(before: np.ndarray, cfg: FineAlignConfig) -> np.ndarray:
    """Boolean mask of the neighbourhood (``stick_region_px``) of the non-mat pixels."""
    from mikado.mat import estimate_mat, mat_mask  # local import: mat does not depend on align
    img = _u8(before)
    nonmat = (~mat_mask(img, estimate_mat(img))).astype(np.uint8)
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
