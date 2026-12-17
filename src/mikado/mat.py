"""Colour model of the playing surface (the mat).

The mat is a plain, strongly coloured cloth; the sticks are near-white wood with
painted tips. A pixel is classified as mat by its *chromaticity*
``(a*, b*) / L*`` (CIELAB chroma divided by lightness). Dividing by lightness
makes the feature stable under shading: dark folds and bright areas of the
cloth keep their chromaticity, while white wood and every tip colour stay far
away from it. The mat colour still drifts slowly across the frame (lighting,
white balance, sheen), so the model keeps a coarse grid of local mat colours.

The model is estimated per frame, so it adapts to other cloths and cameras; the
only assumption is that the mat is the dominant colour of the frame.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Scale of OpenCV's 8-bit CIELAB encoding: L* = L8 * 100 / 255, a* = a8 - 128.
_LAB8_L_SCALE = 100.0 / 255.0
_LAB8_AB_OFFSET = 128.0
# Histogram used to find the dominant chromaticity (range and bin size in
# chromaticity units; real values stay well inside +-2).
_HIST_RANGE = 2.0
_HIST_BIN = 0.02


@dataclass
class MatConfig:
    """Tunable parameters of the mat model (``mat`` section of judge.yaml)."""

    lightness_floor: float = 20.0
    dark_lightness: float = 30.0
    max_distance: float = 0.3
    max_hue_distance: float = 0.2
    grid_cells: int = 12
    estimate_width: int = 640
    iterations: int = 4
    min_cell_fraction: float = 0.25
    letterbox_level: int = 16
    min_chroma: float = 0.3

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MatConfig":
        """Read the ``mat`` section of a judge.yaml dict (missing keys keep defaults)."""
        section = config.get("mat", {}) or {}
        known = {k: v for k, v in section.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class MatModel:
    """Estimated mat colour of one frame.

    Attributes:
        centre: Dominant mat chromaticity ``(a*/L*, b*/L*)`` of the whole frame.
        local_centres: (rows, cols, 2) grid of local mat chromaticities that
            covers the content box.
        max_distance: Tolerance along the mat colour (towards / away from white).
        max_hue_distance: Tolerance across the mat colour (change of hue).
        lightness_floor: L* used instead of smaller values when dividing.
        dark_lightness: Below this L* the tolerances grow as ``dark_lightness / L*``
            (the chromaticity of dark pixels, e.g. shadows, is noisy and quantised).
        content_box: ``(x0, y0, x1, y1)`` (end exclusive) of the picture area;
            black letterbox bars of video frames lie outside it.
        suitable: False when the mat has too little colour (chroma below
            ``min_chroma``: grey, beige): the sticks cannot be told from it, and no
            pixel is classified as mat; ``reason`` says why.
    """

    centre: np.ndarray
    local_centres: np.ndarray
    max_distance: float
    max_hue_distance: float
    lightness_floor: float
    dark_lightness: float
    content_box: tuple[int, int, int, int]
    suitable: bool = True
    reason: str = ""


def chromaticity(
    image_bgr: np.ndarray, lightness_floor: float, dark_lightness: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel chromaticity ``(a*, b*) / max(L*, lightness_floor)`` (H, W, 2) and
    the tolerance factor ``max(1, dark_lightness / max(L*, lightness_floor))`` (H, W)."""
    lab = cv2.cvtColor(_to_uint8(image_bgr), cv2.COLOR_BGR2LAB)
    lightness = lab[..., 0].astype(np.float32) * np.float32(_LAB8_L_SCALE)
    denom = np.maximum(lightness, np.float32(lightness_floor))
    feat = lab[..., 1:].astype(np.float32) - np.float32(_LAB8_AB_OFFSET)
    feat /= denom[..., None]
    tolerance = np.maximum(np.float32(dark_lightness) / denom, np.float32(1.0))
    return feat, tolerance


def estimate_mat(image_bgr: np.ndarray, config: MatConfig | None = None) -> MatModel:
    """Estimate the mat colour model of one frame.

    The global mat colour is the peak of the chromaticity histogram (the mat is
    the dominant colour). The local colours are then refined a few times: each
    grid cell takes the median chromaticity of its pixels that are currently
    classified as mat; cells with too little mat (dense piles, a hand) keep the
    global colour.
    """
    cfg = config or MatConfig()
    box = content_box(image_bgr, cfg.letterbox_level)
    x0, y0, x1, y1 = box
    content = image_bgr[y0:y1, x0:x1]
    small = _downsample(content, cfg.estimate_width)
    feat, tolerance = chromaticity(small, cfg.lightness_floor, cfg.dark_lightness)

    centre = _dominant_chromaticity(feat.reshape(-1, 2), cfg.max_distance)
    rows, cols = _grid_shape(feat.shape[:2], cfg.grid_cells)
    local = np.broadcast_to(centre, (rows, cols, 2)).astype(np.float32).copy()
    for _ in range(cfg.iterations):
        dist = _normalised_distance(
            feat, _upsample_grid(local, feat.shape[:2]), cfg.max_distance, cfg.max_hue_distance
        ) / tolerance
        local = _cell_medians(feat, dist <= 1.0, local, centre, cfg.min_cell_fraction)

    logger.debug("Mat centre %s, grid %dx%d, content box %s", centre, rows, cols, box)
    chroma = float(np.hypot(centre[0], centre[1]))
    suitable = chroma >= cfg.min_chroma
    reason = "" if suitable else (f"the mat has too little colour (chroma {chroma:.2f} < {cfg.min_chroma}): "
                                  f"the sticks cannot be told from it")
    if not suitable:
        logger.warning("Unsuitable mat: %s", reason)
    return MatModel(
        suitable=suitable,
        reason=reason,
        centre=centre,
        local_centres=local,
        max_distance=cfg.max_distance,
        max_hue_distance=cfg.max_hue_distance,
        lightness_floor=cfg.lightness_floor,
        dark_lightness=cfg.dark_lightness,
        content_box=box,
    )


def mat_distance(image_bgr: np.ndarray, model: MatModel) -> np.ndarray:
    """Normalised chromaticity distance of every pixel from the local mat colour
    (<= 1 means mat). Pixels outside the content box get a large value."""
    h, w = image_bgr.shape[:2]
    out = np.full((h, w), np.float32(1e3), dtype=np.float32)
    if not model.suitable:
        return out                      # nothing is classified as mat (see MatModel.suitable)
    x0, y0, x1, y1 = model.content_box
    feat, tolerance = chromaticity(image_bgr[y0:y1, x0:x1], model.lightness_floor, model.dark_lightness)
    local = _upsample_grid(model.local_centres, feat.shape[:2])
    out[y0:y1, x0:x1] = _normalised_distance(feat, local, model.max_distance, model.max_hue_distance) / tolerance
    return out


def mat_mask(image_bgr: np.ndarray, model: MatModel) -> np.ndarray:
    """Boolean (H, W) mask, True where the pixel is mat (nowhere on an unsuitable mat)."""
    return mat_distance(image_bgr, model) <= 1.0


def content_box(image_bgr: np.ndarray, letterbox_level: int) -> tuple[int, int, int, int]:
    """Bounding box ``(x0, y0, x1, y1)`` of the picture without black letterbox bars.

    A row or column belongs to a bar when almost all of its pixels (99%) are at
    or below ``letterbox_level`` in every channel.
    """
    img = _to_uint8(image_bgr)
    brightness = img.max(axis=2)
    rows_on = np.percentile(brightness, 99, axis=1) > letterbox_level
    cols_on = np.percentile(brightness, 99, axis=0) > letterbox_level
    if not rows_on.any() or not cols_on.any():
        return 0, 0, img.shape[1], img.shape[0]
    ys = np.flatnonzero(rows_on)
    xs = np.flatnonzero(cols_on)
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _normalised_distance(
    feat: np.ndarray, local: np.ndarray, max_distance: float, max_hue_distance: float
) -> np.ndarray:
    """Distance of each chromaticity from the local mat colour (1 = mat limit).

    The offset is split into a part along the mat colour (saturation: sheen and
    folds move the mat towards or away from white) and a part across it (a change
    of hue, e.g. the glossy highlight of a blue tip); each has its own tolerance.
    """
    da = feat[..., 0] - local[..., 0]
    db = feat[..., 1] - local[..., 1]
    norm = cv2.magnitude(np.ascontiguousarray(local[..., 0]), np.ascontiguousarray(local[..., 1]))
    norm += np.float32(1e-6)
    ua, ub = local[..., 0] / norm, local[..., 1] / norm
    radial = (da * ua + db * ub) / np.float32(max_distance)
    across = (db * ua - da * ub) / np.float32(max_hue_distance)
    return cv2.magnitude(radial.astype(np.float32), across.astype(np.float32))


def _to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    return np.clip(image, 0, 255).astype(np.uint8)


def _downsample(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= width:
        return image
    height = max(1, int(round(h * width / w)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _dominant_chromaticity(samples: np.ndarray, radius: float) -> np.ndarray:
    """Peak of the 2-D chromaticity histogram, refined by a mean shift with ``radius``."""
    bins = int(2 * _HIST_RANGE / _HIST_BIN)
    hist, edges_a, edges_b = np.histogram2d(
        samples[:, 0], samples[:, 1], bins=bins, range=[[-_HIST_RANGE, _HIST_RANGE]] * 2
    )
    hist = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), 2.0)
    ia, ib = np.unravel_index(int(np.argmax(hist)), hist.shape)
    centre = np.array([(edges_a[ia] + edges_a[ia + 1]) / 2, (edges_b[ib] + edges_b[ib + 1]) / 2])
    for _ in range(10):
        near = samples[np.linalg.norm(samples - centre, axis=1) <= radius]
        if len(near) == 0:
            break
        new = np.median(near, axis=0)
        if np.allclose(new, centre, atol=1e-4):
            break
        centre = new
    return centre.astype(np.float32)


def _grid_shape(shape: tuple[int, int], cells_long_side: int) -> tuple[int, int]:
    h, w = shape
    cell = max(h, w) / max(cells_long_side, 1)
    return max(1, int(round(h / cell))), max(1, int(round(w / cell)))


def _upsample_grid(grid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear interpolation of a (rows, cols, 2) grid of cell centres to (h, w, 2)."""
    h, w = shape
    rows, cols = grid.shape[:2]
    if rows == 1 and cols == 1:
        return np.broadcast_to(grid[0, 0], (h, w, 2))
    # cv2.resize maps cell centres to pixel centres, which is what we want.
    return cv2.resize(grid.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def _cell_medians(
    feat: np.ndarray,
    is_mat: np.ndarray,
    previous: np.ndarray,
    centre: np.ndarray,
    min_fraction: float,
) -> np.ndarray:
    """Median mat chromaticity per grid cell; cells with too little mat use ``centre``."""
    rows, cols = previous.shape[:2]
    h, w = feat.shape[:2]
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    out = previous.copy()
    for r in range(rows):
        for c in range(cols):
            cell_mask = is_mat[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            if cell_mask.size == 0 or cell_mask.mean() < min_fraction:
                out[r, c] = centre
                continue
            values = feat[ys[r]:ys[r + 1], xs[c]:xs[c + 1]][cell_mask]
            out[r, c] = np.median(values, axis=0)
    return out
