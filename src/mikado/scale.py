"""The camera scale (px/mm) before anything is measured: one source for every component.

The hand test, the alignment (mask guards, search ranges), the first pass of the taken
stick (scale bootstrap) and the fallback of the judge all use ``capture_scale``:

1. ``scale.px_per_mm`` of the configuration (the camera profile), when set;
2. else ``scale.assumed_px_per_mm``, checked against a guess from the still itself: the
   median width of the stick-like (not mat) structures divided by ``sticks.width_mm``
   (``stick_width_scale``; the masks include blur and shadow, so it reads up to about a
   third high: an order of magnitude only). When the two differ by more than a factor of
   ``_MAX_GUESS_RATIO`` the assumed scale does not fit this camera and the guess is used
   (reported as such): a 6 px/mm camera with the 2 px/mm default is then not measured as
   if the sticks were three times as wide.

The per-turn measured scale (stick lengths, ``mikado.change.estimate_scale``) replaces it
for the millimetres of the verdict when available.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from mikado.mat import MatConfig, estimate_mat, mat_mask

DEFAULT_ASSUMED_PX_PER_MM = 2.0
# fewer ridge pixels than this: no guess (a still without sticks)
_MIN_RIDGE_PIXELS = 200
# ridges narrower than this (px) are specks, not sticks
_MIN_WIDTH_PX = 3.0
# the assumed scale is kept while the stick-width guess is within this factor of it
_MAX_GUESS_RATIO = 2.0


def configured_px_per_mm(config: dict[str, Any]) -> float | None:
    """``scale.px_per_mm`` (None when not set)."""
    value = (config.get("scale") or {}).get("px_per_mm")
    return float(value) if value else None


def assumed_px_per_mm(config: dict[str, Any]) -> float:
    """``scale.assumed_px_per_mm``: the camera scale when nothing better is known."""
    return float((config.get("scale") or {}).get("assumed_px_per_mm", DEFAULT_ASSUMED_PX_PER_MM))


def stick_width_scale(nonmat: np.ndarray, width_mm: float,
                      box: tuple[int, int, int, int] | None = None) -> float | None:
    """px/mm from the typical width of the not-mat structures inside ``box`` (the picture
    without letterbox bars): twice the median distance transform on their ridges (centre
    lines), over ``width_mm``. Specks narrower than ``_MIN_WIDTH_PX`` are left out."""
    mask = np.ascontiguousarray(nonmat, np.uint8)
    if box is not None:
        x0, y0, x1, y1 = box
        mask = np.ascontiguousarray(mask[y0:y1, x0:x1])
    if mask.sum() < _MIN_RIDGE_PIXELS:
        return None
    dt = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (2.0 * dt >= _MIN_WIDTH_PX)
    if ridge.sum() < _MIN_RIDGE_PIXELS:
        return None
    return float(2.0 * np.median(dt[ridge])) / width_mm


def capture_scale(config: dict[str, Any], image_bgr: np.ndarray | None = None) -> tuple[float, str]:
    """``(px_per_mm, source)`` known before measuring (see module docstring)."""
    configured = configured_px_per_mm(config)
    if configured:
        return configured, "config scale.px_per_mm"
    assumed = assumed_px_per_mm(config)
    if image_bgr is not None:
        img = np.clip(np.asarray(image_bgr), 0, 255).astype(np.uint8)
        model = estimate_mat(img, MatConfig.from_config(config))
        if model.suitable:
            width_mm = float((config.get("sticks") or {}).get("width_mm", 3.0))
            guess = stick_width_scale(~mat_mask(img, model), width_mm, model.content_box)
            if guess is not None and not 1.0 / _MAX_GUESS_RATIO <= guess / assumed <= _MAX_GUESS_RATIO:
                return guess, (f"stick width guess (the assumed {assumed:g} px/mm does not fit this camera; "
                               f"set scale.px_per_mm)")
    return assumed, "assumed (scale.assumed_px_per_mm)"
