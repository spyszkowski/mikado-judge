"""Shared test helper functions (not fixtures — importable directly)."""

from __future__ import annotations

import numpy as np

from mikado.detect import Stick
from mikado.utils import obb_to_corners


def make_stick(
    cx: float = 100.0,
    cy: float = 100.0,
    w: float = 80.0,
    h: float = 6.0,
    angle_deg: float = 0.0,
    class_id: int = 0,
    confidence: float = 0.9,
    class_name: str = "mikado",
) -> Stick:
    """Create a Stick at the given position and orientation."""
    corners = obb_to_corners(cx, cy, w, h, angle_deg)
    return Stick(corners=corners, class_id=class_id, confidence=confidence, class_name=class_name)


# ---------------------------------------------------------------------------
# Synthetic colour renderer: sticks on a shaded mat with exact ground truth.
# Geometry follows /tmp/mikado-review/exp/e8_edge_sim.py (`render`): Gaussian
# PSF edges, cylinder shading, painted tips, sensor noise.
# ---------------------------------------------------------------------------

from dataclasses import dataclass  # noqa: E402
import math  # noqa: E402

from scipy.special import ndtr  # noqa: E402

PX_PER_MM = 4.0
STICK_LENGTH_MM = 180.0
STICK_WIDTH_MM = 3.0
TIP_LENGTH_MM = 23.0

MAT_BGR = (156.0, 159.0, 1.0)          # saturated green-cyan cloth, sRGB (1, 159, 156)
WOOD_BGR = (178.0, 214.0, 232.0)       # near-white wood
TIP_BGR = {
    "blue": (150.0, 80.0, 25.0),       # saturated blue
    "red": (175.0, 135.0, 240.0),      # pink
    "yellow": (70.0, 175.0, 215.0),    # ochre
    "green": (190.0, 222.0, 196.0),    # very pale mint
}
CLASS_IDS = {"blue": 1, "red": 2, "yellow": 3, "green": 4}
CLASS_NAMES = {0: "mikado", 1: "blue", 2: "red", 3: "yellow", 4: "green"}


@dataclass
class SceneStick:
    """Ground truth of one rendered stick (end points in pixels, tip colour)."""

    p1: np.ndarray
    p2: np.ndarray
    colour: str = "yellow"

    @classmethod
    def at(cls, cx: float, cy: float, angle_deg: float, colour: str = "yellow",
           px_per_mm: float = PX_PER_MM, length_mm: float = STICK_LENGTH_MM) -> "SceneStick":
        half = length_mm * px_per_mm / 2.0
        u = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
        c = np.array([cx, cy], dtype=np.float64)
        return cls(c - u * half, c + u * half, colour)

    def as_stick(self, px_per_mm: float = PX_PER_MM, confidence: float = 1.0) -> Stick:
        return Stick.from_line(self.p1, self.p2, STICK_WIDTH_MM * px_per_mm,
                               class_id=CLASS_IDS[self.colour], confidence=confidence,
                               class_name=self.colour)


def render_mat(height: int, width: int, seed: int = 0) -> np.ndarray:
    """Mat with soft shading: a smooth brightness field plus a desaturated sheen patch."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn, xn = yy / height, xx / width
    phase = rng.uniform(0, math.pi)
    gain = 0.85 + 0.2 * np.sin(math.pi * xn + phase) * np.cos(0.7 * math.pi * yn) - 0.15 * (yn - 0.5)
    sheen_c = rng.uniform(0.2, 0.8, size=2)
    sheen = 45.0 * np.exp(-(((xn - sheen_c[0]) / 0.15) ** 2 + ((yn - sheen_c[1]) / 0.1) ** 2))
    img = np.empty((height, width, 3), np.float32)
    for c in range(3):
        img[..., c] = MAT_BGR[c] * gain + sheen
    return img


def render_scene(
    sticks: list[SceneStick],
    height: int = 900,
    width: int = 900,
    px_per_mm: float = PX_PER_MM,
    psf_px: float = 1.0,
    noise: float = 2.0,
    seed: int = 0,
) -> np.ndarray:
    """Render sticks (list order = z order, later on top) over a shaded mat.

    Returns a uint8 BGR image. Sticks may extend beyond the image (cut by the border).
    """
    rng = np.random.default_rng(seed)
    img = render_mat(height, width, seed)
    w_px, tip_px = STICK_WIDTH_MM * px_per_mm, TIP_LENGTH_MM * px_per_mm
    wood = np.array(WOOD_BGR, np.float32)
    for st in sticks:
        p1, p2 = np.asarray(st.p1, float), np.asarray(st.p2, float)
        length = float(np.linalg.norm(p2 - p1))
        u = (p2 - p1) / length
        centre = (p1 + p2) / 2.0
        margin = w_px + 4 * psf_px
        x0 = max(0, int(min(p1[0], p2[0]) - margin)); x1 = min(width, int(max(p1[0], p2[0]) + margin) + 1)
        y0 = max(0, int(min(p1[1], p2[1]) - margin)); y1 = min(height, int(max(p1[1], p2[1]) + margin) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xs - centre[0], ys - centre[1]
        s = dx * u[0] + dy * u[1]
        d = -dx * u[1] + dy * u[0]
        alpha = (ndtr((d + w_px / 2) / psf_px) - ndtr((d - w_px / 2) / psf_px)) * \
                (ndtr((s + length / 2) / psf_px) - ndtr((s - length / 2) / psf_px))
        shade = 1.0 - 0.15 * np.clip(2 * d / w_px, -1, 1) ** 2
        paint = ndtr((np.abs(s) - (length / 2 - tip_px)) / psf_px)[..., None]
        colour = (wood * (1 - paint) + np.array(TIP_BGR[st.colour], np.float32) * paint) * shade[..., None]
        a = alpha[..., None].astype(np.float32)
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + colour * a
    img += rng.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def perturb(stick: SceneStick, shorten: float = 0.0, rotate_deg: float = 0.0,
            shift_px: float = 0.0, px_per_mm: float = PX_PER_MM, confidence: float = 0.5,
            class_id: int = 0, class_name: str = "item") -> Stick:
    """A detector-like proposal: the true stick shortened by a fraction, rotated
    about its centre and shifted sideways."""
    c = (stick.p1 + stick.p2) / 2.0
    v = stick.p2 - stick.p1
    half = np.linalg.norm(v) * (1.0 - shorten) / 2.0
    ang = math.atan2(v[1], v[0]) + math.radians(rotate_deg)
    u = np.array([math.cos(ang), math.sin(ang)])
    n = np.array([-u[1], u[0]])
    c = c + n * shift_px
    return Stick.from_line(c - u * half, c + u * half, STICK_WIDTH_MM * px_per_mm,
                           class_id=class_id, confidence=confidence, class_name=class_name)
