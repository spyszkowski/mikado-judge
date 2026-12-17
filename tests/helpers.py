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

import cv2  # noqa: E402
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


MAT_TEXTURE = 3.0                      # grey-level spread of the cloth texture (fibres, small folds)


def mat_texture(height: int, width: int, seed: int = 0, amplitude: float = MAT_TEXTURE) -> np.ndarray:
    """Static cloth texture (relative brightness, about ``amplitude`` grey levels on the
    mat): fine fibres (1.2 px) plus soft folds (6 px). Zero when ``amplitude`` is 0."""
    if amplitude <= 0:
        return np.zeros((height, width), np.float32)
    rng = np.random.default_rng(10_000 + seed)
    fine = cv2.GaussianBlur(rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 1.2)
    folds = cv2.GaussianBlur(rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 6.0)
    tex = fine / (fine.std() + 1e-9) + 0.7 * folds / (folds.std() + 1e-9)
    return (tex / tex.std() * amplitude / 150.0).astype(np.float32)


def render_mat(height: int, width: int, seed: int = 0, texture: float = MAT_TEXTURE) -> np.ndarray:
    """Mat with soft shading: a smooth brightness field, a desaturated sheen patch and a
    static cloth texture of about ``texture`` grey levels (0: a mat without texture)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn, xn = yy / height, xx / width
    phase = rng.uniform(0, math.pi)
    gain = 0.85 + 0.2 * np.sin(math.pi * xn + phase) * np.cos(0.7 * math.pi * yn) - 0.15 * (yn - 0.5)
    gain = gain + mat_texture(height, width, seed, texture)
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
    texture: float = MAT_TEXTURE,
) -> np.ndarray:
    """Render sticks (list order = z order, later on top) over a shaded mat.

    Returns a uint8 BGR image. Sticks may extend beyond the image (cut by the border).
    """
    rng = np.random.default_rng(seed)
    img = render_mat(height, width, seed, texture)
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


# ---------------------------------------------------------------------------
# Stills of a turn for the pixel-based judge: camera motion, exposure, a hand.
# ---------------------------------------------------------------------------

import cv2  # noqa: E402

VIDEO_PX_PER_MM = 2.0                  # scale of the real clips
SKIN_BGR = (120.0, 150.0, 205.0)


def camera_matrix(shift: tuple[float, float] = (0.0, 0.0), angle_deg: float = 0.0,
                  centre: tuple[float, float] = (450.0, 280.0)) -> np.ndarray:
    """3x3 map from scene to image: rotation about ``centre`` then a shift."""
    m = np.vstack([cv2.getRotationMatrix2D(centre, angle_deg, 1.0), [0.0, 0.0, 1.0]])
    m[:2, 2] += shift
    return m


def render_still(
    sticks: list[SceneStick],
    camera: np.ndarray | None = None,
    height: int = 560,
    width: int = 900,
    px_per_mm: float = VIDEO_PX_PER_MM,
    noise: float = 1.0,
    seed: int = 0,
    mat_seed: int = 7,
    gain: float = 1.0,
    offset: float = 0.0,
    shading: tuple[float, float, float, float] | None = None,
    hand: tuple[float, float, float] | None = None,
    texture: float = MAT_TEXTURE,
) -> np.ndarray:
    """A float32 still (like an average of frames) of ``sticks`` on the mat.

    ``camera`` (3x3, scene -> image) moves the whole picture like a hand-held
    phone; ``gain``/``offset`` change the exposure; ``shading = (x, y, sigma_px,
    amplitude)`` adds a local brightness bump on the picture (cloth shading);
    ``hand = (x, y, radius_px)`` draws a skin-coloured disc (a hand).
    The mat is the same for every ``mat_seed``; the noise depends on ``seed``.
    """
    img = render_scene(sticks, height, width, px_per_mm, noise=0.0, seed=mat_seed,
                       texture=texture).astype(np.float32)
    if camera is not None:
        img = cv2.warpPerspective(img, np.asarray(camera, np.float64), (width, height), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REFLECT)
    if shading is not None:
        x, y, sigma, amplitude = shading
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        img += (amplitude * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)))[..., None]
    if hand is not None:
        x, y, r = hand
        cv2.circle(img, (int(x), int(y)), int(r), SKIN_BGR, -1, cv2.LINE_AA)
    img = img * gain + offset
    img += np.random.default_rng(seed).normal(0.0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.float32)


def tilt_matrix(tilt_x_deg: float, tilt_y_deg: float, focal_px: float,
                centre: tuple[float, float] = (450.0, 280.0)) -> np.ndarray:
    """3x3 homography of a camera that turns about its own centre (a tilt of the phone):
    ``K R K^-1`` with focal length ``focal_px``; the picture centre moves by about
    ``focal_px * angle`` and the outer parts by more."""
    ax, ay = np.radians(tilt_x_deg), np.radians(tilt_y_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    k = np.array([[focal_px, 0, centre[0]], [0, focal_px, centre[1]], [0, 0, 1.0]])
    return k @ ry @ rx @ np.linalg.inv(k)


def shifted(stick: SceneStick, mm: float, px_per_mm: float = VIDEO_PX_PER_MM) -> SceneStick:
    """The stick moved sideways (perpendicular to its axis) by ``mm``."""
    u = stick.p2 - stick.p1
    n = np.array([-u[1], u[0]]) / np.linalg.norm(u)
    return SceneStick(stick.p1 + n * mm * px_per_mm, stick.p2 + n * mm * px_per_mm, stick.colour)


def distance_to_line(point: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """Distance of ``point`` from the infinite line through ``p1`` and ``p2``."""
    u = (p2 - p1) / np.linalg.norm(p2 - p1)
    d = np.asarray(point, float) - p1
    return float(abs(d[0] * u[1] - d[1] * u[0]))
