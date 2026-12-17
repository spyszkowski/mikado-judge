"""Stick colour from the painted tips.

The colour class of a stick is read from the pixels at full resolution: the
CIELAB colour of a tip window minus the colour of the stick body (the
difference cancels lighting and white balance), taken from the more colourful
of the two tips (the other may be hidden or pale). A tip window that another
stick crosses is not used. Classification is nearest class centre with a
per-class spread, using references fitted on labelled photos
(``scripts/fit_colours.py`` -> ``configs/colours.yaml``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from mikado.detect import UNKNOWN_CLASS_ID, UNKNOWN_CLASS_NAME, Stick

logger = logging.getLogger(__name__)

# Sampling step inside the strip along and across the stick, in pixels.
STRIP_STEP_PX = 1.0
# OpenCV 8-bit Lab encoding.
_LAB8_L_SCALE = 100.0 / 255.0
_LAB8_AB_OFFSET = 128.0
FEATURE_NAMES = ("da", "db", "dL")


@dataclass
class ColourConfig:
    """Window layout and classifier parameters (``colour`` section of judge.yaml)."""

    body_window: tuple[float, float] = (0.35, 0.65)
    tip_window: tuple[float, float] = (0.3, 0.85)
    strip_halfwidth_mm: float = 0.5
    crossing_margin_mm: float = 0.3
    min_window_fraction: float = 0.5
    min_std: float = 1.0
    width_mm: float = 3.0
    tip_length_mm: float = 23.0
    references: str | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ColourConfig":
        """Read the ``colour`` section (and ``sticks.width_mm`` / ``sticks.tip_length_mm``)."""
        section = dict(config.get("colour", {}) or {})
        values: dict[str, Any] = {k: v for k, v in section.items() if k in cls.__dataclass_fields__}
        for key in ("body_window", "tip_window"):
            if key in values:
                values[key] = tuple(float(v) for v in values[key])
        sticks = config.get("sticks", {}) or {}
        for key in ("width_mm", "tip_length_mm"):
            if key in sticks:
                values[key] = sticks[key]
        return cls(**values)


def tip_features(
    image_bgr: np.ndarray,
    stick: Stick,
    others: list[Stick],
    px_per_mm: float,
    config: ColourConfig | None = None,
    exclude: np.ndarray | None = None,
) -> np.ndarray | None:
    """Colour feature ``(da*, db*, dL*)`` of a stick, or None when no tip is usable.

    The feature is the median Lab colour of a tip window minus the median Lab
    colour of the body window. The tip windows lie at physical distances from each
    end (``tip_window`` times ``tip_length_mm``: inside the paint, for any tip length);
    the body window is a fraction of the stick length. Of the usable tips, the one
    with the larger chroma difference is taken.

    Pixels of a tip or the body window that lie on another stick of ``others`` or on
    ``exclude`` (a boolean image mask, e.g. sticks that are still there after a stick
    was taken) are not used; a window with less than ``min_window_fraction`` left is
    unusable. Ends that were not seen on the mat (``stick.hidden_ends``) are only used
    when no seen end is usable.
    """
    cfg = config or ColourConfig()
    p1, p2 = stick.endpoints
    length = float(np.linalg.norm(p2 - p1))
    if length < 1.0:
        return None
    lab, xs, ys = _strip_lab(image_bgr, p1, p2, cfg.strip_halfwidth_mm * px_per_mm)
    clearance = (cfg.width_mm / 2.0 + cfg.crossing_margin_mm) * px_per_mm
    foreign = [o for o in others if o is not stick]

    def free_of(cols: slice) -> np.ndarray:
        free = ~_covered(xs[:, cols], ys[:, cols], foreign, clearance)
        if exclude is not None:
            h, w = exclude.shape[:2]
            xi = np.clip(np.round(xs[:, cols]).astype(int), 0, w - 1)
            yi = np.clip(np.round(ys[:, cols]).astype(int), 0, h - 1)
            free &= ~exclude[yi, xi]
        return free

    n = lab.shape[1]
    body_cols = _window_columns(n, cfg.body_window)
    body_free = free_of(body_cols)
    if body_free.mean() < cfg.min_window_fraction:
        return None
    body = np.median(lab[:, body_cols][body_free], axis=0)
    tip_px = cfg.tip_length_mm * px_per_mm / STRIP_STEP_PX
    a0 = int(cfg.tip_window[0] * tip_px)
    a1 = min(max(int(cfg.tip_window[1] * tip_px), a0 + 1), n // 2)
    if a1 <= a0:
        return None
    windows = (slice(a0, a1), slice(n - a1, n - a0))
    candidates: list[tuple[bool, np.ndarray]] = []
    for end, cols in enumerate(windows):
        free = free_of(cols)
        if free.mean() < cfg.min_window_fraction:
            continue
        diff = np.median(lab[:, cols][free], axis=0) - body
        candidates.append((stick.hidden_ends[end], np.array([diff[1], diff[2], diff[0]])))
    seen = [f for hidden, f in candidates if not hidden]
    usable = seen or [f for _, f in candidates]
    if not usable:
        return None
    return max(usable, key=lambda f: math.hypot(f[0], f[1]))


@dataclass
class ColourReference:
    """Mean and spread of the feature for one colour class."""

    class_id: int
    name: str
    mean: np.ndarray
    std: np.ndarray
    count: int = 0


class ColourClassifier:
    """Nearest class centre with per-class spread (diagonal Mahalanobis distance).

    Only classes with a reference can be predicted (the mikado stick has no
    sample, so it is never predicted).
    """

    def __init__(self, references: list[ColourReference], config: ColourConfig | None = None) -> None:
        if not references:
            raise ValueError("ColourClassifier needs at least one reference class")
        self.config = config or ColourConfig()
        self.references = references
        self._means = np.stack([r.mean for r in references])
        self._stds = np.maximum(np.stack([r.std for r in references]), self.config.min_std)

    # ------------------------------------------------------------- loading

    @classmethod
    def from_yaml(cls, path: str | Path, config: ColourConfig | None = None) -> "ColourClassifier":
        """Load references written by ``scripts/fit_colours.py``."""
        data = yaml.safe_load(Path(path).read_text())
        refs = [
            ColourReference(
                class_id=int(entry["class_id"]),
                name=name,
                mean=np.asarray(entry["mean"], dtype=np.float64),
                std=np.asarray(entry["std"], dtype=np.float64),
                count=int(entry.get("count", 0)),
            )
            for name, entry in (data.get("classes") or {}).items()
        ]
        return cls(refs, config)

    @classmethod
    def from_config(cls, config: dict[str, Any], base_dir: str | Path = ".") -> "ColourClassifier":
        """Create from a judge.yaml dict; ``colour.references`` is relative to ``base_dir``."""
        cfg = ColourConfig.from_config(config)
        if not cfg.references:
            raise ValueError("colour.references is not set in the config")
        path = Path(cfg.references)
        if not path.is_absolute():
            path = Path(base_dir) / path
        return cls.from_yaml(path, cfg)

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        class_ids: np.ndarray,
        class_names: dict[int, str],
        config: ColourConfig | None = None,
    ) -> "ColourClassifier":
        """Fit one reference per class that has samples."""
        refs = []
        for class_id in sorted(set(int(c) for c in class_ids)):
            x = features[class_ids == class_id]
            refs.append(ColourReference(
                class_id=class_id,
                name=class_names.get(class_id, str(class_id)),
                mean=x.mean(axis=0),
                std=x.std(axis=0),
                count=len(x),
            ))
        return cls(refs, config)

    def to_yaml_dict(self) -> dict[str, Any]:
        """References as a plain dict (rounded) for writing YAML."""
        return {
            "feature": list(FEATURE_NAMES),
            "classes": {
                r.name: {
                    "class_id": r.class_id,
                    "mean": [round(float(v), 2) for v in r.mean],
                    "std": [round(float(v), 2) for v in r.std],
                    "count": r.count,
                }
                for r in self.references
            },
        }

    # ------------------------------------------------------- classification

    def predict(self, feature: np.ndarray) -> tuple[int, str, float]:
        """Return ``(class_id, class_name, margin)`` for one feature vector.

        The margin is ``1 - d_best / d_second`` in [0, 1] (0 = tie)."""
        d = np.sqrt((((feature[None, :] - self._means) / self._stds) ** 2).mean(axis=1))
        order = np.argsort(d)
        best = self.references[int(order[0])]
        margin = 1.0 if len(d) < 2 else float(1.0 - d[order[0]] / max(d[order[1]], 1e-9))
        return best.class_id, best.name, float(np.clip(margin, 0.0, 1.0))

    def classify(
        self, image_bgr: np.ndarray, sticks: list[Stick], px_per_mm: float | None = None
    ) -> list[Stick]:
        """Set ``class_id``, ``class_name`` and ``colour_confidence`` of every stick.

        Sticks without a usable tip get ``-1`` / ``"unknown"`` / 0. The scale
        defaults to the median stick width over ``width_mm`` (refined sticks are
        rebuilt with the configured width).
        """
        if not sticks:
            return []
        if px_per_mm is None:
            px_per_mm = float(np.median([s.width for s in sticks])) / self.config.width_mm
        out: list[Stick] = []
        for stick in sticks:
            feature = tip_features(image_bgr, stick, sticks, px_per_mm, self.config)
            if feature is None:
                out.append(replace(stick, class_id=UNKNOWN_CLASS_ID, class_name=UNKNOWN_CLASS_NAME,
                                   colour_confidence=0.0))
                continue
            class_id, name, margin = self.predict(feature)
            out.append(replace(stick, class_id=class_id, class_name=name, colour_confidence=margin))
        return out


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _strip_lab(
    image_bgr: np.ndarray, p1: np.ndarray, p2: np.ndarray, half_width: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rectified strip along the stick in Lab (L*, a*, b*), shape (across, along, 3),
    with the image coordinates of its samples."""
    v = p2 - p1
    length = float(np.linalg.norm(v))
    u = v / length
    n = np.array([-u[1], u[0]])
    s = np.arange(0.0, length, STRIP_STEP_PX)
    t = np.arange(-half_width, half_width + 1e-6, STRIP_STEP_PX)
    sg, tg = np.meshgrid(s, t, indexing="xy")
    xs = (p1[0] + sg * u[0] + tg * n[0]).astype(np.float32)
    ys = (p1[1] + sg * u[1] + tg * n[1]).astype(np.float32)
    img = image_bgr if image_bgr.dtype == np.uint8 else np.clip(image_bgr, 0, 255).astype(np.uint8)
    strip = cv2.remap(img, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    lab = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= _LAB8_L_SCALE
    lab[..., 1:] -= _LAB8_AB_OFFSET
    return lab, xs, ys


def _window_columns(n: int, window: tuple[float, float]) -> slice:
    i0 = int(window[0] * n)
    return slice(i0, max(int(window[1] * n), i0 + 1))


def _covered(xs: np.ndarray, ys: np.ndarray, others: list[Stick], clearance: float) -> np.ndarray:
    """True for samples closer than ``clearance`` to the centre line of another stick."""
    covered = np.zeros(xs.shape, dtype=bool)
    pts = np.stack([xs, ys], axis=-1).astype(np.float64)
    for other in others:
        a, b = other.endpoints
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        dist = np.linalg.norm(pts - (a + t[..., None] * ab), axis=-1)
        covered |= dist < clearance
    return covered
