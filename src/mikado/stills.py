"""Still images of the pile from a recorded turn.

A clip of one turn shows the pile at rest, a hand that takes a stick, and the
pile at rest again. A *still* is the average of several frames of a quiet,
hand-free segment: averaging lowers the sensor noise (about 1 grey level after
15-20 frames), which the movement measurement of ``mikado.change`` needs.

- *Quiet*: little change between consecutive frames (a high percentile of the
  absolute grey difference on a small copy of the frame).
- *Hand-free*: no large compact region that is neither mat nor stick. Sticks are
  thin (3 mm); even a dense pile has no non-mat disc wider than about 13 mm in
  the clips, while a hand or an arm is several centimetres wide. A frame with a
  hand that rests without moving is quiet, so both tests are needed.

The ``before`` still is taken from the last quiet, hand-free segment before the
hand enters, the ``after`` still from the last one after the hand has left.
Either may be missing (the hand is in view from the first frame, or the clip
ends before the pile is at rest); the reason is reported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from mikado.mat import MatConfig, chromaticity, estimate_mat, mat_distance
from mikado.scale import DEFAULT_ASSUMED_PX_PER_MM, capture_scale

logger = logging.getLogger(__name__)

# mat_distance values above this are "not mat" (the distance is normalised).
_MAT_LIMIT = 1.0


@dataclass
class StillsConfig:
    """Tunables of the still extraction (``stills`` section of judge.yaml)."""

    analysis_width: int = 320
    quiet_percentile: float = 99.5
    quiet_level: float = 12.0
    max_frames: int = 15
    min_frames: int = 4
    guard_frames: int = 2
    hand_width: int = 640
    hand_min_radius_mm: float = 16.0
    hand_mat_projection: float = 0.5
    mat: MatConfig = field(default_factory=MatConfig)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "StillsConfig":
        """Read the ``stills`` (and ``mat``) sections of a judge.yaml dict."""
        section = config.get("stills", {}) or {}
        known = {k: v for k, v in section.items() if k in cls.__dataclass_fields__ and k != "mat"}
        return cls(mat=MatConfig.from_config(config), **known)


@dataclass
class ClipStills:
    """Stills of one clip and where they come from.

    Attributes:
        path: The clip.
        n_frames: Number of decoded frames.
        fps: Frame rate of the clip.
        before: Average of the frames of ``before_range`` (float32 BGR) or None.
        after: Average of the frames of ``after_range`` (float32 BGR) or None.
        before_range / after_range: ``(start, end)`` frame indices, end exclusive.
        before_reason / after_reason: Why the still is missing ("" when present).
        before_segment / after_segment: The whole quiet, hand-free run the still was
            taken from (used by the null check).
        quiet: Per frame, True when the frame is still (both neighbours similar).
        hand: Per frame, True when a hand is in the picture.
    """

    path: str
    n_frames: int
    fps: float
    before: np.ndarray | None
    after: np.ndarray | None
    before_range: tuple[int, int] | None
    after_range: tuple[int, int] | None
    before_reason: str
    after_reason: str
    before_segment: tuple[int, int] | None
    after_segment: tuple[int, int] | None
    quiet: list[bool]
    hand: list[bool]


def iter_frames(video_path: str | Path) -> Iterator[np.ndarray]:
    """Yield the decoded BGR frames of a clip."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video_path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def average_frames(video_path: str | Path, start: int, end: int) -> np.ndarray:
    """Mean (float32) of the frames ``start`` .. ``end - 1`` of a clip."""
    total: np.ndarray | None = None
    count = 0
    for i, frame in enumerate(iter_frames(video_path)):
        if i >= end:
            break
        if i >= start:
            total = frame.astype(np.float64) if total is None else total + frame
            count += 1
    if total is None:
        raise ValueError(f"no frames {start}..{end} in {video_path}")
    return (total / count).astype(np.float32)


def hand_radius_mm(image_bgr: np.ndarray, config: StillsConfig | None = None,
                   px_per_mm: float = DEFAULT_ASSUMED_PX_PER_MM) -> float:
    """Radius in mm of the widest disc that fits into a foreign (non-mat, non-mat-like)
    region of the picture.

    Foreign pixels are not mat and their chromaticity is not on the mat side of
    white (projection on the mat colour below ``hand_mat_projection``): the mat
    model sometimes rejects very dark or very saturated mat near the picture
    border, which must not look like a hand. Sticks and skin pass the test; the
    radius then separates thin sticks from a hand. ``px_per_mm`` is the camera scale
    of ``mikado.scale.capture_scale`` (the same source as every other component).
    """
    cfg = config or StillsConfig()
    small = _resize_to_width(_to_uint8(image_bgr), cfg.hand_width)
    scale = px_per_mm * small.shape[1] / image_bgr.shape[1]
    model = estimate_mat(small, cfg.mat)
    x0, y0, x1, y1 = model.content_box
    nonmat = mat_distance(small, model) > _MAT_LIMIT
    feat, _ = chromaticity(small, model.lightness_floor, model.dark_lightness)
    centre = model.centre.astype(np.float32)
    projection = (feat @ centre) / max(float(centre @ centre), 1e-9)
    foreign = (nonmat & (projection < cfg.hand_mat_projection))[y0:y1, x0:x1]
    # pad with background so that a region touching the border is measured as is
    padded = np.pad(foreign.astype(np.uint8), 1)
    radius_px = float(cv2.distanceTransform(padded, cv2.DIST_L2, 5).max())
    return radius_px / scale


def hand_present(image_bgr: np.ndarray, config: StillsConfig | None = None,
                 px_per_mm: float = DEFAULT_ASSUMED_PX_PER_MM) -> bool:
    """True when a hand (a foreign region wider than ``2 * hand_min_radius_mm``) is in view."""
    cfg = config or StillsConfig()
    return hand_radius_mm(image_bgr, cfg, px_per_mm) >= cfg.hand_min_radius_mm


def frame_activity(previous: np.ndarray, current: np.ndarray, percentile: float) -> float:
    """High percentile of the absolute grey difference of two small grey frames."""
    return float(np.percentile(np.abs(current - previous), percentile))


def extract_stills(video_path: str | Path, config: dict[str, Any] | StillsConfig | None = None) -> ClipStills:
    """Find the before- and after-still of a clip (see module docstring).

    The clip is decoded twice: once to classify every frame (quiet, hand) on
    small copies, once to average the chosen frames at full resolution.
    """
    cfg = config if isinstance(config, StillsConfig) else StillsConfig.from_config(config or {})
    activity: list[float] = []
    hand: list[bool] = []
    previous: np.ndarray | None = None
    fps = _fps(video_path)
    px_per_mm: float | None = None
    for frame in iter_frames(video_path):
        if px_per_mm is None:           # one camera scale for the clip (mikado.scale), from its first frame
            px_per_mm = capture_scale(config if isinstance(config, dict) else {}, frame)[0]
        grey = cv2.cvtColor(_resize_to_width(frame, cfg.analysis_width), cv2.COLOR_BGR2GRAY).astype(np.float32)
        activity.append(0.0 if previous is None else frame_activity(previous, grey, cfg.quiet_percentile))
        previous = grey
        hand.append(hand_present(frame, cfg, px_per_mm))
    n = len(activity)
    if n == 0:
        raise ValueError(f"no frames in {video_path}")
    quiet = _still_frames(activity, cfg.quiet_level)
    good = [q and not h for q, h in zip(quiet, hand)]
    runs = _runs(good)
    hand_idx = [i for i, h in enumerate(hand) if h]
    logger.debug("%s: %d frames, hand in %d, quiet runs %s", video_path, n, len(hand_idx), runs)

    before_seg, before_rng, before_reason = _choose_before(runs, hand_idx, cfg)
    after_seg, after_rng, after_reason = _choose_after(runs, hand_idx, n, cfg)
    if before_rng and after_rng and before_rng[1] > after_rng[0]:
        # no hand and one quiet run: the two stills must not share frames
        lo, hi = before_rng[0], after_rng[1]
        mid = (lo + hi) // 2
        if mid - lo >= cfg.min_frames and hi - mid >= cfg.min_frames:
            before_rng = (max(lo, mid - cfg.max_frames), mid)
            after_rng = (mid, min(hi, mid + cfg.max_frames))
        else:
            after_rng, after_reason = None, "no event (one quiet run, too short for two separate stills)"
    before = average_frames(video_path, *before_rng) if before_rng else None
    after = average_frames(video_path, *after_rng) if after_rng else None
    if before_reason:
        logger.info("%s: no before-still (%s)", Path(video_path).name, before_reason)
    if after_reason:
        logger.info("%s: no after-still (%s)", Path(video_path).name, after_reason)
    return ClipStills(
        path=str(video_path), n_frames=n, fps=fps, before=before, after=after,
        before_range=before_rng, after_range=after_rng,
        before_reason=before_reason, after_reason=after_reason,
        before_segment=before_seg, after_segment=after_seg, quiet=quiet, hand=hand,
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _still_frames(activity: list[float], level: float) -> list[bool]:
    """A frame is still when its differences to both neighbours are below ``level``."""
    n = len(activity)
    out = []
    for i in range(n):
        left = activity[i] if i > 0 else 0.0
        right = activity[i + 1] if i + 1 < n else 0.0
        out.append(left <= level and right <= level)
    return out


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    """Runs of True as ``(start, end)`` with end exclusive."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, f in enumerate(flags + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            runs.append((start, i))
            start = None
    return runs


def _choose_before(
    runs: list[tuple[int, int]], hand_idx: list[int], cfg: StillsConfig
) -> tuple[tuple[int, int] | None, tuple[int, int] | None, str]:
    """The last good run that ends before the hand enters; frames next to the event dropped."""
    if hand_idx and hand_idx[0] == 0:
        return None, None, "hand in view from the first frame"
    limit = hand_idx[0] if hand_idx else None
    candidates = [r for r in runs if limit is None or r[1] <= limit]
    if not hand_idx:
        candidates = candidates[:1]
    if not candidates:
        return None, None, "no quiet hand-free frames before the hand enters"
    guard = cfg.guard_frames if limit is not None else 0
    long_enough = [r for r in candidates if r[1] - r[0] - guard >= cfg.min_frames]
    segment = (long_enough or candidates)[-1]
    if limit is None:                       # no hand at all: the start of the first quiet run
        start, end = segment[0], min(segment[1], segment[0] + cfg.max_frames)
    else:
        end = segment[1] - guard
        start = max(segment[0], end - cfg.max_frames)
    if end - start < cfg.min_frames:
        return segment, None, f"quiet segment before the hand too short ({segment[1] - segment[0]} frames)"
    return segment, (start, end), ""


def _choose_after(
    runs: list[tuple[int, int]], hand_idx: list[int], n: int, cfg: StillsConfig
) -> tuple[tuple[int, int] | None, tuple[int, int] | None, str]:
    """The last good run after the hand has left; frames next to the event dropped."""
    if hand_idx and hand_idx[-1] == n - 1:
        return None, None, "hand in view in the last frame"
    limit = hand_idx[-1] if hand_idx else None
    candidates = [r for r in runs if limit is None or r[0] > limit]
    if not candidates:
        return None, None, "no quiet hand-free frames after the hand leaves"
    guard = cfg.guard_frames if limit is not None else 0
    long_enough = [r for r in candidates if r[1] - r[0] - guard >= cfg.min_frames]
    segment = (long_enough or candidates)[-1]   # a short wobble at the very end is skipped
    start = segment[0] + guard
    end = segment[1]
    start = max(start, end - cfg.max_frames)
    if end - start < cfg.min_frames:
        return segment, None, f"quiet segment after the hand too short ({segment[1] - segment[0]} frames)"
    return segment, (start, end), ""


def _fps(video_path: str | Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    try:
        return float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    finally:
        cap.release()


def _resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= width:
        return image
    return cv2.resize(image, (width, max(1, int(round(h * width / w)))), interpolation=cv2.INTER_AREA)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    return np.clip(image, 0, 255).astype(np.uint8)
