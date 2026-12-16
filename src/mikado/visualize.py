"""Debug overlays and result display for Mikado Judge."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from mikado.detect import Stick
from mikado.mat import content_box
from mikado.judge import JudgmentResult, StickMovement
from mikado.utils import obb_centroid

# Colour palette (BGR)
_COLOUR_OK = (0, 200, 0)        # Green — stick did not move
_COLOUR_MOVED = (0, 0, 220)     # Red — stick moved (fault)
_COLOUR_TARGET = (0, 180, 255)  # Orange — target stick
_COLOUR_NEW = (200, 200, 0)     # Cyan — new / previously occluded stick
_COLOUR_REMOVED = (200, 0, 200) # Magenta — removed stick
_COLOUR_ARROW = (30, 30, 240)   # Dark red — displacement arrow
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_sticks(
    frame: np.ndarray,
    sticks: list[Stick],
    colour: tuple[int, int, int] = _COLOUR_OK,
    thickness: int = 2,
    show_labels: bool = True,
) -> np.ndarray:
    """Draw oriented bounding boxes for a list of sticks on the frame.

    Args:
        frame: BGR image to draw on (will be copied).
        sticks: Sticks to draw.
        colour: BGR colour for the boxes.
        thickness: Line thickness.
        show_labels: Whether to draw class name and confidence.

    Returns:
        New frame with drawings applied.
    """
    out = frame.copy()
    for stick in sticks:
        pts = stick.corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], isClosed=True, color=colour, thickness=thickness)

        if show_labels:
            cx, cy = obb_centroid(stick.corners)
            label = f"{stick.class_name} {stick.confidence:.2f}"
            cv2.putText(out, label, (int(cx), int(cy) - 6), _FONT, 0.4, colour, 1, cv2.LINE_AA)

    return out


def draw_judgment(
    frame_before: np.ndarray,
    frame_after: np.ndarray,
    result: JudgmentResult,
) -> np.ndarray:
    """Create a side-by-side visualisation of a judgment result.

    - Green OBBs: sticks that did not move
    - Red OBBs: sticks that moved (fault cause)
    - Orange OBBs: the target stick
    - Arrows on before-frame: displacement vectors

    Returns:
        Combined side-by-side image (before | after).
    """
    before_vis = frame_before.copy()
    after_vis = frame_after.copy()

    # Build lookup sets
    target_before = result.target_stick
    moved_before_ids = {id(mv.before) for mv in result.moved_sticks}   # Stick is not hashable

    for mv in result.all_movements:
        is_target = mv.before is target_before
        is_moved = id(mv.before) in moved_before_ids

        colour = _COLOUR_TARGET if is_target else (_COLOUR_MOVED if is_moved else _COLOUR_OK)

        # Draw OBBs on before and after
        _draw_obb(before_vis, mv.before.corners, colour)
        _draw_obb(after_vis, mv.after.corners, colour)

        # Draw displacement arrow on before frame
        if is_moved or is_target:
            cx_b, cy_b = obb_centroid(mv.before.corners)
            cx_a, cy_a = obb_centroid(mv.after.corners)
            cv2.arrowedLine(
                before_vis,
                (int(cx_b), int(cy_b)),
                (int(cx_a), int(cy_a)),
                _COLOUR_ARROW,
                thickness=2,
                tipLength=0.3,
            )

    # Draw removed sticks
    for stick in result.removed_sticks:
        _draw_obb(before_vis, stick.corners, _COLOUR_REMOVED)

    # Draw new sticks
    for stick in result.new_sticks:
        _draw_obb(after_vis, stick.corners, _COLOUR_NEW)

    # Verdict overlay
    verdict_text = "FAULT" if result.fault else "OK"
    verdict_colour = _COLOUR_MOVED if result.fault else _COLOUR_OK
    for vis in (before_vis, after_vis):
        cv2.putText(vis, verdict_text, (20, 50), _FONT, 1.8, verdict_colour, 3, cv2.LINE_AA)

    # Resize both to same height, then concatenate
    h = max(before_vis.shape[0], after_vis.shape[0])
    before_vis = _pad_to_height(before_vis, h)
    after_vis = _pad_to_height(after_vis, h)

    return np.concatenate([before_vis, after_vis], axis=1)


def draw_movement_details(
    frame: np.ndarray,
    movements: list[StickMovement],
) -> np.ndarray:
    """Overlay per-stick movement metrics as text on the frame."""
    out = frame.copy()
    for i, mv in enumerate(movements):
        cx, cy = obb_centroid(mv.before.corners)
        text = f"d={mv.centroid_displacement_px:.1f}px a={mv.angle_change_deg:.1f}° iou={mv.iou:.2f}"
        y = int(cy) + 15 * (i % 3)
        cv2.putText(out, text, (int(cx) + 5, y), _FONT, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _draw_obb(frame: np.ndarray, corners: np.ndarray, colour: tuple[int, int, int]) -> None:
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=colour, thickness=2)


def _pad_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h >= target_h:
        return img
    pad = np.zeros((target_h - h, w, 3), dtype=img.dtype)
    return np.concatenate([img, pad], axis=0)


# ---------------------------------------------------------------------------
# Pixel-based turn judge (mikado.turn): turn pictures, contact sheet, demo reel
# ---------------------------------------------------------------------------

_GREEN = (60, 200, 60)
_RED = (40, 40, 230)
_AMBER = (0, 175, 255)
_GREY = (150, 150, 150)
_WHITE = (255, 255, 255)
_DARK = (25, 25, 25)
_BANNER_COLOURS = {"ok": _GREEN, "fault": _RED, "unclear": _AMBER, "unfinished": (200, 140, 0),
                   "not_judged": _GREY}
_BANNER_WORDS = {"ok": "OK", "fault": "FAULT", "unclear": "CHECK", "unfinished": "NOT FINISHED",
                 "not_judged": "NOT JUDGED"}
# outline of a taken / moved stick: this many stick widths wide (3 mm sticks)
_OUTLINE_WIDTHS = 3.0
_STICK_WIDTH_MM = 3.0
# a verdict card labels at most this many moved sticks (the largest); all are outlined
_CARD_MAX_LABELS = 4


def banner_text(status: str, points: int) -> str:
    """Large verdict word: "OK +10", "FAULT", "CHECK", "NOT JUDGED", "NOT FINISHED"."""
    word = _BANNER_WORDS.get(status, status.upper())
    return f"{word} +{points}" if status == "ok" else word


def banner_colour(status: str) -> tuple[int, int, int]:
    """Green OK, red FAULT, amber CHECK, others grey/blue."""
    return _BANNER_COLOURS.get(status, _GREY)


def summary_line(result: Any) -> str:
    """One line in plain words: the reason, and the colour of the taken stick when known."""
    if result.status == "not_judged" or not result.taken:
        return result.reason
    if len(result.taken) == 1:
        t = result.taken[0]
        colour = "colour unknown" if t.colour == "unknown" else f"{t.colour} stick, {t.points} points"
        return f"{result.reason} ({colour})"
    return result.reason


def moved_label(m: Any) -> str:
    """Label of one moved stick, e.g. "moved 2.0 mm" (or "moved 1.4 mm?" when not confirmed)."""
    return f"moved {m.displacement_mm:.1f} mm" + ("" if m.confirmed else "?")


def draw_taken(image: np.ndarray, result: Any, thickness: int = 2) -> np.ndarray:
    """Outline every taken stick (green box of three stick widths around the line)."""
    out = image.copy()
    scale = result.px_per_mm or 1.0
    for t in result.taken:
        _outline_line(out, t.p1, t.p2, _OUTLINE_WIDTHS * _STICK_WIDTH_MM * scale, _GREEN, thickness)
    return out


def draw_moved(image: np.ndarray, result: Any, label_scale: float | None = 0.9, thickness: int = 2) -> np.ndarray:
    """One outline per moved stick (red: confirmed, amber: could be the camera) and,
    unless ``label_scale`` is None, one non-overlapping label with its size."""
    out = image.copy()
    scale = result.px_per_mm or 1.0
    labels = []
    for m in result.moved_sticks:
        colour = _RED if m.confirmed else _AMBER
        _outline_line(out, m.p1, m.p2, _OUTLINE_WIDTHS * _STICK_WIDTH_MM * scale, colour, thickness)
        labels.append((_midpoint(m.p1, m.p2), moved_label(m), colour))
    if label_scale is not None:
        place_labels(out, labels, label_scale, max(1, int(round(label_scale * 2))))
    return out


def place_labels(img: np.ndarray, labels: list[tuple[tuple[float, float], str, tuple[int, int, int]]],
                 scale: float, thickness: int) -> None:
    """Draw labels next to their anchors without overlaps: try right, left, above and
    below the anchor, then move further down until a free place is found."""
    taken: list[tuple[int, int, int, int]] = []
    h, w = img.shape[:2]
    gap = int(10 * scale) + 4
    for (ax, ay), text, colour in labels:
        (tw, th), base = cv2.getTextSize(text, _FONT, scale, thickness)
        tw, th = tw + 8, th + base + 8
        candidates = [(ax + gap, ay - th // 2), (ax - gap - tw, ay - th // 2), (ax - tw // 2, ay - gap - th),
                      (ax - tw // 2, ay + gap)]
        candidates += [(ax + gap, ay - th // 2 + k * th) for k in range(1, 20)]
        for cx, cy in candidates:
            box = (int(min(max(cx, 0), w - tw)), int(min(max(cy, 0), h - th)))
            rect = (box[0], box[1], box[0] + tw, box[1] + th)
            if not any(_overlap(rect, r) for r in taken):
                break
        taken.append(rect)
        cv2.rectangle(img, rect[:2], rect[2:], _DARK, -1)
        cv2.rectangle(img, rect[:2], rect[2:], colour, max(1, thickness // 2))
        _text(img, text, (rect[0] + 4, rect[3] - base - 4), scale, colour, thickness)


def draw_turn_panel(result: Any, title: str) -> np.ndarray:
    """Picture of one turn: before with the taken stick | aligned after with moved
    sticks, a verdict banner and one line of text."""
    if result.before is None:
        panel = np.full((360, 1280, 3), 40, np.uint8)
    else:
        before = draw_taken(_u8(result.before), result)
        after = draw_moved(_u8(result.after_aligned), result, label_scale=0.9)
        x0, y0, x1, y1 = content_box(before, 16)
        panel = np.hstack([before[y0:y1, x0:x1], after[y0:y1, x0:x1]])
        _text(panel, "before", (12, 34), 1.0, _WHITE, outline=True)
        _text(panel, "after (aligned)", (panel.shape[1] // 2 + 12, 34), 1.0, _WHITE, outline=True)
    head = np.full((80, panel.shape[1], 3), _DARK, np.uint8)
    _text(head, banner_text(result.status, result.points), (16, 60), 1.8, banner_colour(result.status), thickness=4)
    _text(head, title, (head.shape[1] - 16 - _text_width(title, 0.9, 2), 50), 0.9, _WHITE)
    foot = np.full((56, panel.shape[1], 3), _DARK, np.uint8)
    _text(foot, summary_line(result), (16, 38), 0.9, _WHITE)
    return np.vstack([head, panel, foot])


def contact_sheet(images: list[np.ndarray], columns: int = 2, width: int = 1600) -> np.ndarray:
    """Tile pictures into one sheet (each scaled to ``width / columns``)."""
    if not images:
        return np.zeros((10, 10, 3), np.uint8)
    cell_w = width // columns
    cells = [cv2.resize(im, (cell_w, int(round(im.shape[0] * cell_w / im.shape[1]))), interpolation=cv2.INTER_AREA)
             for im in images]
    cell_h = max(c.shape[0] for c in cells)
    rows = []
    for i in range(0, len(cells), columns):
        row = [_pad(c, cell_h, cell_w) for c in cells[i:i + columns]]
        row += [np.zeros((cell_h, cell_w, 3), np.uint8)] * (columns - len(row))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def tip_crops(before: np.ndarray, p1: tuple[float, float], p2: tuple[float, float], px_per_mm: float,
              label: str, tip_mm: float = 30.0, zoom: int = 4) -> np.ndarray:
    """Both tips of a stick, rotated so the stick is horizontal, enlarged, with a label."""
    img = _u8(before)
    a, b = np.asarray(p1, float), np.asarray(p2, float)
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    half_w = int(round(4.0 * px_per_mm))
    length = int(round(tip_mm * px_per_mm))
    crops = []
    for end, direction in ((a, u), (b, -u)):
        n = np.array([-direction[1], direction[0]])
        s = np.arange(0, length, 1.0)
        t = np.arange(-half_w, half_w + 1, 1.0)
        sg, tg = np.meshgrid(s, t)
        xs = (end[0] + sg * direction[0] + tg * n[0]).astype(np.float32)
        ys = (end[1] + sg * direction[1] + tg * n[1]).astype(np.float32)
        crop = cv2.remap(img, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        crops.append(cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST))
    gap = np.full((crops[0].shape[0], 10, 3), 255, np.uint8)
    strip = np.hstack([crops[0], gap, crops[1]])
    lines = label.split("\n")
    width = max(strip.shape[1], max(_text_width(line, 0.6, 1) for line in lines) + 16)
    head = np.full((10 + 24 * len(lines), width, 3), _DARK, np.uint8)
    for i, line in enumerate(lines):
        _text(head, line, (8, 26 + 24 * i), 0.6, _WHITE, thickness=1)
    body = np.full((strip.shape[0], width, 3), _DARK, np.uint8)
    body[:, : strip.shape[1]] = strip
    return np.vstack([head, body])


def reel_caption(frame: np.ndarray, text: str) -> np.ndarray:
    """A clip frame with a large caption in the top-left corner."""
    out = frame.copy()
    k = out.shape[0] / 720.0
    _text(out, text, (int(40 * k), int(80 * k)), 2.0 * k, _WHITE, thickness=max(1, int(4 * k)), outline=True)
    return out


def reel_title_card(title: str, subtitle: str, size: tuple[int, int] = (1280, 720)) -> np.ndarray:
    """Opening card: a title and one line."""
    w, h = size
    k = h / 720.0
    card = np.full((h, w, 3), _DARK, np.uint8)
    for text, fs, y, th in ((title, 3.0, 0.42, 7), (subtitle, 1.3, 0.62, 3)):
        fs *= k
        tw = _text_width(text, fs, int(th * k))
        _text(card, text, ((w - tw) // 2, int(h * y)), fs, _WHITE, thickness=max(1, int(th * k)))
    return card


def reel_verdict_card(result: Any, turn_label: str, score: int, size: tuple[int, int] = (1280, 720)) -> np.ndarray:
    """Still of a judged turn: banner, before/after side by side zoomed onto the action
    (taken stick green, moved sticks red / amber with their size), the reason in plain
    words and the running score."""
    w, h = size
    k = h / 720.0
    card = np.full((h, w, 3), _DARK, np.uint8)
    cv2.rectangle(card, (0, 0), (w, int(130 * k)), banner_colour(result.status), -1)
    _text(card, banner_text(result.status, result.points), (int(40 * k), int(100 * k)), 3.0 * k, _WHITE,
          thickness=max(1, int(7 * k)))
    _text(card, turn_label, (w - int(40 * k) - _text_width(turn_label, 1.4 * k, int(3 * k)), int(80 * k)),
          1.4 * k, _WHITE, thickness=max(1, int(3 * k)))
    top, bottom = int(150 * k), int(140 * k)
    if result.before is not None:
        before = draw_taken(_u8(result.before), result, thickness=2)
        after = draw_moved(_u8(result.after_aligned), result, label_scale=None, thickness=2)
        margin = int(20 * k)
        pw, ph = (w - 3 * margin) // 2, h - top - bottom
        x0, y0, x1, y1 = _action_box(result, content_box(before, 16), pw / ph)
        zoom = pw / max(x1 - x0, 1)
        for i, (im, label) in enumerate(((before, "before"), (after, "after"))):
            crop = cv2.resize(im[y0:y1, x0:x1], (pw, ph), interpolation=cv2.INTER_AREA)
            x = margin + i * (pw + margin)
            if i == 1:
                labels = [((( (m.p1[0] + m.p2[0]) / 2 - x0) * zoom, ((m.p1[1] + m.p2[1]) / 2 - y0) * zoom),
                           moved_label(m), _RED if m.confirmed else _AMBER)
                          for m in result.moved_sticks[:_CARD_MAX_LABELS]]
                place_labels(crop, labels, 0.9 * k, max(1, int(2 * k)))
            card[top:top + ph, x:x + pw] = crop
            _text(card, label, (x + int(10 * k), top + int(40 * k)), 1.1 * k, _WHITE, thickness=max(1, int(2 * k)),
                  outline=True)
    reason = summary_line(result)
    lines = _wrap(reason, 1.0 * k, max(1, int(2 * k)), w - int(80 * k))
    for i, line in enumerate(lines[:2]):
        _text(card, line, (int(40 * k), h - int(95 * k) + i * int(38 * k)), 1.0 * k, _WHITE,
              thickness=max(1, int(2 * k)))
    _text(card, f"Score: {score}", (w - int(40 * k) - _text_width(f"Score: {score}", 1.4 * k, int(3 * k)),
                                    h - int(25 * k)), 1.4 * k, _WHITE, thickness=max(1, int(3 * k)))
    return card


def reel_table_card(rows: list[tuple[str, str, str, str]], total: int, size: tuple[int, int] = (1280, 720),
                    footnote: str = "") -> np.ndarray:
    """Closing card: one row per turn (turn, status, verdict word, detail), the total
    score and a footnote."""
    w, h = size
    k = h / 720.0
    card = np.full((h, w, 3), _DARK, np.uint8)
    _text(card, "Result", (int(40 * k), int(75 * k)), 2.0 * k, _WHITE, thickness=max(1, int(4 * k)))
    line_h = min(int(48 * k), (h - int(230 * k)) // max(len(rows), 1))
    fs = line_h / (45.0)
    y = int(135 * k)
    for turn, status, verdict_word, detail in rows:
        colour = banner_colour(status)
        _text(card, turn, (int(40 * k), y), fs, _WHITE, thickness=max(1, int(2 * k)))
        _text(card, verdict_word, (int(240 * k), y), fs, colour, thickness=max(1, int(2 * k)))
        _text(card, detail, (int(500 * k), y), fs * 0.8, _WHITE, thickness=max(1, int(2 * k)))
        y += line_h
    _text(card, f"Total score: {total}", (int(40 * k), h - int(70 * k)), 1.5 * k, _WHITE, thickness=max(1, int(3 * k)))
    if footnote:
        _text(card, footnote, (int(40 * k), h - int(25 * k)), 0.8 * k, _GREY, thickness=max(1, int(2 * k)))
    return card


def _wrap(text: str, scale: float, thickness: int, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and _text_width(trial, scale, thickness) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def _midpoint(p1: Any, p2: Any) -> tuple[float, float]:
    return (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _action_box(result: Any, picture: tuple[int, int, int, int], aspect: float,
                margin_frac: float = 0.25) -> tuple[int, int, int, int]:
    """Box (inside the picture, with the given width/height aspect) around the taken
    sticks and moved segments, so that the reel shows the action large."""
    px0, py0, px1, py1 = picture
    pts = [p for t in result.taken for p in (t.p1, t.p2)] + [p for m in result.moved_sticks for p in (m.p1, m.p2)]
    if not pts:
        bx0, by0, bx1, by1 = px0, py0, px1, py1
    else:
        arr = np.asarray(pts, float)
        bx0, by0 = arr.min(axis=0)
        bx1, by1 = arr.max(axis=0)
        mx = max(bx1 - bx0, by1 - by0) * margin_frac + 40
        bx0, by0, bx1, by1 = bx0 - mx, by0 - mx, bx1 + mx, by1 + mx
    bw, bh = bx1 - bx0, by1 - by0
    if bw / bh < aspect:
        bw = bh * aspect
    else:
        bh = bw / aspect
    bw, bh = min(bw, px1 - px0), min(bh, py1 - py0)
    if bw / bh > aspect + 1e-6:
        bw = bh * aspect
    else:
        bh = bw / aspect
    cx = min(max((bx0 + bx1) / 2, px0 + bw / 2), px1 - bw / 2)
    cy = min(max((by0 + by1) / 2, py0 + bh / 2), py1 - bh / 2)
    return int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)


def _outline_line(img: np.ndarray, p1: Any, p2: Any, width: float, colour: tuple[int, int, int], thickness: int) -> None:
    a, b = np.asarray(p1, float), np.asarray(p2, float)
    v = b - a
    u = v / max(np.linalg.norm(v), 1e-9)
    n = np.array([-u[1], u[0]]) * width / 2.0
    e = u * width / 2.0
    pts = np.array([a - e + n, b + e + n, b + e - n, a - e - n]).round().astype(np.int32)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, colour, thickness, cv2.LINE_AA)


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float, colour: tuple[int, int, int],
          thickness: int = 2, outline: bool = False) -> None:
    if outline:
        cv2.putText(img, text, org, _FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, _FONT, scale, colour, thickness, cv2.LINE_AA)


def _text_width(text: str, scale: float, thickness: int) -> int:
    return cv2.getTextSize(text, _FONT, scale, thickness)[0][0]


def _pad(img: np.ndarray, h: int, w: int) -> np.ndarray:
    out = np.zeros((h, w, 3), np.uint8)
    out[: img.shape[0], : img.shape[1]] = img
    return out


def _u8(img: np.ndarray) -> np.ndarray:
    return img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)
