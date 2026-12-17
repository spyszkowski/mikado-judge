"""Debug overlays and result display for Mikado Judge."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from mikado.detect import Stick
from mikado.mat import content_box
from mikado.utils import obb_centroid

_COLOUR_OK = (0, 200, 0)        # default box colour of draw_sticks (BGR)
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


# ---------------------------------------------------------------------------
# Turn judge (mikado.turn): turn pictures, contact sheet, demo reel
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


def banner_text(status: str, points: int | None, colour_known: bool = True) -> str:
    """Large verdict word: "OK +10", "FAULT", "CHECK", "NOT JUDGED", "NOT FINISHED";
    an OK with an unknown colour says "OK, colour unknown: points pending" (never "+0")."""
    word = _BANNER_WORDS.get(status, status.upper())
    if status == "ok":
        return f"{word} +{points}" if colour_known and points is not None else f"{word}, colour unknown: points pending"
    return word


def short_banner(result: Any) -> str:
    """Verdict word for tables: like ``result_banner`` but "OK, pending" for an unknown colour."""
    text = result_banner(result)
    return "OK, pending" if text.startswith("OK, colour unknown") else text


def result_banner(result: Any) -> str:
    """``banner_text`` of a ``TurnResult``."""
    return banner_text(result.status, result.points, getattr(result, "colour_known", True))


def coverage_text(result: Any) -> str:
    """"checked 78% of the stick edges" (empty when unknown)."""
    fraction = getattr(result, "checked_fraction", None)
    return "" if fraction is None else f"checked {100 * fraction:.0f}% of the stick edges"


def banner_colour(status: str) -> tuple[int, int, int]:
    """Green OK, red FAULT, amber CHECK, others grey/blue."""
    return _BANNER_COLOURS.get(status, _GREY)


def summary_line(result: Any) -> str:
    """One line in plain words: the reason, and the colour of the taken stick when known."""
    if result.status == "not_judged" or not result.taken:
        return result.reason
    if len(result.taken) == 1:
        t = result.taken[0]
        if t.colour == "unknown":
            colour = "colour unknown: points pending" if result.status == "ok" else "colour unknown"
        elif result.status == "ok":
            colour = f"{t.colour} stick, {t.points} points"
        elif result.status == "unclear" and t.points is not None:
            colour = f"a {t.colour} stick, worth {t.points}"            # named, not added
        else:
            colour = f"{t.colour} stick"
        return f"{result.reason} ({colour})"
    return result.reason


def moved_label(m: Any) -> str:
    """Label of one moved stick, e.g. "moved 0.52 mm" (or "moved 0.52 mm?" when not
    confirmed: weak evidence or explainable by the camera)."""
    return f"moved {m.displacement_mm:.2f} mm" + ("" if m.confirmed else "?")


def draw_taken(image: np.ndarray, result: Any, thickness: int = 2) -> np.ndarray:
    """Outline every taken stick (green box of three stick widths around the line)."""
    out = image.copy()
    scale = result.px_per_mm or 1.0
    for t in result.taken:
        _outline_line(out, t.p1, t.p2, _OUTLINE_WIDTHS * _STICK_WIDTH_MM * scale, _GREEN, thickness)
    return out


def draw_moved(image: np.ndarray, result: Any, label_scale: float | None = 0.9, thickness: int = 2) -> np.ndarray:
    """One outline per moved stick (red: confirmed, amber: weak or could be the camera) and,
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
    banner = result_banner(result)
    _text(head, banner, (16, 60), _fit(banner, 1.8, 4, panel.shape[1] // 2), banner_colour(result.status), thickness=4)
    _text(head, title, (head.shape[1] - 16 - _text_width(title, 0.9, 2), 50), 0.9, _WHITE)
    foot = np.full((56, panel.shape[1], 3), _DARK, np.uint8)
    _text(foot, _shorten(_pm(summary_line(result)), 0.9, 2, foot.shape[1] - 32), (16, 38), 0.9, _WHITE)
    checked = coverage_text(result)
    if checked:
        _text(head, checked, (head.shape[1] - 16 - _text_width(checked, 0.6, 1), 74), 0.6, _WHITE, thickness=1)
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


def short_reason(result: Any) -> str:
    """The reason in a few words for cards and the closing table, e.g. "Another stick
    moved 1.59 mm." (the full sentence stays in the JSON and the summary)."""
    if result.status == "not_judged":
        return "Could not be judged."
    if len(result.taken) >= 2:
        return f"{len(result.taken)} sticks left their place."
    confirmed = [m for m in result.moved_sticks if m.confirmed]
    possible = [m for m in result.moved_sticks if m.state in ("weak", "tilt")]
    if result.status == "fault" and confirmed:
        best = max(m.displacement_mm for m in confirmed)
        if not result.taken:
            return f"{len(confirmed)} sticks moved, up to {best:.2f} mm."
        if len(confirmed) > 1:
            return f"{len(confirmed)} other sticks moved, up to {best:.2f} mm."
        return f"Another stick moved {best:.2f} mm."
    if result.status == "ok":
        return "Nothing else moved."
    if result.status == "unfinished":
        return "Not finished: no stick taken yet."
    if result.status == "unclear":
        weak = [m for m in possible if m.state == "weak"]
        if weak:
            return f"Maybe moved {max(m.displacement_mm for m in weak):.2f} mm: weak evidence."
        if possible:
            best_m = max(possible, key=lambda m: m.displacement_mm)
            if "common stick shift" in best_m.hint:
                why = "the sticks shifted against the mat"
            elif best_m.hint == "tilt model":
                why = "a camera tilt could explain it"
            else:
                why = "alignment uncertain there"
            return f"Maybe moved {best_m.displacement_mm:.2f} mm: {why}."
        if "cannot be measured" in result.reason:
            return "A stick could not be measured."
        if "is not certain" in result.reason:
            return "Which stick was taken is not certain."
        if "no independent reference" in result.reason:
            return "No independent reference (mat)."
        if "moved together" in result.reason:
            return "The sticks shifted against the mat."
        return "Please check this turn."
    return _pm(result.reason)


def taken_line(result: Any) -> str:
    """The taken stick in a few words: "Taken: blue stick, worth 10" / "Taken: colour
    unknown, points pending" (empty unless exactly one stick was taken)."""
    if result.status == "not_judged" or len(result.taken) != 1:
        return ""
    t = result.taken[0]
    if t.colour == "unknown":
        return "Taken: colour unknown" + (", points pending" if result.status in ("ok", "unclear") else "")
    return f"Taken: {t.colour} stick" + ("" if t.points is None else f", worth {t.points}")


def table_detail(result: Any) -> str:
    """The detail column of the closing table (``reel_table_card`` shortens it to fit)."""
    return short_reason(result)


Rect = tuple[int, int, int, int]


def verdict_card_layout(result: Any, turn_label: str, score: int | str,
                        size: tuple[int, int] = (1280, 720)) -> dict[str, Any]:
    """Where everything on a verdict card goes: fixed boxes (``boxes``: banner, pictures,
    reason, score) and one entry per text line (``texts``: name, text, origin, font
    scale, thickness, rectangle). The reason gets at most two lines in its box; when the
    full sentence does not fit, the short wording and the taken stick are used."""
    w, h = size
    k = h / 720.0
    pad = int(40 * k)
    t2, t3, t7 = max(1, int(2 * k)), max(1, int(3 * k)), max(1, int(7 * k))
    banner_h, top, bottom = int(130 * k), int(150 * k), int(150 * k)
    line_h, reason_fs = int(36 * k), 1.0 * k
    reason_box = (pad, h - bottom + int(8 * k), w - pad, h - bottom + int(8 * k) + 2 * line_h)
    score_box = (pad, reason_box[3] + int(6 * k), w - pad, h - int(8 * k))
    boxes = {"banner": (0, 0, w, banner_h), "pictures": (0, top, w, h - bottom), "reason": reason_box,
             "score": score_box}
    texts = []

    def add(name: str, text: str, x: int, y: int, fs: float, th: int) -> None:
        texts.append({"name": name, "text": text, "org": (x, y), "scale": fs, "thickness": th,
                      "rect": _text_rect(text, (x, y), fs, th)})

    # banner: verdict word left, turn label and coverage right
    turn_fs = 1.4 * k
    turn_w = _text_width(turn_label, turn_fs, t3)
    checked = coverage_text(result)
    checked_fs = _fit(checked, 0.7 * k, t2, int(w * 0.4)) if checked else 0.7 * k
    right_w = max(turn_w, _text_width(checked, checked_fs, t2) if checked else 0)
    banner = result_banner(result)
    add("verdict", banner, pad, int(100 * k), _fit(banner, 3.0 * k, t7, w - 3 * pad - right_w), t7)
    add("turn", turn_label, w - pad - turn_w, int(80 * k), turn_fs, t3)
    if checked:
        add("checked", checked, w - pad - _text_width(checked, checked_fs, t2), int(118 * k), checked_fs, t2)
    # reason: the full sentence when it fits in two lines, else the short wording
    box_w = reason_box[2] - reason_box[0]
    lines = _wrap(_pm(summary_line(result)), reason_fs, t2, box_w)
    if len(lines) > 2 or any(_text_width(line, reason_fs, t2) > box_w for line in lines):
        lines = [line for line in (short_reason(result), taken_line(result)) if line]
    _, base = cv2.getTextSize("Ag", _FONT, reason_fs, t2)
    for i, line in enumerate(lines[:2]):
        fs = _fit(line, reason_fs, t2, box_w)
        add(f"reason_{i}", line, reason_box[0], reason_box[1] + (i + 1) * line_h - base, fs, t2)
    # score: its own line, right-aligned
    score_text = f"Score: {score}"
    score_fs = 1.2 * k
    (sw, sh), sb = cv2.getTextSize(score_text, _FONT, score_fs, t3)
    score_fs = min(score_fs, score_fs * (score_box[3] - score_box[1]) / (sh + sb), _fit(score_text, score_fs, t3, box_w))
    add("score", score_text, w - pad - _text_width(score_text, score_fs, t3), score_box[3] -
        cv2.getTextSize(score_text, _FONT, score_fs, t3)[1], score_fs, t3)
    return {"boxes": boxes, "texts": texts, "top": top, "bottom": bottom}


def reel_verdict_card(result: Any, turn_label: str, score: int | str, size: tuple[int, int] = (1280, 720)) -> np.ndarray:
    """Still of a judged turn: banner, before/after side by side zoomed onto the action
    (taken stick green, moved sticks red / amber with their size), the reason in plain
    words and the running score (layout: ``verdict_card_layout``)."""
    w, h = size
    k = h / 720.0
    layout = verdict_card_layout(result, turn_label, score, size)
    card = np.full((h, w, 3), _DARK, np.uint8)
    bx = layout["boxes"]["banner"]
    cv2.rectangle(card, bx[:2], (bx[2], bx[3]), banner_colour(result.status), -1)
    top, bottom = layout["top"], layout["bottom"]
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
    for t in layout["texts"]:
        _text(card, t["text"], t["org"], t["scale"], _WHITE, thickness=t["thickness"])
    return card


def reel_table_card(rows: list[tuple[str, str, str, str]], total: int | str, size: tuple[int, int] = (1280, 720),
                    footnote: str = "") -> np.ndarray:
    """Closing card: one row per turn (turn, status, verdict word, detail), the total
    score and a footnote. Details and the footnote are shortened to fit the width."""
    w, h = size
    k = h / 720.0
    pad = int(40 * k)
    t2 = max(1, int(2 * k))
    card = np.full((h, w, 3), _DARK, np.uint8)
    _text(card, "Result", (pad, int(75 * k)), 2.0 * k, _WHITE, thickness=max(1, int(4 * k)))
    line_h = min(int(48 * k), (h - int(230 * k)) // max(len(rows), 1))
    fs = line_h / (45.0)
    y = int(135 * k)
    word_x, detail_x = int(240 * k), int(500 * k)
    for turn, status, verdict_word, detail in rows:
        colour = banner_colour(status)
        _text(card, turn, (pad, y), _fit(turn, fs, t2, word_x - pad - int(10 * k)), _WHITE, thickness=t2)
        _text(card, verdict_word, (word_x, y), _fit(verdict_word, fs, t2, detail_x - word_x - int(10 * k)), colour,
              thickness=t2)
        _text(card, _shorten(_pm(detail), fs * 0.8, t2, w - pad - detail_x), (detail_x, y), fs * 0.8, _WHITE,
              thickness=t2)
        y += line_h
    total_text = f"Total score: {total}"
    _text(card, total_text, (pad, h - int(70 * k)), _fit(total_text, 1.5 * k, max(1, int(3 * k)), w - 2 * pad), _WHITE,
          thickness=max(1, int(3 * k)))
    if footnote:
        note = _pm(footnote)
        _text(card, note, (pad, h - int(25 * k)), _fit(note, 0.8 * k, t2, w - 2 * pad), _GREY, thickness=t2)
    return card


def _pm(text: str) -> str:
    """"+-" written as the plus-minus sign."""
    return text.replace("+-", "\u00b1")


def _shorten(text: str, scale: float, thickness: int, width: int) -> str:
    """``text``, cut at a word and ended with "..." so that it is at most ``width`` wide."""
    if _text_width(text, scale, thickness) <= width:
        return text
    words = text.split()
    while words:
        words.pop()
        trial = " ".join(words).rstrip(",;:.") + "..."
        if _text_width(trial, scale, thickness) <= width:
            return trial
    return "..."


def _text_rect(text: str, org: tuple[int, int], scale: float, thickness: int) -> Rect:
    """Rectangle covered by ``text`` drawn at ``org`` (baseline-left), descenders included."""
    (tw, th), base = cv2.getTextSize(text.replace("\u00b1", "+"), _FONT, scale, thickness)
    tw = _text_width(text, scale, thickness)
    return org[0], org[1] - th - thickness, org[0] + tw, org[1] + base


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
    """``cv2.putText``; a plus-minus sign (not in the Hershey font) is drawn by hand."""
    x, y = org
    pieces = text.split("\u00b1")
    for i, piece in enumerate(pieces):
        if piece:
            if outline:
                cv2.putText(img, piece, (x, y), _FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
            cv2.putText(img, piece, (x, y), _FONT, scale, colour, thickness, cv2.LINE_AA)
            x += cv2.getTextSize(piece, _FONT, scale, thickness)[0][0]
        if i < len(pieces) - 1:
            _plus_minus(img, (x, y), scale, colour, thickness, outline)
            x += cv2.getTextSize("+", _FONT, scale, thickness)[0][0]


def _plus_minus(img: np.ndarray, org: tuple[int, int], scale: float, colour: tuple[int, int, int], thickness: int,
                outline: bool) -> None:
    """A plus-minus sign in the advance width of "+" at ``org`` (baseline-left)."""
    adv = cv2.getTextSize("+", _FONT, scale, thickness)[0][0]
    cap = cv2.getTextSize("0", _FONT, scale, thickness)[0][1]
    arm = max(2, int(0.27 * cap))
    cx, cy = org[0] + adv // 2, org[1] - int(0.58 * cap)
    x0, x1 = cx - arm, cx + arm
    segments = [((x0, cy), (x1, cy)), ((cx, cy - arm), (cx, cy + arm)), ((x0, org[1]), (x1, org[1]))]
    for colour_, th in (((0, 0, 0), thickness + 3), (colour, thickness)) if outline else ((colour, thickness),):
        for a, b in segments:
            cv2.line(img, a, b, colour_, th, cv2.LINE_AA)


def _fit(text: str, scale: float, thickness: int, width: int) -> float:
    """``scale``, made smaller so that ``text`` is at most ``width`` pixels wide."""
    w = _text_width(text, scale, thickness)
    return scale if w <= width else scale * width / w


def _text_width(text: str, scale: float, thickness: int) -> int:
    return cv2.getTextSize(text.replace("\u00b1", "+"), _FONT, scale, thickness)[0][0]


def _pad(img: np.ndarray, h: int, w: int) -> np.ndarray:
    out = np.zeros((h, w, 3), np.uint8)
    out[: img.shape[0], : img.shape[1]] = img
    return out


def _u8(img: np.ndarray) -> np.ndarray:
    return img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)
