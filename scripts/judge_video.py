#!/usr/bin/env python
"""Judge recorded turns from the pixels (stills -> alignment -> change -> verdict).

The clips are the turns of one game, in the given order. Each clip gives a
before-still (pile at rest before the hand) and an after-still (pile at rest
after the hand). When a clip has no usable before-still (the hand is in view
from the first frame), the after-still of the previous clip is used.

Pixel scale: ``--px-per-mm``, else ``scale.px_per_mm`` of the config, else the
median of the per-turn estimates of the whole game (one camera; a single turn
often has no stick with two clean ends), else the configured fallback. Use
``--per-turn-scale`` to judge each turn with its own estimate instead.

Outputs in ``--output``: ``turn_NN.json`` / ``turn_NN.png`` per turn,
``summary.json``, ``summary.md``, ``overview.jpg`` (contact sheet) and
``tips.jpg`` (tips of every taken stick with the colour reading).
``--reel FILE.mp4`` writes a demo reel. ``--null-check`` instead compares the
two halves of every quiet hand-free segment of at least 16 frames (nothing
happened: the expected status is "unfinished"), measures every measurable stick
stretch and prints the largest displacement, the largest score and the thresholds
that follow from the rule in ``configs/judge.yaml`` (section ``movement``).

Example:
    PYTHONPATH=src:. python scripts/judge_video.py recordings/VID_20240215_10*.mp4 \\
        --output runs/d1/game --reel runs/d1/reel.mp4
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from mikado.colour import ColourClassifier  # noqa: E402
from mikado.scale import assumed_px_per_mm  # noqa: E402
from mikado.stills import ClipStills, average_frames, extract_stills, iter_frames  # noqa: E402
from mikado.turn import (  # noqa: E402
    STATUS_NOT_JUDGED, MovementConfig, PreparedTurn, TurnConfig, TurnResult, judge_prepared, load_points,
    prepare_or_reason,
)
from mikado.visualize import (  # noqa: E402
    contact_sheet, draw_turn_panel, reel_caption, reel_table_card, reel_title_card, reel_verdict_card,
    short_banner, tip_crops,
)

logger = logging.getLogger("judge_video")

REEL_SIZE = (1280, 720)
SLIDE_SIZE = (1920, 1080)
REEL_FPS = 30.0
OPENING_SECONDS = 2.0
VERDICT_SECONDS = 3.0
CLOSING_SECONDS = 5.0
TITLE = "Mikado Judge"
SUBTITLE = "Which stick was taken? Did another one move?"
NULL_MIN_FRAMES = 16


@dataclass
class Turn:
    """One clip as a turn: stills, where the before-still comes from, the result."""

    index: int
    clip: Path
    stills: ClipStills
    before: np.ndarray | None
    before_source: str
    prepared: PreparedTurn | None = None
    prepare_reason: str = ""
    result: TurnResult | None = None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clips", nargs="+", type=Path, help="clips of one game, in playing order")
    p.add_argument("--output", type=Path, required=True, help="output folder")
    p.add_argument("--config", type=Path, default=REPO / "configs" / "judge.yaml")
    p.add_argument("--colours", type=Path, default=None, help="colour references (default: colour.references)")
    p.add_argument("--px-per-mm", type=float, default=None, help="pixel scale override")
    p.add_argument("--per-turn-scale", action="store_true", help="judge each turn with its own scale estimate")
    p.add_argument("--reel", type=Path, default=None, help="write a demo reel (MP4)")
    p.add_argument("--reel-turns", type=str, default=None, help="turn numbers for the reel, e.g. 2,4,5")
    p.add_argument("--slides", type=Path, default=None,
                   help="write one 1920x1080 verdict card per turn and turn_table.png into this folder")
    p.add_argument("--null-check", action="store_true",
                   help="compare halves of quiet hand-free segments (nothing happened) instead of judging turns")
    p.add_argument("--null-min-frames", type=int, default=NULL_MIN_FRAMES)
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    config = yaml.safe_load(args.config.read_text()) or {}
    args.output.mkdir(parents=True, exist_ok=True)
    if args.null_check:
        return null_check(args, config)

    classifier, points = _colour_tools(args, config)
    turns = collect_turns(args.clips, config)
    for turn in turns:
        if turn.before is not None and turn.stills.after is not None:
            logger.info("Turn %d (%s): aligning and measuring", turn.index, turn.clip.name)
            turn.prepared, turn.prepare_reason = prepare_or_reason(turn.before, turn.stills.after, config,
                                                                   args.px_per_mm)
    scale, scale_source = game_scale(turns, args, config)
    for turn in turns:
        if turn.prepared is None and turn.prepare_reason:
            turn.result = TurnResult(STATUS_NOT_JUDGED, turn.prepare_reason)
        elif turn.prepared is None:
            missing = "before" if turn.before is None else "after"
            reason = turn.stills.before_reason if missing == "before" else turn.stills.after_reason
            turn.result = TurnResult(STATUS_NOT_JUDGED, f"No {missing}-still ({reason}).")
        else:
            use = None if args.per_turn_scale and args.px_per_mm is None else scale
            turn.result = judge_prepared(turn.prepared, config, use, classifier, points,
                                         px_per_mm_source=scale_source)
        turn.result.stills.update(_stills_info(turn))
        logger.info("Turn %d %s: %s - %s", turn.index, turn.clip.name, turn.result.status, turn.result.reason)
    write_outputs(turns, args.output, scale, scale_source)
    move = MovementConfig.from_config(config)
    footnote = (f"Hand-held phone video, {scale:.0f} px/mm. A stick counts as moved from "
                f"{move.min_displacement_mm:.2f} mm (and measurement score >= {move.min_score:.0f}).")
    selected = _parse_turns(args.reel_turns, len(turns))
    if args.slides:
        write_slides(turns, selected, args.slides, footnote)
    if args.reel:
        write_reel(turns, selected, args.reel, footnote)
    return 0


# ---------------------------------------------------------------------------
# turns
# ---------------------------------------------------------------------------

def collect_turns(clips: list[Path], config: dict[str, Any]) -> list[Turn]:
    """Stills of every clip; a missing before-still is the previous clip's after-still."""
    turns: list[Turn] = []
    previous: Turn | None = None
    for i, clip in enumerate(clips, start=1):
        logger.info("Clip %s: finding stills", clip.name)
        stills = extract_stills(clip, config)
        if stills.before is not None:
            before, source = stills.before, f"own start, frames {stills.before_range[0]}-{stills.before_range[1] - 1}"
        elif previous is not None and previous.stills.after is not None:
            r = previous.stills.after_range
            before, source = previous.stills.after, f"end of previous clip {previous.clip.name}, frames {r[0]}-{r[1] - 1}"
        else:
            before, source = None, f"none ({stills.before_reason})"
        turn = Turn(i, clip, stills, before, source)
        turns.append(turn)
        previous = turn
    return turns


def game_scale(turns: list[Turn], args: argparse.Namespace, config: dict[str, Any]) -> tuple[float, str]:
    """Scale for all turns: override, config, median of the turn estimates, fallback."""
    if args.px_per_mm is not None:
        return float(args.px_per_mm), "command line --px-per-mm"
    configured = (config.get("scale") or {}).get("px_per_mm")
    if configured:
        return float(configured), "config scale.px_per_mm"
    estimates = [t.prepared.scale_estimate[0] for t in turns if t.prepared and t.prepared.scale_estimate[0]]
    if estimates:
        value = float(np.median(estimates))
        logger.info("Pixel scale: median of %d turn estimates %s = %.3f px/mm",
                    len(estimates), [round(e, 3) for e in estimates], value)
        return value, f"median of {len(estimates)} turn estimates of this game"
    fallback = assumed_px_per_mm(config)
    return fallback, "fallback (assumed camera scale, scale.assumed_px_per_mm)"


def _stills_info(turn: Turn) -> dict[str, Any]:
    s = turn.stills
    return {
        "clip": turn.clip.name,
        "before_source": turn.before_source,
        "after_frames": None if s.after_range is None else [s.after_range[0], s.after_range[1] - 1],
        "after_reason": s.after_reason,
        "frames": s.n_frames,
    }


def _colour_tools(args: argparse.Namespace, config: dict[str, Any]) -> tuple[ColourClassifier | None, dict[str, int]]:
    try:
        if args.colours is not None:
            config = dict(config)
            config["colour"] = dict(config.get("colour") or {}, references=str(args.colours.resolve()))
        classifier = ColourClassifier.from_config(config, base_dir=REPO)
    except (ValueError, OSError) as exc:
        logger.warning("No colour classifier: %s", exc)
        classifier = None
    classes = Path(TurnConfig.from_config(config).classes)
    points = load_points(classes if classes.is_absolute() else REPO / classes)
    return classifier, points


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------

def write_outputs(turns: list[Turn], out: Path, scale: float, scale_source: str) -> None:
    panels = []
    tips = []
    rows = []
    tally = _Tally()
    for turn in turns:
        r = turn.result
        assert r is not None
        tally.add(r)
        stem = f"turn_{turn.index:02d}"
        (out / f"{stem}.json").write_text(json.dumps(r.to_dict(), indent=2))
        panel = draw_turn_panel(r, f"Turn {turn.index}: {turn.clip.name}")
        cv2.imwrite(str(out / f"{stem}.png"), panel)
        panels.append(panel)
        for k, t in enumerate(r.taken):
            label = (f"Turn {turn.index} ({turn.clip.name}), taken stick {k + 1}: left = end 1, right = end 2\n"
                     f"classifier: {t.classifier_colour} (margin {t.colour_confidence:.2f}, "
                     f"distance {t.colour_distance:.1f}) -> shown: {t.colour}, "
                     f"{'points pending' if t.points is None else str(t.points) + ' pt'}"
                     f"{' (' + t.colour_note + ')' if t.colour_note else ''}")
            tips.append(tip_crops(r.before, t.p1, t.p2, r.px_per_mm or scale, label))
        rows.append(_row(turn, tally.text()))
    cv2.imwrite(str(out / "overview.jpg"), contact_sheet(panels, columns=2), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if tips:
        width = max(t.shape[1] for t in tips)
        sheet = np.vstack([np.pad(t, ((0, 6), (0, width - t.shape[1]), (0, 0)), constant_values=255) for t in tips])
        cv2.imwrite(str(out / "tips.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    summary = {"px_per_mm": scale, "px_per_mm_source": scale_source, "total_score": tally.score,
               "pending_points_turns": tally.pending, "turns": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text(_markdown(rows, scale, scale_source, tally.text()))
    logger.info("Wrote %d turns to %s (score %s)", len(turns), out, tally.text())


class _Tally:
    """Running score; ok turns with an unknown colour are counted as pending, not as 0."""

    def __init__(self) -> None:
        self.score = 0
        self.pending = 0

    def add(self, r: TurnResult) -> None:
        if r.points is None:
            self.pending += 1
        else:
            self.score += r.points

    def text(self) -> str:
        return f"{self.score}" + (f" (+{self.pending} pending)" if self.pending else "")


def _row(turn: Turn, score: str) -> dict[str, Any]:
    r = turn.result
    assert r is not None
    return {
        "turn": turn.index,
        "clip": turn.clip.name,
        "before_source": turn.before_source,
        "correlation": None if not r.alignment else round(float(r.alignment["correlation"]), 4),
        "shift_px": None if not r.alignment else round(float(r.alignment["centre_shift_px"]), 1),
        "reference": _reference_cell(r.alignment),
        "stick_shift_mm": _round(r.alignment.get("stick_shift_mm"), 3) if r.alignment else None,
        "mat_residual_mm": _round(r.alignment.get("mat_residual_mm"), 3) if r.alignment else None,
        "taken": len(r.taken),
        "taken_length_mm": [round(t.length_mm, 1) for t in r.taken],
        "moved": len(r.moved_sticks),
        "moved_sticks": [
            {"displacement_mm": round(m.displacement_mm, 3), "standard_error_mm": round(m.standard_error_mm, 4),
             "score": round(m.score, 1), "stretch_length_mm": round(m.length_mm, 1),
             "n_stations": m.n_stations, "allowance_mm": round(m.allowance_mm, 3), "hint": m.hint, "state": m.state,
             "change_score": round(m.change_score, 2)}
            for m in r.moved_sticks],
        "candidate_segments": len(r.moved),
        "measured_candidates": len(r.measured),
        "unmeasured_candidates": len(r.unmeasured),
        "largest_unmeasured_change_score": round(max((u.change_score for u in r.unmeasured), default=0.0), 2),
        "confirmed": sum(1 for m in r.moved_sticks if m.confirmed),
        "largest_displacement_mm": None if r.largest_displacement_mm is None else round(r.largest_displacement_mm, 3),
        "largest_score": None if r.largest_score is None else round(r.largest_score, 1),
        "largest_change_score": None if r.largest_change_score is None else round(r.largest_change_score, 3),
        "checked_fraction": None if r.checked_fraction is None else round(r.checked_fraction, 3),
        "status": r.status,
        "colour": ", ".join(f"{t.colour} ({t.classifier_colour} {t.colour_confidence:.2f})" for t in r.taken),
        "points": r.points,
        "score": score,
        "reason": r.reason,
    }


def _round(value: Any, digits: int) -> Any:
    return None if value is None else round(float(value), digits)


def _reference_cell(alignment: dict[str, Any]) -> str:
    """Reference of the alignment and its quality, e.g. "mat ok (similarity; textured 22%, 0.014 mm)"."""
    if not alignment:
        return ""
    q = alignment.get("quality") or {}
    ok = "ok" if alignment.get("reference_ok") else "NOT usable"
    if alignment.get("reference") == "mat":
        detail = (f"{alignment.get('model', '')}; textured {100 * (q.get('texture_fraction') or 0):.0f}%, "
                  f"{q.get('texture_cells', 0)}/9 cells")
        if q.get("corner_error_px") is not None:
            detail += f", corner {q['corner_error_px']:.3f} px"
        return f"mat {ok} ({detail})"
    return f"{alignment.get('reference')} {ok}"


def _moved_cell(m: dict[str, Any]) -> str:
    """One moved stick in the summary table: displacement +- s.e., score, stretch, state."""
    hint = f" (review hint {m['allowance_mm']:.2f}, {m['hint']})" if m["allowance_mm"] >= 0.005 else ""
    return (f"{m['displacement_mm']:.2f} +- {m['standard_error_mm']:.3f}, score {m['score']:.0f}{hint}, "
            f"{m['stretch_length_mm']:.0f} mm, {m['state']}")


def _markdown(rows: list[dict[str, Any]], scale: float, source: str, score: str) -> str:
    lines = [
        "# Judged turns (pixel path)", "",
        f"Pixel scale {scale:.3f} px/mm ({source}). Total score {score}.", "",
        "| Turn | Clip | Before-still | Reference (quality) | Camera shift px | Sticks vs mat mm | Mat residual mm | Taken (mm) | Moved sticks: displacement +- s.e. mm, score, stretch mm, state | Largest measured mm (score) | Unmeasured candidates (largest change score) | Checked | Status | Colour (classifier, margin) | Points |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        taken = f"{r['taken']} ({', '.join(str(x) for x in r['taken_length_mm'])})" if r["taken"] else "0"
        moved = "<br>".join(_moved_cell(m) for m in r["moved_sticks"]) or "none"
        checked = "" if r["checked_fraction"] is None else f"{100 * r['checked_fraction']:.0f}%"
        largest = "" if r["largest_displacement_mm"] is None else \
            f"{r['largest_displacement_mm']:.2f} ({r['largest_score']:.0f})"
        points = "pending" if r["points"] is None else r["points"]
        lines.append(
            f"| {r['turn']} | {r['clip']} | {r['before_source']} | {r['reference']} | {r['shift_px']} | "
            f"{r['stick_shift_mm']} | {r['mat_residual_mm']} | {taken} | "
            f"{moved} | {largest} | {r['unmeasured_candidates']} ({r['largest_unmeasured_change_score']}) | {checked} | "
            f"{r['status']} | {r['colour']} | {points} |"
        )
    lines += ["", "Reasons:", ""] + [f"- Turn {r['turn']}: {r['reason']}" for r in rows]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# reel
# ---------------------------------------------------------------------------

def write_slides(turns: list[Turn], selected: list[int], folder: Path, footnote: str) -> None:
    """One 1920x1080 verdict card per selected turn and the closing table."""
    folder.mkdir(parents=True, exist_ok=True)
    tally = _Tally()
    rows = []
    for turn in turns:
        r = turn.result
        assert r is not None
        tally.add(r)
        if turn.index not in selected:
            continue
        cv2.imwrite(str(folder / f"turn_{turn.index:02d}.png"),
                    reel_verdict_card(r, f"Turn {turn.index}", tally.text(), SLIDE_SIZE))
        rows.append((f"Turn {turn.index}", r.status, short_banner(r), _short_detail(r)))
    cv2.imwrite(str(folder / "turn_table.png"), reel_table_card(rows, tally.text(), SLIDE_SIZE, footnote))
    logger.info("Wrote %d slides to %s", len(rows) + 1, folder)


def write_reel(turns: list[Turn], selected: list[int], path: Path, footnote: str) -> None:
    """Opening card, then per selected turn the clip with a caption and a verdict card;
    a closing table. Tries the AVFoundation H.264 encoder first (about half the size
    of the FFmpeg one), then FFmpeg H.264, then MPEG-4 Part 2."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for name, backend, codec in (("avfoundation", cv2.CAP_AVFOUNDATION, "avc1"), ("ffmpeg", cv2.CAP_FFMPEG, "avc1"),
                                 ("ffmpeg", cv2.CAP_FFMPEG, "mp4v")):
        count = _write_reel_with(backend, codec, turns, selected, path, footnote)
        if count is None:
            continue
        check = cv2.VideoCapture(str(path))
        read = 0
        while check.read()[0]:
            read += 1
        check.release()
        if read > 0:
            size_mb = path.stat().st_size / 1e6
            print(f"reel: {path} backend={name} codec={codec} frames_written={count} frames_read={read} "
                  f"duration_s={read / REEL_FPS:.1f} size_mb={size_mb:.1f}")
            return
        logger.warning("Reel written with %s/%s cannot be read back; trying the next one", name, codec)
    raise RuntimeError("could not write a readable reel")


def _write_reel_with(backend: int, codec: str, turns: list[Turn], selected: list[int], path: Path,
                     footnote: str) -> int | None:
    path.unlink(missing_ok=True)          # AVFoundation does not overwrite an existing file
    writer = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*codec), REEL_FPS, REEL_SIZE)
    if not writer.isOpened():
        logger.warning("Codec %s not available on this backend", codec)
        return None
    count = 0
    tally = _Tally()
    rows = []

    def hold(image: np.ndarray, seconds: float) -> None:
        nonlocal count
        for _ in range(int(seconds * REEL_FPS)):
            writer.write(image)
            count += 1

    try:
        hold(reel_title_card(TITLE, SUBTITLE, REEL_SIZE), OPENING_SECONDS)
        for turn in turns:
            r = turn.result
            assert r is not None
            tally.add(r)
            if turn.index not in selected:
                continue
            label = f"Turn {turn.index}"
            for frame in iter_frames(turn.clip):
                writer.write(reel_caption(_fit(frame), label))
                count += 1
            hold(reel_verdict_card(r, label, tally.text(), REEL_SIZE), VERDICT_SECONDS)
            rows.append((label, r.status, short_banner(r), _short_detail(r)))
        hold(reel_table_card(rows, tally.text(), REEL_SIZE, footnote), CLOSING_SECONDS)
    finally:
        writer.release()
    return count


def _short_detail(r: TurnResult) -> str:
    """A few plain words per turn for the closing table."""
    if r.status == STATUS_NOT_JUDGED:
        return "could not be judged"
    if len(r.taken) >= 2:
        return f"{len(r.taken)} sticks left their place"
    taken = "" if not r.taken else (f"{r.taken[0].colour} taken, " if r.taken[0].colour != "unknown"
                                    else "stick taken, ")
    if not r.moved_sticks:
        if r.status == "unclear":
            return f"{taken}check: {'no independent reference' if 'reference' in r.reason else 'stick not measurable'}"
        return f"{taken}nothing else moved"
    largest = max(m.displacement_mm for m in r.moved_sticks)
    if r.status == "fault":
        return f"{taken}another stick moved {largest:.1f} mm"
    if any(m.state == "weak" for m in r.moved_sticks):
        why = "weak evidence"
    elif "moved together" in r.reason:
        why = "sticks moved together vs the mat"
    else:
        why = "alignment uncertain"
    return f"{taken}maybe moved {largest:.1f} mm ({why})"


def _fit(frame: np.ndarray) -> np.ndarray:
    if (frame.shape[1], frame.shape[0]) == REEL_SIZE:
        return frame
    return cv2.resize(frame, REEL_SIZE, interpolation=cv2.INTER_AREA)


def _parse_turns(text: str | None, n: int) -> list[int]:
    if not text:
        return list(range(1, n + 1))
    return [int(x) for x in text.split(",") if x.strip()]


# ---------------------------------------------------------------------------
# null check
# ---------------------------------------------------------------------------

def null_check(args: argparse.Namespace, config: dict[str, Any]) -> int:
    """Halves of every quiet hand-free segment of at least ``--null-min-frames`` frames
    at either end of a clip: nothing happened, so nothing must be taken or moved.

    Every measurable stretch of each pair is measured (``measure_all``); the rule of
    ``configs/judge.yaml`` turns the largest displacement and the largest z into the
    thresholds ``movement.min_displacement_mm`` and ``movement.min_score``."""
    pairs = []
    for clip in args.clips:
        stills = extract_stills(clip, config)
        tested: set[tuple[int, int]] = set()
        for name, seg in (("start", stills.before_segment), ("end", stills.after_segment)):
            if seg is None or seg[1] - seg[0] < args.null_min_frames or tuple(seg) in tested:
                continue                    # a clip with one quiet run: that segment is tested once
            tested.add(tuple(seg))
            a0, a1 = seg
            mid = (a0 + a1) // 2
            first, second = average_frames(clip, a0, mid), average_frames(clip, mid, a1)
            prep, reason = prepare_or_reason(first, second, config, args.px_per_mm)
            if prep is None:
                print(f"{clip.name} {name}: not judged ({reason})")
                continue
            pairs.append((clip, name, a0, a1, mid, prep))
    # scale: override, else per pair (its own estimate, else the assumed camera scale); the
    # clips may come from several games or cameras, so no common median is taken
    scale, source = (float(args.px_per_mm), "command line") if args.px_per_mm is not None else (None, None)
    rows = []
    for clip, name, a0, a1, mid, prep in pairs:
        r = judge_prepared(prep, config, scale, None, None, px_per_mm_source=source, measure_all=True)
        reading = r.largest_change_score or 0.0
        row = {
            "clip": clip.name, "segment": name, "frames": [a0, a1 - 1], "halves": [mid - a0, a1 - mid],
            "status": r.status, "taken": len(r.taken), "moved": len(r.moved_sticks),
            "candidates": len(r.moved), "unmeasured": len(r.unmeasured),
            "correlation": round(float(r.alignment.get("correlation", float("nan"))), 4),
            "px_per_mm": round(float(r.px_per_mm or 0.0), 3), "px_per_mm_source": r.px_per_mm_source,
            "largest_displacement_mm": round(r.largest_displacement_mm or 0.0, 4),
            "largest_score": round(r.largest_score or 0.0, 2),
            "largest_change_score": round(reading, 3),
            "reference": _reference_cell(r.alignment),
            "stick_shift_mm": _round(r.alignment.get("stick_shift_mm"), 3),
            "mat_residual_mm": _round(r.alignment.get("mat_residual_mm"), 3),
            "checked_fraction": None if r.checked_fraction is None else round(r.checked_fraction, 3),
        }
        rows.append(row)
        print(f"{clip.name} {name:5s} frames {a0}-{a1 - 1}: status {r.status}, taken {len(r.taken)}, "
              f"moved {row['moved']} (candidates {row['candidates']}, unmeasured {row['unmeasured']}), "
              f"largest displacement {row['largest_displacement_mm']:.3f} mm, largest score {row['largest_score']:.1f}, "
              f"change score {reading:.3f}, checked {row['checked_fraction']}, {row['reference']}, "
              f"sticks vs mat {row['stick_shift_mm']} mm, mat residual {row['mat_residual_mm']} mm "
              f"(scale {row['px_per_mm']} px/mm, {r.px_per_mm_source})")
    if not rows:
        print("no segment long enough")
        return 1
    worst_d = max(rows, key=lambda r: r["largest_displacement_mm"])
    worst_z = max(rows, key=lambda r: r["largest_score"])
    worst_1 = max(rows, key=lambda r: r["largest_change_score"])
    ok = all(r["status"] == "unfinished" for r in rows)
    move = MovementConfig.from_config(config)
    derived = {"min_displacement_mm": round(1.5 * worst_d["largest_displacement_mm"], 3),
               "min_score": round(1.5 * worst_z["largest_score"], 1)}
    print(f"pairs: {len(rows)}, all unfinished: {ok}")
    print(f"largest displacement {worst_d['largest_displacement_mm']:.3f} mm ({worst_d['clip']} {worst_d['segment']}); "
          f"largest score {worst_z['largest_score']:.1f} ({worst_z['clip']} {worst_z['segment']}); "
          f"largest change score {worst_1['largest_change_score']:.3f}")
    print(f"rule: min_displacement_mm = 1.5 x {worst_d['largest_displacement_mm']:.3f} = "
          f"{derived['min_displacement_mm']:.3f} (configured {move.min_displacement_mm}); "
          f"min_score = 1.5 x {worst_z['largest_score']:.1f} = {derived['min_score']:.1f} "
          f"(configured {move.min_score})")
    (args.output / "null_check.json").write_text(json.dumps(
        {"pairs": rows, "largest_displacement": worst_d, "largest_score": worst_z, "derived_thresholds": derived,
         "configured": {"min_displacement_mm": move.min_displacement_mm, "min_score": move.min_score}},
        indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
