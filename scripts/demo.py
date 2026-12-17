#!/usr/bin/env python
"""Demo of the Mikado judge (``mikado.turn.judge_stills``): an image pair or a live camera.

The judge works on the pixels of a before- and an after-still: alignment, the taken
stick, precise movement of the other sticks, verdict (ok / fault / unclear /
unfinished / not judged). No detector is needed.

Mode 1 (image pair): load the before- and after-image, judge, show the result.
Mode 2 (live camera): press 'b' to capture the before-still, 'a' for the after-still;
the judge runs on 'a'. Each still is the average of ``--frames`` frames (less noise).
Press 'q' to quit.

Usage:
    # Image pair mode
    PYTHONPATH=src:. python scripts/demo.py --before before.png --after after.png

    # Image pair mode without a window, picture saved to a file
    PYTHONPATH=src:. python scripts/demo.py --before before.png --after after.png \\
        --output result.png --no-show

    # Live camera mode
    PYTHONPATH=src:. python scripts/demo.py --camera 0
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from mikado.colour import ColourClassifier  # noqa: E402
from mikado.turn import TurnConfig, TurnResult, judge_stills, load_points  # noqa: E402
from mikado.visualize import draw_turn_panel, result_banner  # noqa: E402

logger = logging.getLogger("demo")


class Judge:
    """``judge_stills`` with the configuration, colour classifier and points loaded once."""

    def __init__(self, config: dict[str, Any], colours: Path | None = None, px_per_mm: float | None = None) -> None:
        self.config = config
        self.px_per_mm = px_per_mm
        try:
            cfg = dict(config)
            if colours is not None:
                cfg["colour"] = dict(cfg.get("colour") or {}, references=str(colours.resolve()))
            self.classifier: ColourClassifier | None = ColourClassifier.from_config(cfg, base_dir=REPO)
        except (ValueError, OSError) as exc:
            logger.warning("No colour classifier: %s", exc)
            self.classifier = None
        classes = Path(TurnConfig.from_config(config).classes)
        self.points = load_points(classes if classes.is_absolute() else REPO / classes)

    def __call__(self, before: np.ndarray, after: np.ndarray) -> tuple[TurnResult, np.ndarray]:
        """Judge one turn; returns the result and its picture (before | aligned after)."""
        result = judge_stills(before, after, self.config, self.px_per_mm, self.classifier, self.points)
        print_result(result)
        return result, draw_turn_panel(result, "Mikado Judge")


def print_result(result: TurnResult) -> None:
    """The verdict in a few lines."""
    print(f"\nVerdict: {result_banner(result)} ({result.status}) - {result.reason}")
    for t in result.taken:
        print(f"  taken: {t.length_mm:.0f} mm, colour {t.colour}")
    for m in result.moved_sticks:
        print(f"  moved: {m.displacement_mm:.2f} +- {m.standard_error_mm:.3f} mm, score {m.score:.0f}, "
              f"stretch {m.length_mm:.0f} mm, {m.state}")
    if result.checked_fraction is not None:
        print(f"  checked {100 * result.checked_fraction:.0f}% of the stick edges")


def demo_image_pair(args: argparse.Namespace, judge: Judge) -> int:
    """Judge a before/after image pair."""
    before = cv2.imread(args.before)
    after = cv2.imread(args.after)
    if before is None or after is None:
        logger.error("Cannot load images: %s / %s", args.before, args.after)
        return 1
    result, vis = judge(before, after)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.output, vis)
        print(f"Saved picture -> {args.output}")
    if not args.no_show:
        cv2.imshow("Mikado Judge - " + result_banner(result), vis)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def _capture_still(cap: cv2.VideoCapture, frames: int) -> np.ndarray | None:
    """Average of ``frames`` consecutive camera frames (float32)."""
    total, count = None, 0
    for _ in range(max(1, frames)):
        ok, frame = cap.read()
        if not ok:
            break
        total = frame.astype(np.float64) if total is None else total + frame
        count += 1
    return None if total is None else (total / count).astype(np.float32)


def demo_live_camera(args: argparse.Namespace, judge: Judge) -> int:
    """Live camera: 'b' captures the before-still, 'a' the after-still and judges."""
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        logger.error("Cannot open camera %d", args.camera)
        return 1
    before: np.ndarray | None = None
    result_vis: np.ndarray | None = None
    print("\nLive camera mode:\n  'b' capture BEFORE\n  'a' capture AFTER and judge\n  'q' quit\n")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        display = frame.copy()
        text = "BEFORE captured - press 'a' for AFTER" if before is not None else "Press 'b' to capture BEFORE"
        cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.imshow("Mikado Judge - Live", display)
        if result_vis is not None:
            cv2.imshow("Mikado Judge - Result", result_vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("b"):
            before = _capture_still(cap, args.frames)
            result_vis = None
            print("Before-still captured.")
        elif key == ord("a"):
            if before is None:
                print("Capture the before-still first (press 'b')")
                continue
            after = _capture_still(cap, args.frames)
            if after is None:
                continue
            print("Judging...")
            _, result_vis = judge(before, after)
            before = after                     # the after-still is the next before-still
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mikado judge demo: image pair or live camera",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--config", default=str(REPO / "configs" / "judge.yaml"))
    parser.add_argument("--colours", type=Path, default=None, help="colour references (default: colour.references)")
    parser.add_argument("--px-per-mm", type=float, default=None, help="pixel scale (default: config, else per turn)")
    parser.add_argument("--before", help="before-still (image)")
    parser.add_argument("--after", help="after-still (image)")
    parser.add_argument("--output", default=None, help="save the picture to this path")
    parser.add_argument("--no-show", action="store_true", help="do not open a window (image pair mode)")
    parser.add_argument("--camera", type=int, default=None, help="camera device index")
    parser.add_argument("--frames", type=int, default=10, help="frames averaged per still (live camera)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    config = yaml.safe_load(Path(args.config).read_text()) or {}
    judge = Judge(config, args.colours, args.px_per_mm)
    if args.camera is not None:
        return demo_live_camera(args, judge)
    if args.before and args.after:
        return demo_image_pair(args, judge)
    parser.error("Provide either --camera or both --before and --after")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
