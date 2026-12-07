"""Stick-level evaluation against labelled photos, errors in millimetres.

Prints the raw detector proposals (once, at the lowest ``--conf``) and one row
of sticks after refine + colour per ``--conf`` value: the confidence threshold
depends on the weights and is chosen per model with this sweep.

Predicted and labelled sticks are matched by line geometry: the
prediction's mid point lies within ``--lateral-mm`` of the labelled line, the
angle differs by at most ``--angle-deg`` and the prediction covers at least
``--overlap`` of the labelled stick. Predictions are matched in order of
confidence; a prediction that only fits an already matched stick is a
duplicate, one that fits no stick is another false stick. Millimetres use the
labelled stick length (median labelled length of the image = ``sticks.length_mm``).

With ``--from-labels`` the labelled geometry (colour removed) is fed to refine +
colour instead of a model, which measures how far refinement moves correct
sticks and how well colour works on exact geometry.

Usage:
    python scripts/evaluate_sticks.py --model weights/best.pt \\
        --images datasets/mikado/images/val --labels datasets/mikado/labels/val \\
        --conf 0.15 0.2 0.25 0.3 0.35
    python scripts/evaluate_sticks.py --from-labels \\
        --images datasets/mikado/images/val --labels datasets/mikado/labels/val
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from mikado.detect import UNKNOWN_CLASS_ID, UNKNOWN_CLASS_NAME, Detector, Stick, sticks_from_label_file
from mikado.pipeline import build_observer

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


@dataclass
class Geometry:
    """Errors of one prediction relative to one labelled stick (pixels / degrees)."""

    lateral: float
    angle: float
    overlap: float
    length_ratio: float
    endpoint: float


@dataclass
class Stats:
    """Accumulated matching results of one row."""

    labelled: int = 0
    predicted: int = 0
    found: int = 0
    duplicates: int = 0
    false: int = 0
    colour_right: int = 0
    unknown_colour: int = 0
    perfect_images: int = 0
    images: int = 0
    lateral_mm: list[float] = field(default_factory=list)
    angle_deg: list[float] = field(default_factory=list)
    length_ratio: list[float] = field(default_factory=list)
    endpoint_mm: list[float] = field(default_factory=list)


def geometry(gt: Stick, pred: Stick) -> Geometry:
    """Sideways offset of the prediction's mid point from the labelled line, angle
    difference, share of the labelled stick covered, length ratio, mean end point error."""
    g1, g2 = gt.endpoints
    p1, p2 = pred.endpoints
    gv = g2 - g1
    gl = float(np.linalg.norm(gv))
    gu = gv / gl
    gn = np.array([-gu[1], gu[0]])
    pv = p2 - p1
    pl = float(np.linalg.norm(pv))
    angle = math.degrees(math.acos(min(1.0, abs(float(gu @ (pv / pl))))))
    lateral = abs(float(((p1 + p2) / 2 - g1) @ gn))
    a, b = sorted((float((p1 - g1) @ gu), float((p2 - g1) @ gu)))
    overlap = max(0.0, min(b, gl) - max(a, 0.0)) / gl
    endpoint = min(
        np.linalg.norm(p1 - g1) + np.linalg.norm(p2 - g2),
        np.linalg.norm(p1 - g2) + np.linalg.norm(p2 - g1),
    ) / 2.0
    return Geometry(lateral, angle, overlap, pl / gl, float(endpoint))


def accumulate(
    stats: Stats, gts: list[Stick], preds: list[Stick], px_per_mm: float,
    lateral_mm: float, angle_deg: float, min_overlap: float,
) -> None:
    """Match the predictions of one image and add the results to ``stats``."""
    used: dict[int, tuple[Stick, Geometry]] = {}
    duplicates = false = 0
    for pred in sorted(preds, key=lambda p: -p.confidence):
        fits = []
        for gi, gt in enumerate(gts):
            g = geometry(gt, pred)
            if g.lateral <= lateral_mm * px_per_mm and g.angle <= angle_deg and g.overlap >= min_overlap:
                fits.append((g, gi))
        free = [(g, gi) for g, gi in fits if gi not in used]
        if free:
            g, gi = min(free, key=lambda t: t[0].endpoint)
            used[gi] = (pred, g)
        elif fits:
            duplicates += 1
        else:
            false += 1
    stats.images += 1
    stats.labelled += len(gts)
    stats.predicted += len(preds)
    stats.found += len(used)
    stats.duplicates += duplicates
    stats.false += false
    stats.perfect_images += int(len(used) == len(gts) and duplicates == 0 and false == 0)
    for gi, (pred, g) in used.items():
        stats.colour_right += int(pred.class_id == gts[gi].class_id)
        stats.unknown_colour += int(pred.class_id == UNKNOWN_CLASS_ID)
        stats.lateral_mm.append(g.lateral / px_per_mm)
        stats.angle_deg.append(g.angle)
        stats.length_ratio.append(g.length_ratio)
        stats.endpoint_mm.append(g.endpoint / px_per_mm)


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def print_rows(rows: list[tuple[str, Stats]]) -> None:
    print(f"{'row':<30}| found/labelled | dup | other false | colour right (unknown) | images 100% "
          f"| sideways mm med/p90 | angle deg med/p90 | length ratio med/p10/p90 | endpoint mm med/p90")
    for name, s in rows:
        found = max(s.found, 1)
        print(
            f"{name:<30}| {s.found:4d}/{s.labelled:<4d} {100 * s.found / max(s.labelled, 1):4.0f}% "
            f"| {s.duplicates:3d} | {s.false:11d} "
            f"| {100 * s.colour_right / found:5.1f}% ({s.unknown_colour:3d})          "
            f"| {s.perfect_images:3d}/{s.images:<3d}    "
            f"| {_pct(s.lateral_mm, 50):5.2f} / {_pct(s.lateral_mm, 90):5.2f}       "
            f"| {_pct(s.angle_deg, 50):5.2f} / {_pct(s.angle_deg, 90):5.2f}     "
            f"| {_pct(s.length_ratio, 50):5.3f} / {_pct(s.length_ratio, 10):5.3f} / {_pct(s.length_ratio, 90):5.3f}    "
            f"| {_pct(s.endpoint_mm, 50):5.2f} / {_pct(s.endpoint_mm, 90):5.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stick-level evaluation (line matching, errors in mm)")
    parser.add_argument("--model", default=None, help="YOLO-OBB weights (not needed with --from-labels)")
    parser.add_argument("--images", required=True, help="Directory of labelled images")
    parser.add_argument("--labels", required=True, help="Directory of YOLO-OBB label files")
    parser.add_argument("--config", default="configs/judge.yaml", help="judge.yaml")
    parser.add_argument("--classes", default="configs/classes.yaml", help="classes.yaml with class names")
    parser.add_argument("--colours", default=None, help="Colour references (default: colour.references of the config)")
    parser.add_argument("--conf", type=float, nargs="+", default=None,
                        help="Detector confidence threshold(s); one 'after refine + colour' row per value "
                             "(default: detection.confidence_threshold of the config)")
    parser.add_argument("--from-labels", action="store_true", help="Refine + colour the labelled geometry instead of a model")
    parser.add_argument("--lateral-mm", type=float, default=1.5, help="Match: max sideways offset of the mid point")
    parser.add_argument("--angle-deg", type=float, default=5.0, help="Match: max angle difference")
    parser.add_argument("--overlap", type=float, default=0.5, help="Match: min share of the labelled stick covered")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s: %(message)s")

    if not args.from_labels and not args.model:
        parser.error("--model is required unless --from-labels is given")
    config = yaml.safe_load(Path(args.config).read_text()) or {}
    confs = sorted(set(args.conf)) if args.conf else [float(config.get("detection", {}).get("confidence_threshold", 0.25))]
    config.setdefault("detection", {})["confidence_threshold"] = confs[0]
    length_mm = float((config.get("sticks") or {}).get("length_mm", 180.0))
    class_names = {int(k): str(v) for k, v in yaml.safe_load(Path(args.classes).read_text())["names"].items()}

    observer = build_observer(None, args.config, args.colours)
    detector = None if args.from_labels else Detector.from_config(args.model, config)
    if detector is None:
        confs = confs[:1]

    raw = Stats()
    refined = {conf: Stats() for conf in confs}
    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS)
    scales: list[float] = []
    t0 = time.time()
    for image_path in images:
        label_path = Path(args.labels) / (image_path.stem + ".txt")
        if not label_path.exists():
            logger.warning("No label file for %s", image_path.name)
            continue
        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        gts = sticks_from_label_file(label_path, w, h, class_names)
        px_per_mm = float(np.median([g.length for g in gts])) / length_mm
        if detector is None:
            proposals = [replace(g, class_id=UNKNOWN_CLASS_ID, class_name=UNKNOWN_CLASS_NAME) for g in gts]
        else:
            proposals = detector.detect(image)     # at the lowest threshold; higher ones filter below
        accumulate(raw, gts, proposals, px_per_mm, args.lateral_mm, args.angle_deg, args.overlap)
        for conf in confs:
            kept = [p for p in proposals if p.confidence >= conf]
            observation = observer.observe_from_sticks(image, kept)
            if conf == confs[0]:
                scales.append(observation.px_per_mm / px_per_mm)
            accumulate(refined[conf], gts, observation.sticks, px_per_mm, args.lateral_mm, args.angle_deg,
                       args.overlap)
            logger.info("%s conf %.2f: %d labelled, %d proposals, %d refined", image_path.name, conf,
                        len(gts), len(kept), len(observation.sticks))

    source = "labels (input)" if args.from_labels else f"raw detector @ {confs[0]:g}"
    print(f"{len(images)} images in {time.time() - t0:.0f} s; "
          f"estimated / labelled scale: median {np.nanmedian(scales):.4f}, "
          f"min {np.nanmin(scales):.4f}, max {np.nanmax(scales):.4f}")
    rows = [(source, raw)]
    rows += [("after refine + colour" if detector is None else f"after refine + colour @ {conf:g}", refined[conf])
             for conf in confs]
    print_rows(rows)


if __name__ == "__main__":
    main()
