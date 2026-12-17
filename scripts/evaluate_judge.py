#!/usr/bin/env python
"""Evaluate the turn judge (``mikado.turn.judge_stills``) on labelled before/after stills.

The CSV has the columns
    before_image, after_image, expected_fault (0 or 1)
and optionally
    max_move_mm   largest movement of a stick other than the taken one (ground truth, mm)
    kinds         kind(s) of that movement, e.g. "lateral", "pivot", "axial" (several: "lateral;pivot")
Image paths are tried as given, then relative to the CSV's folder.

Printed: one line per pair, a confusion matrix (expected fault / not fault against
predicted fault / not fault, with ``unclear`` and ``not_judged`` counted separately),
and, when ``max_move_mm`` is present, the detection rate of the expected faults by
movement size (0.05-0.1, 0.1-0.2, 0.2-0.5, 0.5-1, 1-2 mm) and by kind.

Usage:
    PYTHONPATH=src:. python scripts/evaluate_judge.py --ground-truth data/turns.csv \\
        [--config configs/judge.yaml] [--px-per-mm 1.96] [--json results.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from mikado.colour import ColourClassifier  # noqa: E402
from mikado.turn import (  # noqa: E402
    STATUS_FAULT, STATUS_NOT_JUDGED, STATUS_UNCLEAR, TurnConfig, judge_stills, load_points,
)

logger = logging.getLogger("evaluate_judge")

SIZE_BINS: list[tuple[float, float]] = [(0.05, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 2.0)]
PREDICTED = ("fault", "not fault", "unclear", "not_judged")


@dataclass
class Row:
    """One labelled pair of stills."""

    before_image: Path
    after_image: Path
    expected_fault: bool
    max_move_mm: float | None = None
    kinds: list[str] = field(default_factory=list)


@dataclass
class EvalResult:
    """The judge's answer for one row."""

    before_image: str
    after_image: str
    expected_fault: bool
    status: str
    reason: str
    max_move_mm: float | None = None
    kinds: list[str] = field(default_factory=list)
    largest_displacement_mm: float | None = None

    @property
    def predicted(self) -> str:
        """fault / not fault / unclear / not_judged (ok and unfinished are "not fault")."""
        if self.status in (STATUS_FAULT, STATUS_UNCLEAR, STATUS_NOT_JUDGED):
            return "fault" if self.status == STATUS_FAULT else self.status
        return "not fault"


def resolve_image_path(value: str, csv_dir: Path) -> Path:
    """The path as given if it exists, otherwise relative to the CSV's folder."""
    path = Path(value)
    if path.exists() or path.is_absolute():
        return path
    return csv_dir / path


def read_rows(csv_path: Path) -> list[Row]:
    """Rows of the ground-truth CSV (see module docstring)."""
    rows: list[Row] = []
    with csv_path.open(newline="") as f:
        for raw in csv.DictReader(f):
            move = (raw.get("max_move_mm") or "").strip()
            kinds = [k.strip() for k in (raw.get("kinds") or "").replace("+", ";").split(";") if k.strip()]
            rows.append(Row(
                before_image=resolve_image_path(raw["before_image"].strip(), csv_path.parent),
                after_image=resolve_image_path(raw["after_image"].strip(), csv_path.parent),
                expected_fault=bool(int(raw["expected_fault"])),
                max_move_mm=float(move) if move else None,
                kinds=kinds,
            ))
    return rows


def evaluate(rows: list[Row], config: dict[str, Any], px_per_mm: float | None = None,
             classifier: ColourClassifier | None = None, points: dict[str, int] | None = None) -> list[EvalResult]:
    """Judge every row with ``judge_stills``; unreadable images count as ``not_judged``."""
    results: list[EvalResult] = []
    for row in rows:
        before = cv2.imread(str(row.before_image))
        after = cv2.imread(str(row.after_image))
        if before is None or after is None:
            logger.warning("Cannot load images: %s / %s", row.before_image, row.after_image)
            status, reason, largest = STATUS_NOT_JUDGED, "image missing", None
        else:
            r = judge_stills(before, after, config, px_per_mm, classifier, points)
            status, reason, largest = r.status, r.reason, r.largest_displacement_mm
        res = EvalResult(str(row.before_image), str(row.after_image), row.expected_fault, status, reason,
                         row.max_move_mm, row.kinds, largest)
        results.append(res)
        logger.info("%s | %s  expected=%s status=%s (%s)", row.before_image.name, row.after_image.name,
                    "fault" if row.expected_fault else "no fault", status, reason)
    return results


def confusion(results: list[EvalResult]) -> dict[str, dict[str, int]]:
    """``{expected: {predicted: count}}`` with expected in fault / not fault."""
    table = {e: {p: 0 for p in PREDICTED} for e in ("fault", "not fault")}
    for r in results:
        table["fault" if r.expected_fault else "not fault"][r.predicted] += 1
    return table


def detection_by_size(results: list[EvalResult]) -> list[dict[str, Any]]:
    """Per movement-size bin: expected faults, detected as fault, called unclear."""
    out = []
    for lo, hi in SIZE_BINS:
        sel = [r for r in results if r.expected_fault and r.max_move_mm is not None and lo <= r.max_move_mm < hi]
        out.append({"bin": f"{lo}-{hi} mm", "n": len(sel), "fault": sum(r.predicted == "fault" for r in sel),
                    "unclear": sum(r.predicted == "unclear" for r in sel)})
    return out


def detection_by_kind(results: list[EvalResult]) -> list[dict[str, Any]]:
    """Per kind of movement: expected faults, detected as fault, called unclear."""
    kinds = sorted({k for r in results if r.expected_fault for k in r.kinds})
    out = []
    for kind in kinds:
        sel = [r for r in results if r.expected_fault and kind in r.kinds]
        out.append({"kind": kind, "n": len(sel), "fault": sum(r.predicted == "fault" for r in sel),
                    "unclear": sum(r.predicted == "unclear" for r in sel)})
    return out


def report(results: list[EvalResult]) -> str:
    """The printed evaluation (see module docstring)."""
    if not results:
        return "No results to evaluate."
    table = confusion(results)
    lines = [f"Evaluation of {len(results)} turns", "",
             "| expected \\ judged | " + " | ".join(PREDICTED) + " |",
             "|---|" + "---|" * len(PREDICTED)]
    for e in ("fault", "not fault"):
        lines.append(f"| {e} | " + " | ".join(str(table[e][p]) for p in PREDICTED) + " |")
    n_fault = sum(table["fault"].values())
    n_clean = sum(table["not fault"].values())
    lines += ["",
              f"faults detected: {table['fault']['fault']}/{n_fault}; "
              f"false faults: {table['not fault']['fault']}/{n_clean}; "
              f"unclear: {table['fault']['unclear'] + table['not fault']['unclear']}; "
              f"not judged: {table['fault']['not_judged'] + table['not fault']['not_judged']}"]
    if any(r.max_move_mm is not None for r in results):
        lines += ["", "Detection rate of the expected faults by movement size:", "",
                  "| movement | expected faults | fault | unclear | rate |", "|---|---|---|---|---|"]
        for b in detection_by_size(results):
            rate = f"{100 * b['fault'] / b['n']:.0f}%" if b["n"] else "-"
            lines.append(f"| {b['bin']} | {b['n']} | {b['fault']} | {b['unclear']} | {rate} |")
        kinds = detection_by_kind(results)
        if kinds:
            lines += ["", "By kind:", "", "| kind | expected faults | fault | unclear | rate |", "|---|---|---|---|---|"]
            for k in kinds:
                rate = f"{100 * k['fault'] / k['n']:.0f}%" if k["n"] else "-"
                lines.append(f"| {k['kind']} | {k['n']} | {k['fault']} | {k['unclear']} | {rate} |")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ground-truth", required=True, type=Path, help="CSV (see above)")
    p.add_argument("--config", type=Path, default=REPO / "configs" / "judge.yaml", help="judge.yaml")
    p.add_argument("--colours", type=Path, default=None, help="colour references (default: colour.references)")
    p.add_argument("--px-per-mm", type=float, default=None, help="pixel scale (default: config, else per turn)")
    p.add_argument("--json", type=Path, default=None, help="also write the per-pair results as JSON")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    config = yaml.safe_load(args.config.read_text()) or {}
    try:
        if args.colours is not None:
            config["colour"] = dict(config.get("colour") or {}, references=str(args.colours.resolve()))
        classifier = ColourClassifier.from_config(config, base_dir=REPO)
    except (ValueError, OSError) as exc:
        logger.warning("No colour classifier: %s", exc)
        classifier = None
    classes = Path(TurnConfig.from_config(config).classes)
    points = load_points(classes if classes.is_absolute() else REPO / classes)
    results = evaluate(read_rows(args.ground_truth), config, args.px_per_mm, classifier, points)
    print(report(results))
    if args.json:
        args.json.write_text(json.dumps([asdict(r) | {"predicted": r.predicted} for r in results], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
