"""scripts/evaluate_judge.py on a small synthetic CSV written by the test."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.evaluate_judge import detection_by_size, evaluate, main, read_rows
from tests.helpers import VIDEO_PX_PER_MM as P, SceneStick, camera_matrix, render_still, shifted

REPO = Path(__file__).resolve().parent.parent
PILE = [SceneStick.at(cx, cy, a, c, P) for cx, cy, a, c in [
    (400, 230, 10, "blue"), (460, 260, 35, "red"), (380, 300, 70, "yellow"), (450, 200, 100, "green")]]
ANCHORS = [SceneStick.at(640, 470, 8, "red", P), SceneStick.at(250, 90, 5, "blue", P)]
LONE = SceneStick.at(300, 470, -4, "yellow", P)
TAKEN = SceneStick.at(740, 280, 80, "green", P)


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("turns")
    before = render_still(PILE + ANCHORS + [LONE, TAKEN], seed=1)
    cv2.imwrite(str(folder / "before.png"), np.clip(before, 0, 255).astype(np.uint8))
    afters = {
        "legal": PILE + ANCHORS + [LONE],
        "push": PILE + ANCHORS + [shifted(LONE, 1.5)],
        "small": PILE + ANCHORS + [shifted(LONE, 0.1)],
    }
    for name, sticks in afters.items():
        img = render_still(sticks, camera_matrix((2.0, 1.0)), seed=2)
        cv2.imwrite(str(folder / f"{name}.png"), np.clip(img, 0, 255).astype(np.uint8))
    path = folder / "turns.csv"
    path.write_text("before_image,after_image,expected_fault,max_move_mm,kinds\n"
                    "before.png,legal.png,0,,\n"
                    "before.png,push.png,1,1.5,lateral\n"
                    "before.png,small.png,1,0.1,lateral\n"
                    "before.png,missing.png,0,,\n")
    return path


def test_rows_resolve_paths_relative_to_the_csv(csv_path) -> None:
    rows = read_rows(csv_path)
    assert rows[0].before_image == csv_path.parent / "before.png" and rows[0].max_move_mm is None
    assert rows[1].expected_fault and rows[1].max_move_mm == 1.5 and rows[1].kinds == ["lateral"]


def test_evaluate_and_report(csv_path, capsys) -> None:
    import yaml
    config = yaml.safe_load((REPO / "configs" / "judge.yaml").read_text())
    results = evaluate(read_rows(csv_path), config)
    assert [r.predicted for r in results] == ["not fault", "fault", "not fault", "not_judged"]
    bins = {b["bin"]: b for b in detection_by_size(results)}
    assert bins["1.0-2.0 mm"] == {"bin": "1.0-2.0 mm", "n": 1, "fault": 1, "unclear": 0}
    assert bins["0.05-0.1 mm"]["n"] == 0 and bins["0.1-0.2 mm"]["fault"] == 0
    assert main(["--ground-truth", str(csv_path)]) == 0
    out = capsys.readouterr().out
    assert "| fault | 1 | 1 | 0 | 0 |" in out            # expected fault: 1 detected, 1 missed (0.1 mm)
    assert "| not fault | 0 | 1 | 0 | 1 |" in out        # legal: ok; missing image: not judged
    assert "| lateral | 2 | 1 | 0 | 50% |" in out
