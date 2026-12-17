"""Things that crashed or counted twice (D3 item 7): invalid stills, a clip without an event,
collinear segments far apart, a mat without colour, the camera scale at 2 and 6 px/mm."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from mikado.change import MovedSegment
from mikado.mat import estimate_mat, mat_mask
from mikado.scale import capture_scale
from mikado.stills import StillsConfig, extract_stills, hand_present
from mikado.turn import group_candidates, judge_stills
from tests.helpers import VIDEO_PX_PER_MM as P, SceneStick, render_still

REPO = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((REPO / "configs" / "judge.yaml").read_text())
STICKS = [SceneStick.at(400, 250, 10, "blue", P), SceneStick.at(500, 330, -20, "red", P)]


@pytest.mark.parametrize("before, after, word", [
    (np.zeros((128, 128, 3), np.uint8), np.zeros((128, 128, 3), np.uint8), "no picture"),
    (render_still(STICKS), render_still(STICKS, height=500, width=800), "different sizes"),
    (np.zeros((0, 0, 3), np.uint8), np.zeros((0, 0, 3), np.uint8), "not a colour picture"),
    (np.full((100, 100, 3), 120.0, np.float32), render_still(STICKS, height=100, width=100), "no picture"),
    (render_still(STICKS), np.zeros((560, 900), np.uint8), "not a colour picture"),
])
def test_invalid_stills_are_not_judged_instead_of_raising(before, after, word) -> None:
    result = judge_stills(before, after, CONFIG)
    assert result.status == "not_judged" and word in result.reason


def test_nan_in_a_still_is_not_judged() -> None:
    after = render_still(STICKS)
    after[10, 10] = np.nan
    assert judge_stills(render_still(STICKS), after, CONFIG).status == "not_judged"


def _quiet_clip(path: Path, frames: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (640, 400))
    for i in range(frames):
        writer.write(np.clip(render_still(STICKS[:1], height=400, width=640, seed=i), 0, 255).astype(np.uint8))
    writer.release()


def test_a_clip_without_an_event_does_not_use_the_same_frames_twice(tmp_path: Path) -> None:
    path = tmp_path / "quiet.avi"
    _quiet_clip(path, 40)
    stills = extract_stills(path, CONFIG)
    assert stills.before_range and stills.after_range
    assert stills.before_range[1] <= stills.after_range[0]          # disjoint frames
    assert stills.before_segment == stills.after_segment             # one quiet run


def test_the_null_check_tests_one_quiet_run_once(tmp_path: Path) -> None:
    path = tmp_path / "quiet.avi"
    _quiet_clip(path, 40)
    sys.path.insert(0, str(REPO / "scripts"))
    import judge_video
    judge_video.main([str(path), "--output", str(tmp_path / "null"), "--null-check"])
    rows = json.loads((tmp_path / "null" / "null_check.json").read_text())["pairs"]
    assert len(rows) == 1


def test_collinear_segments_far_apart_are_not_one_stick() -> None:
    """Two 9 mm segments on one line 350 mm apart are two candidates, not one 359 mm stick."""
    a = MovedSegment((100.0, 100.0), (100.0 + 9 * P, 100.0), 9.0, 0.5, 0.6, 20)
    b = MovedSegment((100.0 + 350 * P, 100.0), (100.0 + 359 * P, 100.0), 9.0, 0.5, 0.6, 20)
    groups = group_candidates([a, b], P)
    assert len(groups) == 2
    near = MovedSegment((100.0 + 40 * P, 100.0), (100.0 + 49 * P, 100.0), 9.0, 0.5, 0.6, 20)
    assert len(group_candidates([a, near], P)) == 1                  # pieces of one stick still join


def test_a_grey_mat_is_reported_unsuitable_not_classified_as_mat() -> None:
    """Reviewer's case: a uniform grey picture with a red stripe was 100% "mat"."""
    grey = np.full((300, 400, 3), 128, np.uint8)
    grey[140:150] = (40, 40, 220)
    model = estimate_mat(grey)
    assert not model.suitable and "colour" in model.reason
    assert not mat_mask(grey, model).any()
    before = np.clip(render_still(STICKS, texture=0.0), 0, 255).astype(np.uint8)
    grey_before = np.repeat(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)[..., None], 3, axis=2)
    result = judge_stills(grey_before, grey_before.copy(), CONFIG)
    assert result.status == "not_judged" and "mat" in result.reason


def _crossed_scene(px_per_mm: float):
    size = int(240 * px_per_mm)
    c = size / 2
    sticks = [SceneStick.at(c - 25 * px_per_mm, c, 90, "blue", px_per_mm),
              SceneStick.at(c + 25 * px_per_mm, c, 92, "red", px_per_mm),
              SceneStick.at(c, c - 25 * px_per_mm, 0, "yellow", px_per_mm),
              SceneStick.at(c, c + 25 * px_per_mm, 3, "green", px_per_mm)]
    taken = SceneStick.at(c, c, 45, "blue", px_per_mm)
    rng = np.random.default_rng(3)
    pile = [SceneStick.at(c + rng.uniform(-25, 25) * px_per_mm, c + rng.uniform(-25, 25) * px_per_mm,
                          rng.uniform(0, 180), "yellow", px_per_mm) for _ in range(41)]
    return sticks, taken, pile, size


@pytest.mark.parametrize("px_per_mm", [2.0, 6.0])
@pytest.mark.parametrize("configured", [False, True])
def test_hand_test_and_scale_bootstrap_use_one_camera_scale(px_per_mm, configured) -> None:
    """A 41-stick pile without a hand is not a hand, and four crossed sticks with the one on
    top taken are ok, at 2 and at 6 px/mm, with the scale configured or not (reviewer: a
    false hand and a false fault at 6 px/mm, because the hand test and the bootstrap assumed
    2 px/mm)."""
    cfg = copy.deepcopy(CONFIG)
    if configured:
        cfg["scale"]["px_per_mm"] = px_per_mm
    sticks, taken, pile, size = _crossed_scene(px_per_mm)
    pile_still = render_still(pile, height=size, width=size, px_per_mm=px_per_mm, seed=4)
    camera, _ = capture_scale(cfg, pile_still)
    assert camera == pytest.approx(px_per_mm, rel=0.25)
    assert not hand_present(pile_still, StillsConfig.from_config(cfg), camera)
    before = render_still(sticks + [taken], height=size, width=size, px_per_mm=px_per_mm, seed=1)
    after = render_still(sticks, height=size, width=size, px_per_mm=px_per_mm, seed=2)
    result = judge_stills(before, after, cfg)
    assert result.status == "ok", result.reason
    assert result.px_per_mm == pytest.approx(px_per_mm, rel=0.03)
