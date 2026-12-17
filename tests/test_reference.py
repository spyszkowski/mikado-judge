"""The coordinate system comes from the mat, not from the sticks (fine_alignment.reference).

Reviewer's counterexamples: with the sticks as the alignment reference, a push of one of few
remaining sticks was explained as camera motion. All scenes: a mat with visible texture
(the renderer's default), a camera that does not move, then the same with a moved camera.
"""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from mikado.align import FineAlignConfig, align_stills
from mikado.measure import measure_stick
from mikado.turn import judge_stills
from tests.helpers import VIDEO_PX_PER_MM as P, SceneStick, camera_matrix, distance_to_line, render_still, shifted

REPO = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((REPO / "configs" / "judge.yaml").read_text())

PILE = [SceneStick.at(cx, cy, a, c, P) for cx, cy, a, c in [
    (400, 230, 10, "blue"), (460, 260, 35, "red"), (380, 300, 70, "yellow"), (450, 200, 100, "green"),
    (420, 280, 135, "blue"), (470, 240, 160, "red"), (390, 250, -20, "yellow")]]
LONE = SceneStick.at(300, 470, -4, "yellow", P)
TAKEN = SceneStick.at(740, 280, 80, "green", P)
S1 = SceneStick.at(350, 200, 10, "blue", P)
S2 = SceneStick.at(450, 400, -15, "red", P)
CAMERAS = {"fixed": None, "moved": camera_matrix((5.3, -3.7), 0.4)}


def _with_reference(reference: str) -> dict:
    cfg = copy.deepcopy(CONFIG)
    cfg["fine_alignment"]["reference"] = reference
    return cfg


def test_the_default_reference_is_the_mat() -> None:
    assert FineAlignConfig.from_config(CONFIG).reference == "mat"


@pytest.mark.parametrize("camera", list(CAMERAS))
def test_a_lone_stick_pushed_0_6mm_is_measured_in_full(camera) -> None:
    """Before (sticks as reference): 0.21 mm of 0.6 mm."""
    before = render_still(PILE + [LONE, TAKEN], seed=1)
    after = render_still(PILE + [shifted(LONE, 0.6)], CAMERAS[camera], seed=2)
    result = judge_stills(before, after, CONFIG)
    assert result.alignment["reference"] == "mat" and result.alignment["reference_ok"]
    on_lone = [m for m in result.measured if distance_to_line(np.array(m.p1), LONE.p1, LONE.p2) < 1.0 * P]
    assert on_lone, [m.p1 for m in result.measured]
    assert on_lone[0].displacement_mm == pytest.approx(0.6, abs=0.1)
    assert result.status == "fault", result.reason


@pytest.mark.parametrize("camera", list(CAMERAS))
def test_two_sticks_remain_and_one_is_pushed_2mm_is_a_fault(camera) -> None:
    """Before: ok (the push was taken as camera motion)."""
    before = render_still([S1, S2, TAKEN], seed=1)
    after = render_still([S1, shifted(S2, 2.0)], CAMERAS[camera], seed=2)
    result = judge_stills(before, after, CONFIG)
    assert result.alignment["reference_ok"]
    assert result.status == "fault", result.reason
    assert len(result.taken) == 1
    (moved,) = result.moved_sticks
    assert distance_to_line(np.array(moved.p1), S2.p1, S2.p2) < 2.5 * P
    assert moved.displacement_mm == pytest.approx(2.0, rel=0.15)


@pytest.mark.parametrize("camera", list(CAMERAS))
def test_one_stick_remains_and_is_pushed_4mm_is_never_ok(camera) -> None:
    before = render_still([S2, TAKEN], seed=1)
    after = render_still([shifted(S2, 4.0)], CAMERAS[camera], seed=2)
    result = judge_stills(before, after, CONFIG)
    assert result.status in ("fault", "unclear"), result.reason


@pytest.mark.parametrize("camera", list(CAMERAS))
def test_the_mat_alignment_is_not_pulled_by_a_pushed_stick(camera) -> None:
    """The warp found on the mat maps the mat (and the sticks that stayed) to within
    0.05 px, although one of the two remaining sticks moved by 2 mm."""
    before = render_still([S1, S2, TAKEN], seed=1)
    after = render_still([S1, shifted(S2, 2.0)], CAMERAS[camera], seed=2)
    al = align_stills(before, after, FineAlignConfig.from_config(CONFIG), P)
    assert al.reference_ok and al.reference == "mat"
    truth = np.eye(3) if CAMERAS[camera] is None else CAMERAS[camera]
    pts = np.stack(np.meshgrid(np.linspace(60, 840, 8), np.linspace(60, 500, 5)), -1).reshape(1, -1, 2)
    back = cv2.perspectiveTransform(cv2.perspectiveTransform(pts.astype(np.float64), truth), al.homography)
    assert np.abs(back - pts).max() < 0.05
    assert al.quality["stick_shift_px"] < 0.05            # S1 stayed: the sticks did not move together


def test_sticks_that_moved_together_relative_to_the_mat_are_not_ok() -> None:
    """The cloth stays, every remaining stick moved by 0.8 mm in the same direction (the
    mat slid under them, or they were pushed together): not ok."""
    before = render_still([S1, S2, TAKEN], seed=1)
    push = camera_matrix((0.0, 0.8 * P))
    after_sticks = [SceneStick(*(cv2.perspectiveTransform(np.array([[s.p1, s.p2]], np.float64), push)[0]), s.colour)
                    for s in (S1, S2)]
    result = judge_stills(before, render_still(after_sticks, seed=2), CONFIG)
    assert result.alignment["stick_shift_mm"] == pytest.approx(0.8, abs=0.1)
    assert result.status == "unclear", result.reason
    assert "moved together" in result.reason


def test_without_mat_texture_and_a_moving_camera_there_is_no_independent_reference() -> None:
    before = render_still([S1, S2, TAKEN], seed=1, texture=0.0)
    after = render_still([S1, S2], CAMERAS["moved"], seed=2, texture=0.0)
    result = judge_stills(before, after, CONFIG)
    assert not result.alignment["reference_ok"]
    assert result.status == "unclear" and "no independent reference" in result.reason


@pytest.mark.parametrize("push_mm, expected", [(0.0, "ok"), (2.0, "fault")])
def test_with_a_fixed_camera_the_identity_reference_needs_no_texture(push_mm, expected) -> None:
    cfg = _with_reference("identity")
    before = render_still([S1, S2, TAKEN], seed=1, texture=0.0)
    after = render_still([S1, shifted(S2, push_mm)], seed=2, texture=0.0)
    result = judge_stills(before, after, cfg)
    assert result.alignment["reference"] == "identity" and result.alignment["reference_ok"]
    assert result.status == expected, result.reason


def test_the_legacy_stick_reference_is_never_ok() -> None:
    cfg = _with_reference("sticks")
    before = render_still([S1, S2, TAKEN], seed=1)
    result = judge_stills(before, render_still([S1, S2], seed=2), cfg)
    assert not result.alignment["reference_ok"]
    assert result.status == "unclear" and "no independent reference" in result.reason


def test_an_unknown_reference_is_refused() -> None:
    with pytest.raises(ValueError):
        align_stills(render_still([S1]), render_still([S1]), FineAlignConfig(reference="table"))


def test_the_measurement_on_the_mat_reference_matches_the_truth() -> None:
    """The precise measurement on stills aligned on the mat reads the pushed lone stick
    within 0.1 mm also when the camera moved (it used to read a third)."""
    before = render_still(PILE + [LONE, TAKEN], seed=1)
    after = render_still(PILE + [shifted(LONE, 0.6)], CAMERAS["moved"], seed=2)
    al = align_stills(before, after, FineAlignConfig.from_config(CONFIG), P)
    m = measure_stick(before, al.aligned_after, LONE.p1, LONE.p2, P)
    assert m is not None and m.displacement_mm == pytest.approx(0.6, abs=0.1)
