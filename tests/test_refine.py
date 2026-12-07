"""Tests for the stick refiner on rendered scenes with exact ground truth."""

from __future__ import annotations

import numpy as np
import pytest

from mikado.detect import Stick
from mikado.refine import RefineConfig, StickRefiner
from tests.helpers import PX_PER_MM, STICK_WIDTH_MM, SceneStick, perturb, render_scene

MM = PX_PER_MM


def _end_errors_mm(stick: Stick, truth: SceneStick) -> float:
    """Larger of the two end point errors (in mm), for the better end pairing."""
    p1, p2 = stick.endpoints
    same = max(np.linalg.norm(p1 - truth.p1), np.linalg.norm(p2 - truth.p2))
    swapped = max(np.linalg.norm(p1 - truth.p2), np.linalg.norm(p2 - truth.p1))
    return float(min(same, swapped)) / MM


def _match(sticks: list[Stick], truth: SceneStick) -> list[Stick]:
    return [s for s in sticks if _end_errors_mm(s, truth) < 10.0]


@pytest.fixture(scope="module")
def spread_scene() -> tuple[list[SceneStick], np.ndarray]:
    """Four separate sticks at different angles (no contacts)."""
    sticks = [
        SceneStick.at(450, 150, 5, "blue"),
        SceneStick.at(450, 330, -12, "red"),
        SceneStick.at(450, 560, 31, "green"),
        SceneStick.at(450, 800, 178, "yellow"),
    ]
    return sticks, render_scene(sticks, seed=11)


def test_short_rotated_proposals_snap_to_true_ends(spread_scene) -> None:
    truth, image = spread_scene
    proposals = [perturb(t, shorten=0.10, rotate_deg=1.0) for t in truth]
    result = StickRefiner().refine(image, proposals)
    assert len(result.sticks) == len(truth)
    for t in truth:
        (stick,) = _match(result.sticks, t)
        assert _end_errors_mm(stick, t) <= 0.5, t.colour
        assert stick.hidden_ends == (False, False) and not stick.cut_by_border
        assert stick.width == pytest.approx(STICK_WIDTH_MM * result.px_per_mm, rel=1e-3)


def test_scale_is_estimated_within_two_percent(spread_scene) -> None:
    truth, image = spread_scene
    proposals = [perturb(t, shorten=0.08, rotate_deg=-0.5) for t in truth]
    result = StickRefiner(RefineConfig(px_per_mm=None)).refine(image, proposals)
    assert result.px_per_mm == pytest.approx(PX_PER_MM, rel=0.02)


def test_scale_estimate_at_other_resolution() -> None:
    scale = 2.5
    truth = [SceneStick.at(300, 120 + 120 * i, 4 * i - 6, "red", px_per_mm=scale) for i in range(4)]
    image = render_scene(truth, height=620, width=600, px_per_mm=scale, seed=5)
    proposals = [perturb(t, shorten=0.1, rotate_deg=0.7, px_per_mm=scale) for t in truth]
    result = StickRefiner().refine(image, proposals)
    assert result.px_per_mm == pytest.approx(scale, rel=0.02)
    assert len(result.sticks) == 4


def test_proposal_on_empty_mat_is_dropped(spread_scene) -> None:
    truth, image = spread_scene
    empty = Stick.from_line((60.0, 440.0), (60.0 + 0.9 * 180 * MM, 470.0), STICK_WIDTH_MM * MM, confidence=0.9)
    empty_vertical = Stick.from_line((870.0, 100.0), (870.0, 800.0), STICK_WIDTH_MM * MM, confidence=0.9)
    proposals = [perturb(t, shorten=0.1) for t in truth] + [empty, empty_vertical]
    result = StickRefiner(RefineConfig(px_per_mm=PX_PER_MM)).refine(image, proposals)
    assert len(result.sticks) == len(truth)
    for t in truth:
        assert len(_match(result.sticks, t)) == 1


def test_two_proposals_on_one_stick_give_one_stick(spread_scene) -> None:
    truth, image = spread_scene
    proposals = [perturb(t, shorten=0.1, rotate_deg=0.8, confidence=0.4) for t in truth]
    duplicate = perturb(truth[1], shorten=0.15, rotate_deg=-0.6, shift_px=1.5, confidence=0.3)
    result = StickRefiner().refine(image, proposals + [duplicate])
    assert len(result.sticks) == len(truth)
    (kept,) = _match(result.sticks, truth[1])
    assert kept.confidence == pytest.approx(0.4)


def test_touching_parallel_sticks_stay_two() -> None:
    width = STICK_WIDTH_MM * MM
    a = SceneStick.at(450, 400, 2, "yellow")
    b = SceneStick.at(450, 400 + width, 2, "yellow")        # touching along the whole length
    c = SceneStick.at(450, 700, -4, "blue")
    image = render_scene([a, b, c], seed=4)
    proposals = [perturb(s, shorten=0.1, rotate_deg=0.5, confidence=conf) for s, conf in ((a, 0.5), (b, 0.4), (c, 0.6))]
    result = StickRefiner().refine(image, proposals)
    assert len(result.sticks) == 3

    def sideways(stick: Stick, t: SceneStick) -> float:
        p1, p2 = stick.endpoints
        u = (t.p2 - t.p1) / np.linalg.norm(t.p2 - t.p1)
        return abs(float(((p1 + p2) / 2 - t.p1) @ np.array([-u[1], u[0]])))

    for t in (a, b):
        on_this = [s for s in result.sticks if sideways(s, t) <= 0.5 * width]   # not on the neighbour
        assert len(on_this) == 1, t.p1
        assert _end_errors_mm(on_this[0], t) <= 1.5


def test_stick_cut_by_border_is_kept_and_marked() -> None:
    cut = SceneStick.at(150, 300, 0, "red")                  # left end 210 px outside the image
    whole = [SceneStick.at(500, 600, 10, "blue"), SceneStick.at(480, 800, -5, "green")]
    image = render_scene([cut] + whole, seed=6)
    proposals = [perturb(s, shorten=0.1) for s in whole]
    visible = Stick.from_line((0.0, 300.0), (500.0, 300.0), STICK_WIDTH_MM * MM, confidence=0.5)
    result = StickRefiner().refine(image, proposals + [visible])
    cut_sticks = [s for s in result.sticks if s.cut_by_border]
    assert len(cut_sticks) == 1
    p1, p2 = cut_sticks[0].endpoints
    xs = sorted((p1[0], p2[0]))
    assert xs[0] <= 2.0                                     # reaches the border
    assert abs(xs[1] - float(cut.p2[0])) <= 0.5 * MM        # the visible end is measured
    assert sum(not s.cut_by_border for s in result.sticks) == 2


def test_end_hidden_under_another_stick_is_placed_with_known_length() -> None:
    under = SceneStick.at(450, 400, 0, "yellow")
    # a stick on top that covers the right end of ``under`` (2.5 mm of it)
    top = SceneStick.at(float(under.p2[0]) - 1 * MM, 400, 90, "blue")
    other = SceneStick.at(420, 780, 3, "red")
    image = render_scene([under, top, other], seed=8)
    proposals = [perturb(s, shorten=0.1, rotate_deg=0.5) for s in (under, top, other)]
    result = StickRefiner(RefineConfig(px_per_mm=PX_PER_MM)).refine(image, proposals)
    (stick,) = _match(result.sticks, under)
    assert any(stick.hidden_ends)
    assert stick.length == pytest.approx(180 * MM, rel=0.02)
    assert _end_errors_mm(stick, under) <= 2.0



@pytest.mark.parametrize("beyond_mm", [
    pytest.param(10.0, marks=pytest.mark.xfail(
        strict=True,
        reason="known limit: a neighbour ending 10 mm beyond the tip at 9 deg is still taken as this stick's end")),
    12.0,
    14.0,
])
def test_end_does_not_run_onto_a_neighbour_continuing_nearly_in_line(beyond_mm: float) -> None:
    """A neighbour lies across this stick's end at a shallow angle (9 deg) and ends
    ``beyond_mm`` further out, on this stick's line. The walk runs on along the
    neighbour; its tip must not be taken as this stick's end."""
    stick = SceneStick.at(450, 400, 0, "red")
    tip = np.array([float(stick.p2[0]) + beyond_mm * MM, 400.0])
    angle = np.radians(9.0)
    u = np.array([np.cos(angle), np.sin(angle)])
    neighbour = SceneStick(tip - u * 120 * MM, tip, "blue")
    other = SceneStick.at(420, 780, 3, "yellow")
    image = render_scene([stick, neighbour, other], seed=21)
    # detector-like proposal: much too short at the free end, nearly right at the covered end
    proposal = Stick.from_line(stick.p1 + np.array([25 * MM, 0.0]), stick.p2 - np.array([2 * MM, 0.0]),
                               STICK_WIDTH_MM * MM, confidence=0.5)
    neighbour_proposal = Stick.from_line(neighbour.p1 + u * 10 * MM, neighbour.p2 - u * 5 * MM,
                                         STICK_WIDTH_MM * MM, confidence=0.5)
    result = StickRefiner(RefineConfig(px_per_mm=PX_PER_MM)).refine(
        image, [proposal, neighbour_proposal, perturb(other, shorten=0.1)])
    (refined,) = [s for s in result.sticks if abs(s.endpoints[0][1] - 400.0) < 2 and abs(s.endpoints[1][1] - 400.0) < 2]
    assert _end_errors_mm(refined, stick) <= 1.0
