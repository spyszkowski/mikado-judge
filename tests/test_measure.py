"""Precise measurement of a stick stretch (mikado.measure) and the two-stage movement
detection of the turn judge, on synthetic stills at the scale of the real clips (2 px/mm)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from mikado.change import ChangeConfig, compute_masks
from mikado.measure import (
    CLEAN, MeasureConfig, find_stretch, measure_stick, measure_stretch, survey_coverage, to_grey,
)
from mikado.turn import MovementConfig, judge_stills
from tests.helpers import VIDEO_PX_PER_MM as P, SceneStick, camera_matrix, render_still, shifted

REPO = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((REPO / "configs" / "judge.yaml").read_text())
MOVE = MovementConfig.from_config(CONFIG)
MCFG = MeasureConfig.from_config(CONFIG)

LONE = SceneStick.at(450, 280, 17, "yellow", P)
CROSS = SceneStick.at(470, 286, 100, "red", P)           # crosses LONE on top of it


def _pivoted(stick: SceneStick, mm: float) -> SceneStick:
    """``p2`` moved sideways by ``mm``, ``p1`` fixed (a turn about one end)."""
    u = stick.p2 - stick.p1
    n = np.array([-u[1], u[0]]) / np.linalg.norm(u)
    return SceneStick(stick.p1.copy(), stick.p2 + n * mm * P, stick.colour)


@pytest.fixture(scope="module")
def before() -> np.ndarray:
    return render_still([LONE, CROSS], seed=1)


@pytest.fixture(scope="module")
def nonmat(before) -> np.ndarray:
    valid = np.ones(before.shape[:2], bool)
    return compute_masks(before, before, valid, ChangeConfig()).nonmat_before


@pytest.mark.parametrize("mm", [0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0])
def test_pushes_are_read_without_saturation(before, nonmat, mm) -> None:
    after = render_still([shifted(LONE, mm), CROSS], seed=2)
    m = measure_stick(before, after, LONE.p1, LONE.p2, P, config=MCFG, nonmat=nonmat)
    assert m is not None
    assert abs(m.displacement_mm - mm) <= max(0.15 * mm, 0.05), m.displacement_mm
    if mm >= 0.5:
        assert m.score >= MOVE.min_score, m.score


def test_an_untouched_stick_reads_below_the_threshold(before, nonmat) -> None:
    after = render_still([LONE, CROSS], seed=3)
    m = measure_stick(before, after, LONE.p1, LONE.p2, P, config=MCFG, nonmat=nonmat)
    assert m is not None and m.stretch_length_mm > 150.0
    assert m.displacement_mm < MOVE.min_displacement_mm / 3
    assert m.score < MOVE.min_score


def test_a_crossed_stretch_uses_only_its_clean_stations(before, nonmat) -> None:
    stretch = find_stretch(to_grey(before), LONE.p1, LONE.p2, P, config=MCFG, nonmat=nonmat)
    assert stretch is not None
    sv = stretch.survey
    pts = stretch.origin + np.outer(sv.s, stretch.direction)
    u = (CROSS.p2 - CROSS.p1) / np.linalg.norm(CROSS.p2 - CROSS.p1)
    dist = np.abs((pts - CROSS.p1) @ np.array([-u[1], u[0]]))
    near = dist < 0.5 * MCFG.width_mm * P                    # profiles that cut through the crossing stick
    assert near.any() and not (sv.status[near] == CLEAN).any()
    assert (sv.status == CLEAN).sum() >= 0.85 * len(sv.s)     # the rest of the stick is used
    # pushing the crossed stick: the measurement is right although the crossing stays put
    after = render_still([shifted(LONE, 0.5), CROSS], seed=4)
    m = measure_stretch(to_grey(before), to_grey(after), stretch, P, MCFG)
    assert m is not None and m.displacement_mm == pytest.approx(0.5, abs=0.05)
    assert m.n_stations == int((sv.status == CLEAN).sum())


def test_a_pivot_is_found_at_the_end_that_moved(before, nonmat) -> None:
    after = render_still([_pivoted(LONE, 1.0), CROSS], seed=5)
    m = measure_stick(before, after, LONE.p1, LONE.p2, P, config=MCFG, nonmat=nonmat)
    assert m is not None
    ends = sorted(abs(e) for e in m.end_shifts_mm)
    assert ends[0] < 0.1 and ends[1] == pytest.approx(1.0, abs=0.15)
    assert m.displacement_mm == pytest.approx(1.0, abs=0.15)
    assert abs(m.rotation_deg) == pytest.approx(np.degrees(1.0 / 180.0), rel=0.2)


def test_coverage_of_a_lone_stick_is_high_and_of_a_pile_lower() -> None:
    lone = render_still([LONE], seed=6)
    valid = np.ones(lone.shape[:2], bool)
    nm = compute_masks(lone, lone, valid, ChangeConfig()).nonmat_before
    high = survey_coverage(to_grey(lone), nm, valid, P, MCFG)
    raft = [SceneStick.at(450, 230 + 6.2 * k, 3, "blue", P) for k in range(6)]          # touching sticks
    pile = raft + [SceneStick.at(380 + 50 * k, 260, 60 + 25 * k, "red", P) for k in range(4)]
    dense = render_still(pile, seed=7)
    nm2 = compute_masks(dense, dense, valid, ChangeConfig()).nonmat_before
    low = survey_coverage(to_grey(dense), nm2, valid, P, MCFG)
    assert high.fraction > 0.8 and len(high.stretches) == 1
    assert low.fraction < high.fraction - 0.2


# ---------------------------------------------------------------------------
# two-stage detection in the turn judge
# ---------------------------------------------------------------------------

PILE = [SceneStick.at(cx, cy, a, c, P) for cx, cy, a, c in [
    (400, 230, 10, "blue"), (460, 260, 35, "red"), (380, 300, 70, "yellow"), (450, 200, 100, "green"),
    (420, 280, 135, "blue"), (470, 240, 160, "red"), (390, 250, -20, "yellow")]]
TAKEN = SceneStick.at(740, 280, 80, "green", P)
CLEAN_STICK = SceneStick.at(300, 470, -4, "yellow", P)
# sticks spread over the picture, as in a game: with only a small pile in the middle the
# similarity alignment can turn a push of a far lone stick into a zoom (a known limit)
ANCHORS = [SceneStick.at(640, 470, 8, "red", P), SceneStick.at(250, 90, 5, "blue", P),
           SceneStick.at(660, 80, -6, "green", P)]
CAMERA = camera_matrix((2.0, -1.5), 0.1)


def test_threshold_allows_a_0_6mm_push_of_a_long_clean_stick() -> None:
    """Shipped thresholds (null check, mat alignment: 0.44 mm and score 51): a 0.6 mm push of a
    long clean stick is above them and confirmed."""
    assert MOVE.min_displacement_mm < 0.6
    before = render_still(PILE + ANCHORS + [CLEAN_STICK, TAKEN], seed=21)
    after = render_still(PILE + ANCHORS + [shifted(CLEAN_STICK, 0.6)], CAMERA, seed=22)
    result = judge_stills(before, after, CONFIG)
    assert result.status == "fault", result.reason
    (moved,) = result.moved_sticks
    assert moved.state == "confirmed" and moved.length_mm > 150.0
    assert moved.displacement_mm == pytest.approx(0.6, abs=0.09)
    assert result.checked_fraction is not None and 0.0 < result.checked_fraction <= 1.0


def test_a_push_on_a_stick_with_only_6mm_clean_is_weak_and_unclear() -> None:
    """Stick A touches a parallel stick B along all but its last 6 mm: only that end is
    clean. A 0.55 mm push (above the displacement threshold) is measured there, but too
    uncertain for a fault.
    (Green tips are as bright as the wood: a darker tip next to the body of a touching stick
    still passes the step test, a known limit.)"""
    a = SceneStick.at(450, 420, 2, "green", P)
    u = (a.p2 - a.p1) / np.linalg.norm(a.p2 - a.p1)
    n = np.array([-u[1], u[0]])
    b = SceneStick(a.p1 + n * 3.0 * P + u * 6.0 * P, a.p2 + n * 3.0 * P + u * 6.0 * P, "green")
    before = render_still(PILE + [a, b, TAKEN], seed=11)
    result = judge_stills(before, render_still(PILE + [shifted(a, -0.55), b], seed=12), CONFIG)
    assert result.status == "unclear", result.reason
    (moved,) = result.moved_sticks
    assert moved.state == "weak"
    assert moved.length_mm <= 8.0 and moved.n_stations <= 8
    assert moved.displacement_mm == pytest.approx(0.55, abs=0.1)
    assert moved.score < MOVE.min_score


# ---------------------------------------------------------------------------
# bounded search, both edges, reverse direction (D3)
# ---------------------------------------------------------------------------

def test_a_4mm_push_is_found_by_the_bounded_search(before, nonmat) -> None:
    """Lucas-Kanade from zero reads about half of a 4 mm push; the search first finds it."""
    after = render_still([shifted(LONE, 4.0), CROSS], seed=2)
    m = measure_stick(before, after, LONE.p1, LONE.p2, P, config=MCFG, nonmat=nonmat)
    assert m is not None and m.displacement_mm == pytest.approx(4.0, rel=0.05)


def test_an_ambiguous_search_is_not_measured(before, nonmat) -> None:
    """The stick is gone and two equal sticks lie 2 mm to either side: the correlation has
    two equal peaks, so there is no measurement (not a guess between them)."""
    after = render_still([shifted(LONE, -2.0), shifted(LONE, 2.0), CROSS], seed=2)
    stretch = find_stretch(to_grey(before), LONE.p1, LONE.p2, P, config=MCFG, nonmat=nonmat)
    assert stretch is not None
    assert measure_stretch(to_grey(before), to_grey(after), stretch, P, MCFG) is None


def test_edges_that_disagree_are_not_measured(before, nonmat) -> None:
    """One edge moved 1 mm, the other stayed (the stick looks 1 mm wider: a shadow, a
    neighbour of the same wood): not one rigid stick that moved, so not measured."""
    after = render_still([LONE, shifted(LONE, 1.0), CROSS], seed=2)
    stretch = find_stretch(to_grey(before), LONE.p1, LONE.p2, P, config=MCFG, nonmat=nonmat)
    assert measure_stretch(to_grey(before), to_grey(after), stretch, P, MCFG) is None
    # the same stick moved rigidly by 1 mm is measured
    rigid = render_still([shifted(LONE, 1.0), CROSS], seed=2)
    m = measure_stretch(to_grey(before), to_grey(rigid), stretch, P, MCFG)
    assert m is not None and m.displacement_mm == pytest.approx(1.0, rel=0.15)


def test_the_score_is_displacement_over_standard_error(before, nonmat) -> None:
    after = render_still([shifted(LONE, 0.5), CROSS], seed=2)
    m = measure_stick(before, after, LONE.p1, LONE.p2, P, config=MCFG, nonmat=nonmat)
    assert m.score == pytest.approx(m.displacement_mm / m.standard_error_mm, rel=1e-6)
    assert not hasattr(m, "z")
