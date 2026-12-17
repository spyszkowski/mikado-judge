"""Pixel-based turn judge on synthetic stills: stills, alignment, taken stick, movement, verdict."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from mikado.align import FineAlignConfig, align_stills
from mikado.change import ChangeConfig, MovedSegment
from mikado.measure import MeasureConfig, StretchMeasurement
from mikado.stills import StillsConfig, extract_stills, hand_present
from mikado.turn import (
    MovementConfig, ReferenceCheck, TurnConfig, UnmeasuredCandidate, _Rater, focal_px, group_candidates, judge_stills, rate_state,
    verdict,
)
from tests.helpers import (
    VIDEO_PX_PER_MM as P, SceneStick, camera_matrix, distance_to_line, render_still, shifted, tilt_matrix,
)

REPO = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((REPO / "configs" / "judge.yaml").read_text())
MOVE = MovementConfig.from_config(CONFIG)

# A small pile (no common crossing point), a lone stick and the stick that is taken.
PILE = [SceneStick.at(cx, cy, a, c, P) for cx, cy, a, c in [
    (400, 230, 10, "blue"), (460, 260, 35, "red"), (380, 300, 70, "yellow"), (450, 200, 100, "green"),
    (420, 280, 135, "blue"), (470, 240, 160, "red"), (390, 250, -20, "yellow")]]
LONE = SceneStick.at(300, 470, -4, "yellow", P)
TAKEN = SceneStick.at(740, 280, 80, "green", P)
CAMERA = camera_matrix((5.3, -3.7), 0.4)             # hand-held phone: several px and a small turn


@pytest.fixture(scope="module")
def before() -> np.ndarray:
    return render_still(PILE + [LONE, TAKEN], seed=1)


def _same_ends(stick, truth: SceneStick, tol_px: float) -> bool:
    a, b = np.asarray(stick.p1), np.asarray(stick.p2)
    return min(max(np.linalg.norm(a - truth.p1), np.linalg.norm(b - truth.p2)),
               max(np.linalg.norm(a - truth.p2), np.linalg.norm(b - truth.p1))) <= tol_px


def test_alignment_recovers_the_camera_motion_although_a_stick_moved(before) -> None:
    """The warp is checked against the true camera motion over the whole picture (not only
    on the sticks that stayed), with one pile stick pushed 1 mm: a small coherent movement
    of part of the sticks must not pull the estimated warp."""
    pushed = PILE[:3] + [shifted(PILE[3], 1.0)] + PILE[4:]
    after = render_still(pushed + [LONE], CAMERA, seed=2)
    al = align_stills(before, after, FineAlignConfig.from_config(CONFIG), P)
    assert al.ok and al.reference_ok and al.reference == "mat"
    pts = np.stack(np.meshgrid(np.linspace(20, 880, 12), np.linspace(20, 540, 8)), -1).reshape(-1, 2)
    in_after = cv2.perspectiveTransform(pts[None].astype(np.float64), CAMERA)[0]
    back = cv2.perspectiveTransform(in_after[None], al.homography)[0]
    err = np.linalg.norm(back - pts, axis=1)
    assert err.max() < 0.05, err.max()
    assert al.valid_mask[5:-5, 5:-5].mean() > 0.9 and not al.valid_mask[0, 0]


def test_legal_turn_is_ok_and_the_taken_stick_is_found(before) -> None:
    result = judge_stills(before, render_still(PILE + [LONE], CAMERA, seed=2), CONFIG)
    assert result.status == "ok", result.reason
    assert result.px_per_mm == pytest.approx(P, rel=0.02)
    (taken,) = result.taken
    assert _same_ends(taken, TAKEN, 2.0 * P)
    assert result.moved == []


def test_removed_stick_and_a_1mm_push_is_a_fault_on_that_stick(before) -> None:
    pushed = PILE[3]
    after = PILE[:3] + [shifted(pushed, 1.0)] + PILE[4:] + [LONE]
    result = judge_stills(before, render_still(after, CAMERA, seed=2), CONFIG)
    assert result.status == "fault"
    assert len(result.taken) == 1
    (moved,) = result.moved_sticks
    for end in (moved.p1, moved.p2):
        assert distance_to_line(np.array(end), pushed.p1, pushed.p2) < 1.0 * P   # on the pushed stick
    assert moved.state == "confirmed"
    assert moved.displacement_mm == pytest.approx(1.0, rel=0.15)


def test_a_lone_stick_pushed_by_1mm_is_not_hidden_by_the_alignment(before) -> None:
    """The alignment comes from the mat, so it cannot absorb the push: the lone stick reads
    1 mm (it read about 0.9 mm with the stick alignment, and the tilt allowance left the
    turn unclear)."""
    result = judge_stills(before, render_still(PILE + [shifted(LONE, 1.0)], CAMERA, seed=2), CONFIG)
    assert result.status == "fault", result.reason
    (moved,) = result.moved_sticks
    assert distance_to_line(np.array(moved.p1), LONE.p1, LONE.p2) < 1.0 * P
    assert moved.displacement_mm == pytest.approx(1.0, abs=0.1)
    assert moved.state == "confirmed"


def test_a_shift_far_below_the_threshold_is_no_fault(before) -> None:
    after = PILE[:3] + [shifted(PILE[3], 0.05)] + PILE[4:] + [LONE]
    result = judge_stills(before, render_still(after, CAMERA, seed=2), CONFIG)
    assert result.status == "ok", result.reason
    assert result.largest_displacement_mm < MOVE.min_displacement_mm / 2


def test_a_taken_stick_that_crosses_two_others_is_one_stick() -> None:
    a = SceneStick.at(450, 200, 0, "blue", P)
    b = SceneStick.at(450, 360, 5, "red", P)
    crossing = SceneStick.at(450, 280, 75, "yellow", P)          # on top of both
    before = render_still([a, b, crossing], seed=3)
    result = judge_stills(before, render_still([a, b], CAMERA, seed=4), CONFIG)
    assert result.status == "ok", result.reason
    (taken,) = result.taken
    assert taken.pieces >= 3
    assert _same_ends(taken, crossing, 2.0 * P)
    assert taken.length_mm == pytest.approx(180.0, rel=0.03)


def test_exposure_change_and_local_mat_shading_give_no_fault(before) -> None:
    after = render_still(PILE + [LONE], CAMERA, seed=2, gain=1.04, offset=-3.0,
                         shading=(200.0, 120.0, 40.0, 10.0))
    result = judge_stills(before, after, CONFIG)
    assert result.status == "ok", result.reason
    assert result.moved_sticks == []


def test_a_2mm_push_is_a_fault_with_the_shipped_threshold(before) -> None:
    """The push is read as 2 mm (within 15%) on the pushed stick, once; the normal flow
    alone read 3.27 mm and two moved groups here."""
    pushed = PILE[3]
    after = PILE[:3] + [shifted(pushed, 2.0)] + PILE[4:] + [LONE]
    result = judge_stills(before, render_still(after, CAMERA, seed=2), CONFIG)
    assert result.status == "fault", result.reason
    assert len(result.taken) == 1
    (moved,) = result.moved_sticks
    assert distance_to_line(np.array(moved.p1), pushed.p1, pushed.p2) < 1.0 * P
    assert moved.displacement_mm == pytest.approx(2.0, rel=0.15)


def test_two_sticks_removed_is_a_fault(before) -> None:
    result = judge_stills(before, render_still(PILE, CAMERA, seed=2), CONFIG)
    assert result.status == "fault"
    assert len(result.taken) == 2


def test_nothing_taken_nothing_moved_is_unfinished(before) -> None:
    result = judge_stills(before, render_still(PILE + [LONE, TAKEN], CAMERA, seed=2), CONFIG)
    assert result.status == "unfinished", result.reason


def test_a_still_with_a_hand_is_rejected(before) -> None:
    cfg = StillsConfig.from_config(CONFIG)
    with_hand = render_still(PILE + [LONE], CAMERA, seed=2, hand=(880.0, 480.0, 45 * P))
    assert hand_present(with_hand, cfg)
    assert not hand_present(before, cfg)
    result = judge_stills(before, with_hand, CONFIG)
    assert result.status == "not_judged"
    assert judge_stills(before, None, CONFIG).status == "not_judged"


def test_extract_stills_finds_the_quiet_hand_free_segments(tmp_path: Path) -> None:
    """Synthetic clip: 20 quiet frames, a hand passes for 16 frames, 20 quiet frames."""
    h, w = 400, 640
    pile = [SceneStick.at(300, 150, 8, "blue", P), SceneStick.at(320, 250, -6, "red", P)]
    taken = SceneStick.at(330, 330, 2, "green", P)
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
    assert writer.isOpened()
    for i in range(56):
        if i < 20:
            frame = render_still(pile + [taken], height=h, width=w, seed=i)
        elif i < 36:
            x = 640 - (i - 20) * 30                                  # the hand sweeps in and out
            frame = render_still(pile + ([taken] if i < 28 else []), height=h, width=w, seed=i,
                                 hand=(float(x), 330.0, 40 * P))
        else:
            frame = render_still(pile, height=h, width=w, seed=i)
        writer.write(np.clip(frame, 0, 255).astype(np.uint8))
    writer.release()

    stills = extract_stills(path, CONFIG)
    assert stills.n_frames == 56
    assert stills.before is not None and stills.after is not None, (stills.before_reason, stills.after_reason)
    b0, b1 = stills.before_range
    a0, a1 = stills.after_range
    assert 0 <= b0 and b1 <= 20 and b1 - b0 >= StillsConfig().min_frames
    assert 36 <= a0 and a1 == 56
    assert not any(stills.hand[:20]) and any(stills.hand[20:36]) and not any(stills.hand[36:])


def _moved(displacement_mm: float, z: float, length_mm: float = 100.0, at: tuple[float, float] = (450.0, 280.0),
           shift_px: float = 0.0, centre: tuple[float, float] = (450.0, 280.0), px_per_mm: float = P):
    """A rated stage-2 measurement of a horizontal stretch ending at ``at``."""
    x, y = at
    m = StretchMeasurement((x - length_mm * px_per_mm, y), (x, y), displacement_mm, displacement_mm / z, z,
                           (0.0, displacement_mm), 50, length_mm)
    return _Rater(px_per_mm, centre, shift_px, focal_px(1280, TurnConfig().fov_deg), MOVE).rate(m)


def test_verdict_table() -> None:
    """Every row of the one verdict table (README.md and CLAUDE.md show the same table)."""
    firm = _moved(1.5, 200.0)
    assert firm.state == "confirmed"
    two = [firm, _moved(0.8, 150.0, at=(450.0, 400.0))]
    # exactly one, identified | none -> ok
    assert verdict(1, [], MOVE)[0] == "ok"
    # exactly one | one or more -> fault
    assert verdict(1, [firm], MOVE)[0] == "fault"
    assert verdict(1, two, MOVE)[0] == "fault"
    # none | none -> unfinished
    assert verdict(0, [], MOVE)[0] == "unfinished"
    # none | exactly one -> unfinished (the player may still be working on that stick)
    status, reason = verdict(0, [firm], MOVE)
    assert status == "unfinished" and "working on it" in reason
    # none | two or more -> fault
    assert verdict(0, two, MOVE)[0] == "fault"
    # two or more | any -> fault
    assert verdict(2, [], MOVE)[0] == "fault"
    assert verdict(3, [firm], MOVE)[0] == "fault"


def test_unclear_instead_of_ok() -> None:
    """unclear: possible but not confirmed movement, no usable reference, the sticks moved
    together, or the taken stick is ambiguous."""
    weak = _moved(0.6, 0.5 * MOVE.min_score)
    assert weak.state == "weak"
    assert verdict(1, [weak], MOVE)[0] == "unclear"
    assert verdict(1, [], MOVE, reference=ReferenceCheck("mat", False, "no texture"))[0] == "unclear"
    assert verdict(1, [], MOVE, reference=ReferenceCheck("sticks", False, "legacy"))[0] == "unclear"
    assert verdict(1, [], MOVE, reference=ReferenceCheck("mat", True, "", stick_shift_mm=0.5))[0] == "unclear"
    assert verdict(1, [], MOVE, reference=ReferenceCheck("mat", True, "", stick_shift_mm=0.1))[0] == "ok"
    assert verdict(1, [], MOVE, identified=False)[0] == "unclear"
    # with no stick taken: a confirmed and a possible movement may be two sticks
    assert verdict(0, [_moved(1.5, 200.0), weak], MOVE)[0] == "unclear"
    assert verdict(0, [weak], MOVE)[0] == "unfinished"


def test_states_follow_displacement_significance_and_tilt() -> None:
    d, z = MOVE.min_displacement_mm, MOVE.min_score
    assert rate_state(0.9 * d, 0.9 * d, 10 * z, MOVE) == "none"
    assert rate_state(2 * d, 2 * d, 0.5 * z, MOVE) == "weak"
    assert rate_state(2 * d, 0.5 * d, 10 * z, MOVE) == "tilt"
    assert rate_state(2 * d, 2 * d, 2 * z, MOVE) == "confirmed"


def test_weak_evidence_is_unclear_not_fault() -> None:
    weak = _moved(0.6, 0.5 * MOVE.min_score, length_mm=6.0)
    assert weak.state == "weak"
    status, reason = verdict(1, [weak], MOVE)
    assert status == "unclear" and "weak" in reason


def test_the_legacy_tilt_allowance_arithmetic() -> None:
    """Only the arithmetic of the legacy review hint (``shift_px * (r / focal)^2``, numbers of
    turn 8, 100954: shift 22.7 px, the stick end about 308 px from the centre). The model
    itself is not validated by this (see the next test for a known camera pose); it is used
    only for footage aligned on the sticks and never subtracted."""
    cfg = TurnConfig()
    focal = focal_px(1280, cfg.fov_deg)
    assert focal == pytest.approx(1004, abs=2)
    moved = _moved(1.25, 250.0, at=(640.0 + 308.0, 360.0), shift_px=22.7, centre=(640.0, 360.0), px_per_mm=1.963)
    assert moved.allowance_mm == pytest.approx(1.1, abs=0.05)
    assert moved.state == "tilt" and moved.hint == "tilt model"
    status, reason = verdict(1, [moved], MOVE, 22.7)
    assert status == "unclear" and "23 px" in reason
    still = _moved(1.25, 250.0, at=(640.0 + 308.0, 360.0), shift_px=0.0, centre=(640.0, 360.0), px_per_mm=1.963)
    assert still.state == "confirmed" and verdict(1, [still], MOVE)[0] == "fault"


@pytest.mark.parametrize("yaw_deg", [1.6, 2.0])
def test_a_camera_turn_with_a_still_picture_centre_is_no_false_fault(before, yaw_deg) -> None:
    """Reviewer's counterexample against a known camera pose: the camera turns (yaw) and
    shifts so that the picture centre stays put (0.08 px centre shift); a legal removal. The
    tilt allowance saw no camera motion and called a 1.1 mm fault. On the mat the residual
    of the similarity is measured, and it covers the true residual where the sticks are."""
    focal = focal_px(900, TurnConfig().fov_deg)
    tilt = tilt_matrix(0.0, yaw_deg, focal)
    c = cv2.perspectiveTransform(np.array([[[450.0, 280.0]]]), tilt)[0, 0]
    camera = camera_matrix((450.0 - c[0], 280.0 - c[1])) @ tilt
    result = judge_stills(before, render_still(PILE + [LONE], camera, seed=2), CONFIG)
    assert result.status in ("ok", "unclear"), result.reason
    al = align_stills(before, render_still(PILE + [LONE], camera, seed=2), FineAlignConfig.from_config(CONFIG), P)
    from mikado.align import residual_at
    for point in (LONE.p1, LONE.p2, (450.0, 280.0)):
        q = cv2.perspectiveTransform(np.array([[point]], np.float64), camera)[0, 0]
        true = float(np.linalg.norm(cv2.perspectiveTransform(np.array([[q]]), al.homography)[0, 0] - point))
        assert residual_at(al.quality["mat_cells"], point) >= 0.7 * true


def test_both_edges_of_a_candidate_stick_are_one_candidate() -> None:
    a = MovedSegment((100.0, 100.0), (300.0, 100.0), 100.0, 1.5, 1.6, 50)
    b = MovedSegment((120.0, 106.0), (320.0, 106.0), 100.0, 1.4, 1.5, 50)     # other edge, 3 mm away
    c = MovedSegment((100.0, 300.0), (300.0, 300.0), 100.0, 1.5, 1.6, 50)     # another stick
    groups = group_candidates([a, b, c], P)
    assert sorted(len(g) for g in groups) == [1, 2]


def test_a_stick_near_the_edge_pushed_2mm_without_camera_motion_is_a_fault() -> None:
    edge = SceneStick.at(450, 520, 1, "red", P)                 # near the bottom of the picture
    before = render_still(PILE + [edge, TAKEN], seed=5)
    result = judge_stills(before, render_still(PILE + [shifted(edge, 2.0)], seed=6), CONFIG)
    assert result.status == "fault", result.reason
    assert all(distance_to_line(np.array(m.p1), edge.p1, edge.p2) < 1.0 * P for m in result.moved_sticks)


def test_a_tilted_camera_with_nothing_pushed_is_not_a_fault(before) -> None:
    focal = focal_px(900, TurnConfig().fov_deg)
    tilt = tilt_matrix(1.2, -1.0, focal) @ camera_matrix((3.0, 2.0))      # centre moves about 20 px
    result = judge_stills(before, render_still(PILE + [LONE], tilt, seed=2), CONFIG)
    assert result.alignment["centre_shift_px"] > 15.0
    assert result.status in ("ok", "unclear"), result.reason


def _touching_pair() -> tuple[SceneStick, SceneStick, list[SceneStick]]:
    a = SceneStick.at(720, 280, 75, "blue", P)
    n = np.array([-np.sin(np.radians(75)), np.cos(np.radians(75))])
    b = SceneStick(a.p1 + n * 3.0 * P, a.p2 + n * 3.0 * P, "red")          # touching a
    return a, b, PILE + [LONE]


def test_taken_from_a_touching_pair_while_the_neighbour_slides_one_width_into_its_place() -> None:
    """One stick of a touching pair is taken and the other slides exactly one stick width
    into its place. By position this is the same as if the other stick had been taken and
    nothing had moved; only the tip colours differ (blue and red here), and the change score
    sees them at the tips, which cannot be measured as a movement. One stick left its
    place; the turn must not be ok: a person should look."""
    a, b, others = _touching_pair()
    before = render_still(others + [a, b], seed=7)
    result = judge_stills(before, render_still(others + [shifted(b, -3.0)], CAMERA, seed=8), CONFIG)
    assert len(result.taken) == 1, [t.length_mm for t in result.taken]
    assert result.taken[0].length_mm == pytest.approx(180.0, rel=0.05)
    assert result.status == "unclear", result.reason


def test_taken_from_a_touching_pair_while_the_neighbour_slides_past_its_place() -> None:
    """As in clip 100932: the neighbour slides beyond the place of the taken stick. The lost
    region is two widths wide and a region one width wide was gained nearby: the net loss
    is one stick. One stick was taken (which one is not certain: approximate and ambiguous,
    set only by the net-loss rule) and the other moved: a fault, with both possible distances."""
    a, b, others = _touching_pair()
    before = render_still(others + [a, b], seed=7)
    result = judge_stills(before, render_still(others + [shifted(b, -9.0)], CAMERA, seed=8), CONFIG)
    (taken,) = result.taken
    assert taken.approximate and taken.ambiguous                       # the net-loss rule decided
    assert result.status == "fault", result.reason
    (moved,) = result.moved_sticks
    assert moved.far and moved.ambiguous
    assert sorted(moved.alternatives_mm) == pytest.approx([6.0, 9.0], rel=0.1)
    mid = (np.asarray(taken.p1) + np.asarray(taken.p2)) / 2.0
    assert distance_to_line(mid, a.p1, a.p2) < 2.0 * 3.0 * P                 # approximately on the pair


def test_both_sticks_of_a_touching_pair_removed_are_two_taken() -> None:
    """A region two sticks wide with no gained support is two taken sticks, not one."""
    a, b, others = _touching_pair()
    before = render_still(others + [a, b], seed=7)
    result = judge_stills(before, render_still(others, CAMERA, seed=8), CONFIG)
    assert result.status == "fault", result.reason
    assert len(result.taken) == 2
    for t, truth in zip(sorted(result.taken, key=lambda t: t.p1[0]), sorted([a, b], key=lambda s: s.p1[0])):
        assert _same_ends(t, truth, 2.0 * P)


@pytest.mark.parametrize("mm", [2.5, 4.0, 6.0])
def test_a_lone_stick_pushed_far_moved_and_was_not_taken(before, mm) -> None:
    """A push of several millimetres leaves lost and gained support of the same length and
    direction: a stick that moved (with the right distance), not a second taken stick."""
    result = judge_stills(before, render_still(PILE + [shifted(LONE, mm)], CAMERA, seed=2), CONFIG)
    assert result.status == "fault", result.reason
    assert len(result.taken) == 1 and _same_ends(result.taken[0], TAKEN, 2.0 * P)
    (moved,) = result.moved_sticks
    assert distance_to_line(np.array(moved.p1), LONE.p1, LONE.p2) < 1.0 * P
    assert moved.displacement_mm == pytest.approx(mm, rel=0.2)


def test_a_taken_stick_with_a_hidden_end_is_approximate_and_its_rest_uncertain() -> None:
    """The taken stick ends under another stick: its full length is not known. It stays
    approximate; where it may have continued is reported as uncertain, not as known."""
    taken = SceneStick.at(700, 300, 90, "blue", P)
    cover = SceneStick.at(700, 300 + 89 * P, 0, "red", P)                 # lies on top of its lower end
    before = render_still(PILE + [LONE, taken, cover], seed=9)
    result = judge_stills(before, render_still(PILE + [LONE, cover], seed=10), CONFIG)
    (t,) = result.taken
    assert t.approximate and not all(t.clean_ends)
    assert result.uncertain_footprint_mm2 > 0.0


def test_new_code_defaults_equal_judge_yaml() -> None:
    """Consistency only: the pixel-path tunables have code defaults equal to
    configs/judge.yaml, and every key in those sections is a field of the code. This does
    not show that a setting affects the right operation; that is tested where it acts
    (e.g. sticks.tip_length_mm in test_points.py, the scale section in test_robustness.py)."""
    for key, cls in (("stills", StillsConfig), ("fine_alignment", FineAlignConfig), ("change", ChangeConfig),
                     ("turn", TurnConfig), ("measure", MeasureConfig), ("movement", MovementConfig)):
        assert cls.from_config(CONFIG) == cls(), key
        unknown = set(CONFIG[key]) - set(cls.__dataclass_fields__)
        assert not unknown, f"{key}: keys not read by the code: {unknown}"
    assert set(CONFIG["scale"]) == {"px_per_mm", "assumed_px_per_mm"}        # read by mikado.scale


def test_a_change_score_is_never_reported_as_millimetres() -> None:
    """The normal flow only proposes: an unmeasurable stick with a high change score makes
    the turn unclear, and the reason gives the score, not a distance."""
    strong = UnmeasuredCandidate((0.0, 0.0), (100.0, 0.0), 2.5)
    status, reason = verdict(1, [], MOVE, unmeasured=[strong], unmeasured_unclear_score=1.04)
    assert status == "unclear"
    assert "mm" not in reason and "at least" not in reason and "change score 2.5" in reason


def test_a_region_between_one_and_two_widths_is_one_ambiguous_taken_stick(before) -> None:
    """The taken stick and a 1.8 mm sliver of its neighbour vanish together (the region is
    about 1.6 .. 1.8 widths, as when the registration error widens it): not two taken sticks
    (a fault), but one, ambiguous: a person should look."""
    from mikado.change import ChangeConfig, find_changes
    from mikado.align import align_stills
    t2 = SceneStick.at(740, 280, 80, "green", P)
    n = np.array([-np.sin(np.radians(80)), np.cos(np.radians(80))])
    wide = [SceneStick(t2.p1 + n * k * P, t2.p2 + n * k * P, "green") for k in (0.0, 0.7, 1.4, 2.1)]
    b = render_still(PILE + [LONE] + wide, seed=1)
    a = render_still(PILE + [LONE], seed=2)
    al = align_stills(b, a, FineAlignConfig.from_config(CONFIG), P)
    changes = find_changes(b, al.aligned_after, al.valid_mask, P, ChangeConfig.from_config(CONFIG))
    (taken,) = changes.taken
    assert taken.ambiguous and taken.approximate
    result = judge_stills(b, a, CONFIG)
    assert result.status == "unclear", result.reason
