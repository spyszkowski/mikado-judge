"""Pixel-based turn judge on synthetic stills: stills, alignment, taken stick, movement, verdict."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from mikado.align import FineAlignConfig, align_stills
from mikado.change import ChangeConfig, MovedSegment
from mikado.stills import StillsConfig, extract_stills, hand_present
from mikado.turn import TurnConfig, focal_px, group_moved, judge_stills, verdict
from tests.helpers import (
    VIDEO_PX_PER_MM as P, SceneStick, camera_matrix, distance_to_line, render_still, shifted, tilt_matrix,
)

REPO = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((REPO / "configs" / "judge.yaml").read_text())
# The shipped threshold (1.04 mm) comes from the null check on the real clips; a 1 mm push
# sits right at it. Tests of the measurement use a lower threshold on the clean synthetic stills.
SENSITIVE = {**CONFIG, "change": {**CONFIG["change"], "threshold_mm": 0.5}}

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


def test_alignment_recovers_shift_and_rotation_on_the_sticks(before) -> None:
    after = render_still(PILE + [LONE], CAMERA, seed=2)
    al = align_stills(before, after, FineAlignConfig.from_config(CONFIG))
    assert al.ok
    # points on the sticks that stay, in before coordinates -> after coordinates (truth) -> back
    pts = np.concatenate([np.linspace(s.p1, s.p2, 20) for s in PILE + [LONE]]).astype(np.float64)
    in_after = cv2.perspectiveTransform(pts[None], CAMERA)[0]
    back = cv2.perspectiveTransform(in_after[None], al.homography)[0]
    err = np.linalg.norm(back - pts, axis=1)
    assert err.max() < 0.15, err.max()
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
    result = judge_stills(before, render_still(after, CAMERA, seed=2), SENSITIVE)
    assert result.status == "fault"
    assert len(result.taken) == 1
    assert result.moved
    for seg in result.moved:
        for end in (seg.p1, seg.p2):
            assert distance_to_line(np.array(end), pushed.p1, pushed.p2) < 3.0 * P   # on the pushed stick
        assert seg.displacement_mm == pytest.approx(1.0, rel=0.4)


def test_a_lone_stick_pushed_by_1mm_is_not_hidden_by_the_alignment(before) -> None:
    result = judge_stills(before, render_still(PILE + [shifted(LONE, 1.0)], CAMERA, seed=2), SENSITIVE)
    assert result.status == "fault"
    assert all(distance_to_line(np.array(s.p1), LONE.p1, LONE.p2) < 3.0 * P for s in result.moved)
    assert max(s.displacement_mm for s in result.moved) == pytest.approx(1.0, rel=0.4)


def test_a_shift_far_below_the_threshold_is_no_fault(before) -> None:
    after = PILE[:3] + [shifted(PILE[3], 0.05)] + PILE[4:] + [LONE]
    result = judge_stills(before, render_still(after, CAMERA, seed=2), SENSITIVE)
    assert result.status == "ok", result.reason
    assert result.largest_reading_mm < result.threshold_mm / 2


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
    assert result.moved == []


def test_a_2mm_push_is_a_fault_with_the_shipped_threshold(before) -> None:
    after = PILE[:3] + [shifted(PILE[3], 2.0)] + PILE[4:] + [LONE]
    result = judge_stills(before, render_still(after, CAMERA, seed=2), CONFIG)
    assert result.status == "fault"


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


def _segment(length_mm: float, displacement_mm: float, at: tuple[float, float] = (450.0, 280.0)) -> MovedSegment:
    x, y = at
    half = length_mm * P / 2.0
    return MovedSegment((x - half, y), (x + half, y), length_mm, displacement_mm, displacement_mm, 20)


def test_verdict_table() -> None:
    cfg = TurnConfig()
    centre, focal = (450.0, 280.0), focal_px(900, cfg.fov_deg)
    firm = group_moved([_segment(40.0, 1.5)], P, centre, 0.0, focal, 1.0, cfg)
    assert verdict(1, [], 1.0, cfg)[0] == "ok"
    assert verdict(1, firm, 1.0, cfg)[0] == "fault"
    assert verdict(0, [], 1.0, cfg)[0] == "unfinished"
    assert verdict(0, firm, 1.0, cfg)[0] == "fault"
    assert verdict(2, [], 1.0, cfg)[0] == "fault"


def test_one_short_weak_segment_is_unclear() -> None:
    cfg = TurnConfig()
    weak = group_moved([_segment(10.0, 1.2)], P, (450.0, 280.0), 0.0, focal_px(900, cfg.fov_deg), 1.04, cfg)
    status, reason = verdict(1, weak, 1.04, cfg)
    assert status == "unclear" and "10 mm" in reason
    strong = group_moved([_segment(10.0, 2.0)], P, (450.0, 280.0), 0.0, focal_px(900, cfg.fov_deg), 1.04, cfg)
    assert verdict(1, strong, 1.04, cfg)[0] == "fault"       # short but well above the threshold


def test_movement_the_camera_tilt_could_explain_is_unclear() -> None:
    """Numbers of turn 8 (100954): shift 22.7 px, segment 308 px from the centre, 1.40 mm."""
    cfg = TurnConfig()
    focal = focal_px(1280, cfg.fov_deg)
    assert focal == pytest.approx(1004, abs=2)
    seg = _segment(133.0, 1.40, at=(640.0 + 308.0, 360.0))
    (moved,) = group_moved([seg], 1.963, (640.0, 360.0), 22.7, focal, 1.04, cfg)
    assert moved.allowance_mm == pytest.approx(1.1, abs=0.05)
    assert not moved.confirmed
    status, reason = verdict(1, [moved], 1.04, cfg, 22.7)
    assert status == "unclear" and "23 px" in reason
    (still,) = group_moved([seg], 1.963, (640.0, 360.0), 0.0, focal, 1.04, cfg)
    assert still.confirmed and verdict(1, [still], 1.04, cfg)[0] == "fault"


def test_both_edges_of_a_moved_stick_are_one_moved_stick() -> None:
    a = MovedSegment((100.0, 100.0), (300.0, 100.0), 100.0, 1.5, 1.6, 50)
    b = MovedSegment((120.0, 106.0), (320.0, 106.0), 100.0, 1.4, 1.5, 50)     # other edge, 3 mm away
    c = MovedSegment((100.0, 300.0), (300.0, 300.0), 100.0, 1.5, 1.6, 50)     # another stick
    moved = group_moved([a, b, c], P, (450.0, 280.0), 0.0, 1000.0, 1.0)
    assert len(moved) == 2
    assert sorted(len(m.segments) for m in moved) == [1, 2]


def test_a_stick_near_the_edge_pushed_2mm_without_camera_motion_is_a_fault() -> None:
    edge = SceneStick.at(450, 520, 1, "red", P)                 # near the bottom of the picture
    before = render_still(PILE + [edge, TAKEN], seed=5)
    result = judge_stills(before, render_still(PILE + [shifted(edge, 2.0)], seed=6), CONFIG)
    assert result.status == "fault", result.reason
    assert all(distance_to_line(np.array(m.p1), edge.p1, edge.p2) < 3.0 * P for m in result.moved_sticks)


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
    into its place. The pixels are then the same as if the other stick had been taken
    and nothing had moved (only the tip colours differ): one taken stick, no fault."""
    a, b, others = _touching_pair()
    before = render_still(others + [a, b], seed=7)
    result = judge_stills(before, render_still(others + [shifted(b, -3.0)], CAMERA, seed=8), SENSITIVE)
    assert len(result.taken) == 1, [t.length_mm for t in result.taken]
    assert result.taken[0].length_mm == pytest.approx(180.0, rel=0.05)


def test_taken_from_a_touching_pair_while_the_neighbour_slides_past_its_place() -> None:
    """As in clip 100932: the neighbour slides beyond the place of the taken stick. The
    vanished region is two widths wide; the net loss is one stick: one taken, and a fault."""
    a, b, others = _touching_pair()
    before = render_still(others + [a, b], seed=7)
    result = judge_stills(before, render_still(others + [shifted(b, -9.0)], CAMERA, seed=8), SENSITIVE)
    assert len(result.taken) == 1, [t.length_mm for t in result.taken]
    assert result.status == "fault", result.reason
    mid = (np.asarray(result.taken[0].p1) + np.asarray(result.taken[0].p2)) / 2.0
    assert distance_to_line(mid, a.p1, a.p2) < 2.0 * 3.0 * P                 # approximately on the pair


def test_new_code_defaults_equal_judge_yaml() -> None:
    """The pixel-path tunables have code defaults equal to configs/judge.yaml, and every
    key in those sections is read by the code."""
    for key, cls in (("stills", StillsConfig), ("fine_alignment", FineAlignConfig), ("change", ChangeConfig),
                     ("turn", TurnConfig)):
        assert cls.from_config(CONFIG) == cls(), key
        unknown = set(CONFIG[key]) - set(cls.__dataclass_fields__)
        assert not unknown, f"{key}: keys not read by the code: {unknown}"
