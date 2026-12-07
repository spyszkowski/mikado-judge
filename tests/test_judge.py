"""Tests for fault detection logic (mikado.judge)."""

from __future__ import annotations

import pytest

from mikado.judge import Judge
from mikado.track import MatchResult, StickMatcher
from tests.helpers import make_stick


def _match(before_sticks, after_sticks, max_dist=50.0):
    """Helper: match sticks and return a MatchResult."""
    matcher = StickMatcher(max_centroid_distance_px=max_dist)
    return matcher.match(before_sticks, after_sticks)


class TestJudge:
    def setup_method(self):
        self.judge = Judge(centroid_displacement_px=8.0, angle_change_deg=1.5)

    def test_no_movement_no_fault(self, before_sticks, after_sticks_no_movement):
        match_result = _match(before_sticks, after_sticks_no_movement)
        result = self.judge.judge(match_result)
        assert not result.fault
        assert result.moved_sticks == []

    def test_target_removed_no_fault(self, before_sticks, after_sticks_target_removed):
        """First stick removed, others unchanged — should be OK."""
        match_result = _match(before_sticks, after_sticks_target_removed)
        result = self.judge.judge(match_result)
        assert not result.fault
        assert len(result.removed_sticks) == 1

    def test_fault_when_non_target_moves(self, before_sticks):
        """Target stick (mikado) moved 40px; blue stick also moved 20px → FAULT.

        The judge picks the largest mover (mikado, 40px) as the target.
        Blue (20px) is a non-target that exceeds the 8px threshold → FAULT.
        """
        after = [
            # Mikado: large displacement — becomes the target
            make_stick(cx=before_sticks[0].centroid[0] + 40.0, cy=before_sticks[0].centroid[1],
                       angle_deg=before_sticks[0].angle, class_id=0, class_name="mikado"),
            # Blue: also moved 20px — non-target, exceeds threshold
            make_stick(cx=before_sticks[1].centroid[0] + 20.0, cy=before_sticks[1].centroid[1],
                       angle_deg=before_sticks[1].angle, class_id=1, class_name="blue"),
            # Red: unchanged
            make_stick(cx=before_sticks[2].centroid[0], cy=before_sticks[2].centroid[1],
                       angle_deg=before_sticks[2].angle, class_id=2, class_name="red"),
        ]
        match_result = _match(before_sticks, after, max_dist=80.0)
        result = self.judge.judge(match_result)
        assert result.fault
        assert len(result.moved_sticks) >= 1

    def test_small_movement_no_fault(self, before_sticks):
        """Centroid movement under threshold should not trigger a fault (IoU check disabled)."""
        # Use a judge with iou_threshold=0.0 to isolate the centroid check.
        # Thin rotated sticks shifted 2px produce low IoU by geometry — that's expected.
        judge_centroid_only = Judge(centroid_displacement_px=8.0, angle_change_deg=1.5, iou_threshold=0.0)
        after = [
            make_stick(cx=s.centroid[0] + 2.0, cy=s.centroid[1],  # 2px < 8px threshold
                       angle_deg=s.angle, class_id=s.class_id, class_name=s.class_name)
            for s in before_sticks
        ]
        match_result = _match(before_sticks, after)
        result = judge_centroid_only.judge(match_result)
        assert not result.fault

    def test_angle_change_of_another_stick_is_a_fault(self, before_sticks):
        """Stick 0 taken, stick 1 rotated by 5 deg (> 1.5 deg) -> FAULT caused by stick 1."""
        after = [
            make_stick(cx=s.centroid[0], cy=s.centroid[1], angle_deg=s.angle + (5.0 if i == 1 else 0.0),
                       class_id=s.class_id, class_name=s.class_name)
            for i, s in enumerate(before_sticks) if i != 0
        ]
        result = self.judge.judge(_match(before_sticks, after))
        assert result.fault
        assert result.target_stick is before_sticks[0]
        assert [mv.before for mv in result.moved_sticks] == [before_sticks[1]]
        assert result.moved_sticks[0].angle_change_deg == pytest.approx(5.0, abs=0.01)

    def test_target_stick_identified(self, before_sticks):
        """The stick with the largest displacement should be identified as the target."""
        after = []
        for i, s in enumerate(before_sticks):
            dx = 30.0 if i == 0 else 0.0  # only stick 0 moves a lot
            after.append(make_stick(
                cx=s.centroid[0] + dx, cy=s.centroid[1],
                angle_deg=s.angle, class_id=s.class_id, class_name=s.class_name,
            ))
        match_result = _match(before_sticks, after, max_dist=60.0)
        result = self.judge.judge(match_result)
        assert result.target_stick is before_sticks[0]
        assert not result.fault

    def test_empty_frames_no_crash(self):
        match_result = MatchResult(matched_pairs=[], unmatched_before=[], unmatched_after=[])
        result = self.judge.judge(match_result)
        assert not result.fault
        assert result.target_stick is None

    def test_from_config_iou_off_when_null_or_missing(self):
        assert Judge.from_config({"movement": {"iou_threshold": None}}).iou_threshold is None
        assert Judge.from_config({}).iou_threshold is None
        assert Judge().iou_threshold is None

    def test_from_config(self):
        config = {
            "movement": {
                "centroid_displacement_px": 10.0,
                "angle_change_deg": 2.0,
                "iou_threshold": 0.80,
            }
        }
        judge = Judge.from_config(config)
        assert judge.centroid_displacement_px == 10.0
        assert judge.angle_change_deg == 2.0
        assert judge.iou_threshold == 0.80

    def test_all_movements_populated(self, before_sticks, after_sticks_no_movement):
        match_result = _match(before_sticks, after_sticks_no_movement)
        result = self.judge.judge(match_result)
        assert len(result.all_movements) == 3  # one per matched pair


def _shifted(stick, dx: float = 0.0, dy: float = 0.0):
    return make_stick(cx=stick.centroid[0] + dx, cy=stick.centroid[1] + dy, angle_deg=stick.angle,
                      class_id=stick.class_id, class_name=stick.class_name)


class TestTargetRules:
    """One test per row of the target table (sticks that disappeared -> target, fault)."""

    def setup_method(self):
        self.judge = Judge(centroid_displacement_px=8.0, angle_change_deg=1.5)

    # --- exactly one stick disappeared: that stick is the target -------------------

    def test_one_removed_clean_is_ok(self, before_sticks, after_sticks_target_removed):
        result = self.judge.judge(_match(before_sticks, after_sticks_target_removed))
        assert not result.fault
        assert result.target_stick is before_sticks[0]
        assert not result.ambiguous_target
        assert result.moved_sticks == []

    def test_one_removed_and_another_pushed_is_a_fault(self, before_sticks, after_sticks_fault):
        """Target removed cleanly + blue pushed 20 px: the pushed stick must not be
        excused as the target."""
        result = self.judge.judge(_match(before_sticks, after_sticks_fault))
        assert result.fault
        assert result.target_stick is before_sticks[0]
        assert [mv.before for mv in result.moved_sticks] == [before_sticks[1]]
        assert result.moved_sticks[0].centroid_displacement_px == pytest.approx(20.0, abs=0.01)

    # --- nothing disappeared: the stick that moved most is the target --------------

    def test_none_removed_nothing_moved(self, before_sticks, after_sticks_no_movement):
        result = self.judge.judge(_match(before_sticks, after_sticks_no_movement))
        assert not result.fault
        assert result.target_stick is None
        assert not result.ambiguous_target

    def test_none_removed_one_moved_is_the_target(self, before_sticks):
        after = [_shifted(before_sticks[0], dy=20.0)] + [_shifted(s) for s in before_sticks[1:]]
        result = self.judge.judge(_match(before_sticks, after))
        assert not result.fault
        assert result.target_stick is before_sticks[0]

    def test_none_removed_two_moved_is_a_fault(self, before_sticks):
        after = [_shifted(before_sticks[0], dx=30.0), _shifted(before_sticks[1], dx=12.0), _shifted(before_sticks[2])]
        result = self.judge.judge(_match(before_sticks, after))
        assert result.fault
        assert result.target_stick is before_sticks[0]           # moved most
        assert [mv.before for mv in result.moved_sticks] == [before_sticks[1]]

    # --- two or more disappeared: no target ---------------------------------------

    def test_two_removed_alone_is_not_a_fault(self, before_sticks):
        result = self.judge.judge(_match(before_sticks, [_shifted(before_sticks[2])]))
        assert not result.fault
        assert result.ambiguous_target
        assert result.target_stick is None
        assert len(result.removed_sticks) == 2

    def test_two_removed_and_a_moved_stick_is_a_fault(self, before_sticks):
        result = self.judge.judge(_match(before_sticks, [_shifted(before_sticks[2], dy=20.0)]))
        assert result.fault
        assert result.ambiguous_target
        assert result.target_stick is None
        assert [mv.before for mv in result.moved_sticks] == [before_sticks[2]]


class TestIouCriterion:
    def test_iou_off_by_default_and_on_when_set(self, before_sticks):
        """A 2 px sideways shift of a thin box drops its IoU far below 0.85 although it is
        below the pixel threshold: only an explicit IoU threshold flags it."""
        after = [_shifted(before_sticks[0], dy=2.0)] + [_shifted(s) for s in before_sticks[1:]]
        match = _match([*before_sticks], after)
        off = Judge().judge(match)
        on = Judge(iou_threshold=0.85).judge(match)
        assert off.all_movements[0].iou < 0.85
        assert not off.all_movements[0].moved
        assert on.all_movements[0].moved
