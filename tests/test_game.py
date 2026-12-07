"""Tests for scoring in the game state (mikado.game)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mikado.detect import UNKNOWN_CLASS_ID, UNKNOWN_CLASS_NAME
from mikado.game import GameManager
from mikado.judge import Judge, JudgmentResult
from mikado.track import StickMatcher
from tests.helpers import make_stick

POINTS = {"mikado": 20, "blue": 10, "red": 5, "yellow": 2, "green": 3}


def _play(result: JudgmentResult, points: dict[str, int] = POINTS) -> GameManager:
    game = GameManager(["Ann", "Bob"], points)
    game.start_turn()
    game.record_judgment(result)
    return game


def _judge(before, after) -> JudgmentResult:
    return Judge().judge(StickMatcher().match(before, after))


def _same(sticks):
    return [make_stick(cx=s.centroid[0], cy=s.centroid[1], angle_deg=s.angle,
                       class_id=s.class_id, class_name=s.class_name) for s in sticks]


def test_clean_removal_scores_the_target_colour(before_sticks) -> None:
    result = _judge(before_sticks, _same(before_sticks[:1] + before_sticks[2:]))   # blue taken
    game = _play(result)
    assert game.state.players[0].score == 10
    turn = game.state.players[0].turns[0]
    assert turn.removed_stick_class == "blue"
    assert turn.points_scored == 10


def test_scores_target_stick_not_first_removed() -> None:
    """Points follow ``target_stick``; ``removed_sticks[0]`` is not consulted."""
    red, blue = make_stick(class_id=2, class_name="red"), make_stick(cx=300, class_id=1, class_name="blue")
    result = JudgmentResult(fault=False, target_stick=blue, moved_sticks=[], all_movements=[],
                            removed_sticks=[red], new_sticks=[])
    assert _play(result).state.players[0].score == 10


def test_fault_scores_nothing(before_sticks, after_sticks_fault) -> None:
    result = _judge(before_sticks, after_sticks_fault)
    assert result.fault
    game = _play(result)
    assert game.state.players[0].score == 0
    assert game.state.players[0].turns[0].removed_stick_class is None


def test_two_removed_scores_nothing(before_sticks) -> None:
    result = _judge(before_sticks, _same(before_sticks[2:]))
    assert result.ambiguous_target and not result.fault
    assert _play(result).state.players[0].score == 0


def test_nothing_removed_scores_nothing(before_sticks) -> None:
    moved = [make_stick(cx=before_sticks[0].centroid[0] + 20, cy=before_sticks[0].centroid[1],
                        class_id=0, class_name="mikado")] + _same(before_sticks[1:])
    result = _judge(before_sticks, moved)
    assert not result.fault and result.target_stick is before_sticks[0]
    assert _play(result).state.players[0].score == 0


@pytest.mark.parametrize("points", [POINTS, {**POINTS, UNKNOWN_CLASS_NAME: 7}])
def test_unknown_colour_scores_zero(before_sticks, points) -> None:
    before = [replace(before_sticks[0], class_id=UNKNOWN_CLASS_ID, class_name=UNKNOWN_CLASS_NAME),
              *before_sticks[1:]]
    result = _judge(before, _same(before_sticks[1:]))
    assert result.target_stick is before[0] and not result.fault
    game = _play(result, points)
    assert game.state.players[0].score == 0
    assert game.state.players[0].turns[0].removed_stick_class == UNKNOWN_CLASS_NAME
