"""Game flow and scoring from judged turns (mikado.game with mikado.turn.TurnResult)."""

from __future__ import annotations

import pytest

from mikado.game import GameManager, TurnPhase
from mikado.turn import TakenInfo, TurnResult

POINTS = {"mikado": 20, "blue": 10, "red": 5, "yellow": 2, "green": 3}


def _result(status: str, colour: str = "blue", points: int | None = 10, taken: int = 1) -> TurnResult:
    sticks = [TakenInfo((0.0, 0.0), (360.0, 0.0), 180.0, 3.0, 1, (True, True), colour=colour,
                        classifier_colour=colour, colour_confidence=0.8, points=points)
              for _ in range(taken)]
    return TurnResult(status, f"{status} for the test", taken=sticks)


def _game() -> GameManager:
    game = GameManager(["Ann", "Bob"], POINTS)
    game.start_turn()
    return game


def test_ok_scores_the_colour_and_the_player_goes_on() -> None:
    game = _game()
    record = game.record_result(_result("ok"))
    assert game.state.players[0].score == 10
    assert record.points_scored == 10 and record.removed_stick_class == "blue"
    assert game.state.current_player.name == "Ann"           # a player continues after a legal take
    assert game.state.phase == TurnPhase.WAITING_FOR_BEFORE


def test_ok_with_unknown_colour_keeps_the_points_pending() -> None:
    """An unknown colour does not silently cost the player the points: they are pending
    until the players name the colour."""
    game = _game()
    result = _result("ok", colour="unknown", points=None)
    assert result.points is None
    record = game.record_result(result)
    assert game.state.players[0].score == 0 and record.points_pending
    assert game.pending_points() == [record]
    game.resolve_points(record, "blue")
    assert game.state.players[0].score == 10 and not record.points_pending and game.pending_points() == []
    with pytest.raises(ValueError):
        game.resolve_points(record, "blue")


def test_fault_scores_nothing_and_ends_the_players_turn() -> None:
    game = _game()
    record = game.record_result(_result("fault"))
    assert game.state.players[0].score == 0 and record.points_scored == 0
    assert game.state.current_player.name == "Bob"


@pytest.mark.parametrize("status", ["unclear", "not_judged"])
def test_unclear_and_not_judged_change_nothing_and_wait_for_the_players(status) -> None:
    game = _game()
    record = game.record_result(_result(status))
    assert game.state.players[0].score == 0
    assert game.state.current_player.name == "Ann"
    assert record.needs_decision and game.pending_decisions() == [record]


def test_players_decide_an_unclear_turn() -> None:
    game = _game()
    record = game.record_result(_result("unclear", colour="red", points=5))
    game.decide(record, fault=False)
    assert game.state.players[0].score == 5 and record.decided == "ok"
    assert game.pending_decisions() == []
    game.start_turn()
    second = game.record_result(_result("unclear"))
    game.decide(second, fault=True)
    assert game.state.players[0].score == 5 and game.state.current_player.name == "Bob"


def test_unfinished_keeps_the_turn_open() -> None:
    game = _game()
    game.record_result(TurnResult("unfinished", "nothing taken"))
    assert game.state.phase == TurnPhase.WAITING_FOR_AFTER
    assert game.state.current_turn is not None and game.state.players[0].turns == []
    game.record_result(_result("ok", colour="green", points=3))
    assert game.state.players[0].score == 3 and len(game.state.players[0].turns) == 1


def test_points_follow_the_judge_not_the_colour_table() -> None:
    """The points come with the TurnResult (0 below the colour confidence floor)."""
    game = _game()
    game.record_result(_result("ok", colour="blue", points=0))
    assert game.state.players[0].score == 0


def test_recording_a_turn_twice_does_not_score_twice() -> None:
    game = _game()
    result = _result("ok", colour="blue", points=10)
    game.record_result(result)
    game.start_turn()
    with pytest.raises(ValueError):
        game.record_result(result)
    assert game.state.players[0].score == 10 and len(game.state.players[0].turns) == 1
    game.state.current_turn = None
    with pytest.raises(RuntimeError):                   # and without an attempt in progress
        game.record_result(_result("ok"))
    assert game.state.players[0].score == 10


def test_an_open_attempt_is_not_replaced() -> None:
    game = _game()
    game.record_result(TurnResult("unfinished", "nothing taken"))
    open_turn = game.state.current_turn
    with pytest.raises(RuntimeError):
        game.start_turn()
    assert game.state.current_turn is open_turn and game.state.turn_number == 1
