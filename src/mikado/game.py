"""Game state for Mikado Judge: players, turns and scores from judged turns.

A player keeps taking sticks until a fault. Every judged attempt is a
``TurnRecord`` that holds the ``mikado.turn.TurnResult``:

| Status       | Effect |
|--------------|--------|
| ``ok``       | the colour points (``TurnResult.points``); when the colour is unknown the points are *pending* (``pending_points``, ``resolve_points``), not 0; the player goes on |
| ``fault``    | no points; the player's turn ends, the next player follows |
| ``unclear``  | nothing changes; recorded for the players to decide (``decide``) |
| ``not_judged`` | nothing changes; recorded for the players to decide |
| ``unfinished`` | nothing was taken: the attempt stays open (judge it again later) |
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from mikado.turn import (
    STATUS_FAULT, STATUS_NOT_JUDGED, STATUS_OK, STATUS_UNCLEAR, STATUS_UNFINISHED, UNKNOWN_COLOUR, TurnResult,
)

logger = logging.getLogger(__name__)


class TurnPhase(Enum):
    """Phases within a single player turn."""
    WAITING_FOR_BEFORE = auto()   # waiting for the before-still
    WAITING_FOR_AFTER = auto()    # before captured; waiting for the after-still
    COMPLETE = auto()             # the attempt is judged


@dataclass
class TurnRecord:
    """One judged attempt of a player.

    ``needs_decision`` is True for ``unclear`` and ``not_judged`` until the players
    decide (``GameManager.decide``); ``decided`` holds their decision.
    """
    player_id: int
    turn_number: int
    result: TurnResult | None = None
    removed_stick_class: str | None = None
    points_scored: int = 0
    needs_decision: bool = False
    decided: str | None = None
    points_pending: bool = False


@dataclass
class Player:
    """A player in the game."""
    player_id: int
    name: str
    score: int = 0
    turns: list[TurnRecord] = field(default_factory=list)


@dataclass
class GameState:
    """Full game state including players, scores, and turn history."""
    players: list[Player]
    current_player_index: int = 0
    turn_number: int = 0
    phase: TurnPhase = TurnPhase.WAITING_FOR_BEFORE
    current_turn: TurnRecord | None = None
    game_over: bool = False

    @property
    def current_player(self) -> Player:
        return self.players[self.current_player_index]


class GameManager:
    """Flow of a Mikado game: ``start_turn`` -> ``record_result`` (-> ``decide``).

    Args:
        player_names: Names of players (2 or more).
        points_config: Mapping from colour name to points (only used by ``decide``,
            when the players accept an unclear turn; the judge's points come with
            the ``TurnResult``).
    """

    def __init__(self, player_names: list[str], points_config: dict[str, int] | None = None) -> None:
        if len(player_names) < 2:
            raise ValueError("At least 2 players required")
        self.points_config: dict[str, int] = points_config or {}
        self.state = GameState(players=[Player(player_id=i, name=name) for i, name in enumerate(player_names)])
        logger.info("Game started with players: %s", player_names)

    @classmethod
    def from_config(cls, player_names: list[str], config: dict[str, Any]) -> "GameManager":
        """Create a GameManager with the point values of classes.yaml data."""
        return cls(player_names=player_names, points_config=config.get("points", {}))

    # ------------------------------------------------------------------
    # Turn flow
    # ------------------------------------------------------------------

    def start_turn(self) -> None:
        """Begin a new attempt of the current player (before-still taken). An attempt that is
        still open (``unfinished``) is not replaced: judge it again with ``record_result``."""
        if self.state.game_over:
            raise RuntimeError("Game is over")
        if self.state.current_turn is not None:
            raise RuntimeError("An attempt is still open (nothing taken yet); record its result first")
        self.state.turn_number += 1
        self.state.current_turn = TurnRecord(player_id=self.state.current_player.player_id,
                                             turn_number=self.state.turn_number)
        self.state.phase = TurnPhase.WAITING_FOR_AFTER
        logger.info("Turn %d started: %s", self.state.turn_number, self.state.current_player.name)

    def record_result(self, result: TurnResult) -> TurnRecord:
        """Record the judged attempt (see the module docstring for the effect of each status)."""
        turn = self.state.current_turn
        if turn is None:
            raise RuntimeError("No turn in progress — call start_turn() first")
        if any(t.result is result for p in self.state.players for t in p.turns):
            raise ValueError("this result is already recorded (a turn scores once)")
        player = self.state.current_player
        turn.result = result
        if result.status == STATUS_UNFINISHED:
            logger.info("%s: nothing taken yet; the attempt stays open", player.name)
            return turn                                 # phase stays WAITING_FOR_AFTER
        if result.taken:
            turn.removed_stick_class = result.taken[0].colour
        if result.status == STATUS_OK:
            if result.points is None:
                turn.points_pending = True
                logger.info("%s: ok, colour unknown: points pending", player.name)
            else:
                turn.points_scored = result.points
                player.score += result.points
                logger.info("%s scored %d points (%s)", player.name, result.points, turn.removed_stick_class)
        elif result.status in (STATUS_UNCLEAR, STATUS_NOT_JUDGED):
            turn.needs_decision = True
            logger.info("%s: %s — the players decide (%s)", player.name, result.status, result.reason)
        player.turns.append(turn)
        self.state.phase = TurnPhase.COMPLETE
        if result.status == STATUS_FAULT:
            logger.info("%s: FAULT — turn ends, no points", player.name)
            self.next_turn()
        else:
            self.state.current_turn = None
            self.state.phase = TurnPhase.WAITING_FOR_BEFORE
        return turn

    def decide(self, turn: TurnRecord, fault: bool) -> None:
        """The players' decision on an ``unclear`` / ``not_judged`` attempt of the
        current player: a fault ends the player's turn; otherwise the taken stick
        scores its colour points (pending when the colour is unknown)."""
        if not turn.needs_decision:
            raise ValueError("this attempt needs no decision")
        turn.needs_decision = False
        turn.decided = STATUS_FAULT if fault else STATUS_OK
        player = self.state.players[turn.player_id]
        if fault:
            if player is self.state.current_player:
                self.next_turn()
            return
        colour = turn.removed_stick_class
        if colour and colour != UNKNOWN_COLOUR:
            turn.points_scored = int(self.points_config.get(colour, 0))
            player.score += turn.points_scored
        else:
            turn.points_pending = True

    def resolve_points(self, turn: TurnRecord, colour: str) -> None:
        """The players name the colour of a taken stick whose points are pending."""
        if not turn.points_pending:
            raise ValueError("this attempt has no pending points")
        if colour not in self.points_config:
            raise ValueError(f"unknown colour {colour!r}")
        turn.points_pending = False
        turn.removed_stick_class = colour
        turn.points_scored = int(self.points_config[colour])
        self.state.players[turn.player_id].score += turn.points_scored

    def pending_decisions(self) -> list[TurnRecord]:
        """Attempts that wait for the players' decision."""
        return [t for p in self.state.players for t in p.turns if t.needs_decision]

    def pending_points(self) -> list[TurnRecord]:
        """Legal takes whose points wait for the colour (unknown to the judge)."""
        return [t for p in self.state.players for t in p.turns if t.points_pending]

    def next_turn(self) -> None:
        """Advance to the next player's turn."""
        self.state.current_player_index = (self.state.current_player_index + 1) % len(self.state.players)
        self.state.current_turn = None
        self.state.phase = TurnPhase.WAITING_FOR_BEFORE
        logger.info("Next player: %s", self.state.current_player.name)

    def end_game(self) -> list[Player]:
        """End the game and return players sorted by score (descending)."""
        self.state.game_over = True
        ranked = sorted(self.state.players, key=lambda p: p.score, reverse=True)
        logger.info("Game over. Winner: %s with %d points", ranked[0].name, ranked[0].score)
        return ranked

    def scoreboard(self) -> str:
        """Return a formatted scoreboard string."""
        lines = ["=== Scoreboard ==="]
        ranked = sorted(self.state.players, key=lambda p: p.score, reverse=True)
        for i, player in enumerate(ranked, 1):
            lines.append(f"  {i}. {player.name}: {player.score} pts")
        return "\n".join(lines)
