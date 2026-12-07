"""Fault detection logic for Mikado Judge."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from mikado.detect import Stick
from mikado.track import MatchResult
from mikado.utils import centroid_distance, angle_diff, obb_iou

logger = logging.getLogger(__name__)


@dataclass
class StickMovement:
    """Movement metrics for a single matched stick pair."""

    before: Stick
    after: Stick
    centroid_displacement_px: float
    angle_change_deg: float
    iou: float
    moved: bool   # True if any threshold was exceeded


@dataclass
class JudgmentResult:
    """Result of judging a single player turn."""

    fault: bool
    target_stick: Stick | None            # The stick the player was taking (None if unknown)
    moved_sticks: list[StickMovement]     # Non-target sticks that moved
    all_movements: list[StickMovement]    # Movements for ALL matched sticks
    removed_sticks: list[Stick]           # Sticks in before but not matched in after
    new_sticks: list[Stick]               # Sticks in after but not in before
    ambiguous_target: bool = False        # Two or more sticks disappeared: target unknown


class Judge:
    """Determines whether a fault occurred during a player's turn.

    A "fault" occurs when any stick OTHER than the target stick moves beyond
    the configured thresholds. The target is the stick that was taken:

    - exactly one stick disappeared: that stick; any matched stick that moved is a fault;
    - none disappeared: the matched stick that moved most (the player is still
      working on it); two or more moved sticks are a fault;
    - two or more disappeared: no target (``ambiguous_target``), because that is far
      more often a missed detection than a rule break; any matched stick that
      moved is a fault, the missing sticks alone are not.

    Interim: movement is judged by comparing the boxes of two refined
    observations (centroid shift and angle change in pixels / degrees).

    Args:
        centroid_displacement_px: Movement threshold in pixels.
        angle_change_deg: Rotation threshold in degrees.
        iou_threshold: Minimum IoU between before/after OBB (below this -> moved);
            ``None`` switches the IoU test off (the default: for a long thin box IoU
            reacts to shifts far below what a box can measure).
    """

    def __init__(
        self,
        centroid_displacement_px: float = 8.0,
        angle_change_deg: float = 1.5,
        iou_threshold: float | None = None,
    ) -> None:
        self.centroid_displacement_px = centroid_displacement_px
        self.angle_change_deg = angle_change_deg
        self.iou_threshold = iou_threshold

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Judge":
        """Create a Judge from a judge.yaml movement config block."""
        mv = config.get("movement", {})
        return cls(
            centroid_displacement_px=mv.get("centroid_displacement_px", 8.0),
            angle_change_deg=mv.get("angle_change_deg", 1.5),
            iou_threshold=mv.get("iou_threshold"),
        )

    def judge(self, match_result: MatchResult) -> JudgmentResult:
        """Produce a fault judgment from a MatchResult.

        Args:
            match_result: Output of StickMatcher.match().

        Returns:
            JudgmentResult indicating whether a fault occurred.
        """
        all_movements = [
            self._compute_movement(before, after)
            for before, after in match_result.matched_pairs
        ]
        movers = [mv for mv in all_movements if mv.moved]
        removed = match_result.unmatched_before

        target_stick: Stick | None = None
        ambiguous = False
        if len(removed) == 1:
            target_stick = removed[0]
            moved_sticks = movers
        elif not removed:
            if movers:
                target = max(movers, key=_movement_score)
                target_stick = target.before
            moved_sticks = [mv for mv in movers if mv.before is not target_stick]
        else:
            ambiguous = True
            moved_sticks = movers

        fault = len(moved_sticks) > 0
        if fault:
            logger.info("FAULT: %d non-target stick(s) moved", len(moved_sticks))
        else:
            logger.info("OK: No non-target sticks moved")
        if ambiguous:
            logger.info("%d sticks disappeared: target is ambiguous", len(removed))

        return JudgmentResult(
            fault=fault,
            target_stick=target_stick,
            moved_sticks=moved_sticks,
            all_movements=all_movements,
            removed_sticks=removed,
            new_sticks=match_result.unmatched_after,
            ambiguous_target=ambiguous,
        )

    def _compute_movement(self, before: Stick, after: Stick) -> StickMovement:
        """Compute movement metrics between a matched stick pair."""
        displacement = centroid_distance(before.corners, after.corners)
        adiff = angle_diff(before.angle, after.angle)
        iou = obb_iou(before.corners, after.corners)

        moved = (
            displacement > self.centroid_displacement_px
            or adiff > self.angle_change_deg
            or (self.iou_threshold is not None and iou < self.iou_threshold)
        )

        return StickMovement(
            before=before,
            after=after,
            centroid_displacement_px=displacement,
            angle_change_deg=adiff,
            iou=iou,
            moved=moved,
        )


def _movement_score(mv: StickMovement) -> float:
    """Ranks moved sticks to pick the one the player is working on."""
    return mv.centroid_displacement_px + mv.angle_change_deg
