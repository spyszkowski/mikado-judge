"""Combining the verdicts of several cameras of one turn (mikado.turn.combine_cameras)."""

from __future__ import annotations

import pytest

from mikado.turn import MovedStick, TakenInfo, TurnResult, combine_cameras


def _taken(colour: str = "blue", points: int = 10) -> TakenInfo:
    return TakenInfo((0.0, 0.0), (360.0, 0.0), 180.0, 3.0, 1, (True, True), colour=colour,
                     classifier_colour=colour, colour_confidence=0.8, points=points)


def _moved(mm: float, state: str = "confirmed") -> MovedStick:
    return MovedStick((0.0, 0.0), (100.0, 0.0), 50.0, mm, 0.01, mm / 0.01, 40, (0.0, mm), 0.0, mm, state)


def _r(status: str, taken: list[TakenInfo] | None = None, moved: list[MovedStick] | None = None) -> TurnResult:
    return TurnResult(status, f"{status} reason", taken=taken or [], moved_sticks=moved or [], measured=moved or [])


def test_taken_colour_and_points_come_from_the_primary_camera() -> None:
    out = combine_cameras({"top": _r("ok", [_taken("blue", 10)]), "side": _r("ok", [_taken("red", 5)])}, "top")
    assert out.status == "ok" and out.points == 10 and out.taken[0].colour == "blue" and out.camera == "top"


def test_the_most_severe_status_wins() -> None:
    top = _r("ok", [_taken()])
    assert combine_cameras({"top": top, "side": _r("unclear", [_taken()], [_moved(0.4, "weak")])}, "top").status \
        == "unclear"
    fault = combine_cameras({"top": top, "side": _r("fault", [_taken()], [_moved(0.8)]),
                             "low": _r("unclear")}, "top")
    assert fault.status == "fault" and fault.points == 0
    assert fault.reason.startswith("side camera:")


def test_moved_sticks_keep_their_camera() -> None:
    out = combine_cameras({"top": _r("fault", [_taken()], [_moved(0.6)]),
                           "side": _r("fault", [_taken()], [_moved(0.9), _moved(0.5, "weak")])}, "top")
    assert sorted(m.camera for m in out.moved_sticks) == ["side", "side", "top"]
    assert {m.camera for m in out.measured} == {"top", "side"}


def test_unfinished_only_when_all_cameras_say_so() -> None:
    assert combine_cameras({"top": _r("unfinished"), "side": _r("unfinished")}, "top").status == "unfinished"
    mixed = combine_cameras({"top": _r("unfinished"), "side": _r("ok", [_taken()])}, "top")
    assert mixed.status == "unclear" and mixed.points == 0      # the primary camera saw no taken stick


def test_an_ok_of_another_camera_never_makes_an_unidentified_primary_ok() -> None:
    for primary_status in ("unfinished", "unclear", "not_judged"):
        out = combine_cameras({"top": _r(primary_status), "side": _r("ok", [_taken()])}, "top")
        assert out.status == "unclear", primary_status
        assert primary_status == "unclear" or "did not identify" in out.reason


def test_not_judged_cameras_are_ignored_unless_all_are() -> None:
    out = combine_cameras({"top": _r("ok", [_taken()]), "side": _r("not_judged")}, "top")
    assert out.status == "ok" and out.points == 10
    side_only = combine_cameras({"top": _r("not_judged"), "side": _r("fault", [_taken()], [_moved(1.0)])}, "top")
    assert side_only.status == "fault"
    none = combine_cameras({"top": _r("not_judged"), "side": _r("not_judged")}, "top")
    assert none.status == "not_judged" and "top" in none.reason and "side" in none.reason


def test_one_camera_is_unchanged() -> None:
    single = _r("fault", [_taken()], [_moved(0.7)])
    out = combine_cameras({"top": single}, "top")
    assert (out.status, out.reason, len(out.moved_sticks)) == (single.status, single.reason, 1)
    with pytest.raises(KeyError):
        combine_cameras({"top": single}, "side")
