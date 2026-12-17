"""Colour of the taken stick and its points (D3 item 6).

The colour is read only when the full length of the taken stick is known; otherwise the
colour is unknown and the points are pending (None), never 0. The tip windows lie at
physical distances from the ends (``sticks.tip_length_mm``).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from mikado.change import TakenStick
from mikado.colour import ColourClassifier, ColourConfig, tip_features
from mikado.turn import TakenInfo, TurnConfig, TurnResult, _describe
from mikado.visualize import banner_text, result_banner, summary_line
from tests.helpers import CLASS_NAMES, PX_PER_MM, SceneStick, render_scene

REPO = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((REPO / "configs" / "judge.yaml").read_text())
POINTS = {"blue": 10, "red": 5, "yellow": 2, "green": 3}
COLOURS = ["blue", "red", "yellow", "green"]


@pytest.fixture(scope="module")
def classifier() -> ColourClassifier:
    feats, ids = [], []
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        scene = [SceneStick.at(450 + rng.uniform(-20, 20), 110 + 95 * i, rng.uniform(-8, 8), COLOURS[i % 4])
                 for i in range(8)]
        image = render_scene(scene, seed=seed)
        sticks = [s.as_stick() for s in scene]
        for s in sticks:
            feats.append(tip_features(image, s, sticks, PX_PER_MM))
            ids.append(s.class_id)
    return ColourClassifier.fit(np.array(feats), np.array(ids), CLASS_NAMES)


def _taken(stick: SceneStick, length_mm: float, clean: tuple[bool, bool], approximate: bool) -> TakenStick:
    st = stick.as_stick()
    return TakenStick(st, length_mm * PX_PER_MM, 3.0 * PX_PER_MM, 1, clean, approximate=approximate)


def test_a_middle_piece_of_unpainted_wood_gets_no_colour_and_no_points(classifier) -> None:
    """Reviewer's case: the central 100 mm of a 180 mm blue stick, both ends not clean. It
    used to be read as green (margin 0.58) and scored 3 points."""
    blue = SceneStick.at(450, 450, 10, "blue")
    image = render_scene([blue], seed=4)
    c = (blue.p1 + blue.p2) / 2.0
    u = (blue.p2 - blue.p1) / np.linalg.norm(blue.p2 - blue.p1)
    middle = SceneStick(c - u * 50 * PX_PER_MM, c + u * 50 * PX_PER_MM, "blue")
    info = _describe(_taken(middle, 100.0, (False, False), True), image.astype(np.float32), PX_PER_MM,
                     classifier, POINTS, TurnConfig())
    assert info.colour == "unknown" and info.points is None
    assert info.colour_note == "full length not known"


def test_a_whole_taken_stick_gets_its_colour_and_points(classifier) -> None:
    blue = SceneStick.at(450, 450, 10, "blue")
    image = render_scene([blue], seed=4)
    info = _describe(_taken(blue, 180.0, (True, True), False), image.astype(np.float32), PX_PER_MM,
                     classifier, POINTS, TurnConfig())
    assert info.colour == "blue" and info.points == 10


def test_the_tip_window_follows_the_physical_tip_length() -> None:
    """sticks.tip_length_mm is read; with short tips (8 mm) the windows stay inside the paint
    and the tip still reads blue, where windows as fractions of the length read bare wood."""
    cfg = copy.deepcopy(CONFIG)
    cfg["sticks"]["tip_length_mm"] = 8.0
    colour_cfg = ColourConfig.from_config(cfg)
    assert colour_cfg.tip_length_mm == 8.0
    assert ColourConfig.from_config(CONFIG).tip_length_mm == CONFIG["sticks"]["tip_length_mm"]
    import tests.helpers as helpers
    old = helpers.TIP_LENGTH_MM
    helpers.TIP_LENGTH_MM = 8.0
    try:
        blue = SceneStick.at(450, 450, 10, "blue")
        image = render_scene([blue], seed=4)
    finally:
        helpers.TIP_LENGTH_MM = old
    st = blue.as_stick()
    short = tip_features(image, st, [st], PX_PER_MM, colour_cfg)
    assert short is not None and short[1] < -20                 # b* of the blue paint
    long_windows = tip_features(image, st, [st], PX_PER_MM, ColourConfig.from_config(CONFIG))
    assert abs(long_windows[1]) < abs(short[1])                 # 23 mm windows reach past the 8 mm paint


def _ok(colour: str, points: int | None) -> TurnResult:
    taken = TakenInfo((0.0, 0.0), (360.0, 0.0), 180.0, 3.0, 1, (True, True), colour=colour, points=points)
    return TurnResult("ok", "One stick was taken and nothing else moved.", taken=[taken])


def test_unknown_colour_means_points_pending_not_zero() -> None:
    known, unknown = _ok("blue", 10), _ok("unknown", None)
    assert known.points == 10 and unknown.points is None
    assert unknown.to_dict()["points"] is None
    assert result_banner(unknown) == "OK, colour unknown: points pending"
    assert "+0" not in result_banner(unknown)
    assert result_banner(known) == "OK +10"
    assert banner_text("fault", 0) == "FAULT"


def test_a_check_card_names_the_value_without_adding_it() -> None:
    taken = TakenInfo((0.0, 0.0), (360.0, 0.0), 180.0, 3.0, 1, (True, True), colour="blue", points=10)
    check = TurnResult("unclear", "Possible movement of 0.40 mm.", taken=[taken])
    assert check.points == 0
    assert "a blue stick, worth 10" in summary_line(check)
    assert "colour unknown: points pending" in summary_line(_ok("unknown", None))


def test_a_verdict_card_with_a_very_long_reason_keeps_its_text_boxes_apart() -> None:
    from mikado.turn import MovedStick
    from mikado.visualize import reel_verdict_card, short_reason, taken_line, verdict_card_layout

    taken = TakenInfo((0.0, 0.0), (360.0, 0.0), 180.0, 3.0, 1, (True, True), colour="blue", points=10)
    moved = MovedStick((0.0, 50.0), (300.0, 50.0), 150.0, 1.59, 0.014, 95.0, 150, (1.5, 1.6), 0.2, 1.4,
                       "confirmed")
    reason = "One stick was taken and another stick moved by 1.59 +- 0.014 mm" + ", and more words" * 40 + "."
    result = TurnResult("fault", reason, taken=[taken], moved_sticks=[moved], checked_fraction=0.29)
    for size in ((1280, 720), (1920, 1080)):
        layout = verdict_card_layout(result, "Turn 10", "123 (+4 pending)", size)
        w, h = size
        boxes, texts = layout["boxes"], layout["texts"]
        lines = [t["text"] for t in texts if t["name"].startswith("reason_")]
        assert lines == [short_reason(result), taken_line(result)]
        assert lines == ["Another stick moved 1.59 mm.", "Taken: blue stick, worth 10"]
        inside = {"verdict": "banner", "turn": "banner", "checked": "banner", "reason_0": "reason",
                  "reason_1": "reason", "score": "score"}
        for t in texts:
            x0, y0, x1, y1 = t["rect"]
            assert 0 <= x0 and 0 <= y0 and x1 <= w and y1 <= h, t["name"]
            b = boxes[inside[t["name"]]]
            assert b[0] <= x0 and b[1] <= y0 and x1 <= b[2] and y1 <= b[3], t["name"]
        rects = [t["rect"] for t in texts]
        for i, a in enumerate(rects):
            for b in rects[i + 1:]:
                assert not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]), (a, b)
        named = [boxes[n] for n in ("banner", "pictures", "reason", "score")]
        for i, a in enumerate(named):
            for b in named[i + 1:]:
                assert not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]), (a, b)
        assert reel_verdict_card(result, "Turn 10", "123 (+4 pending)", size).shape == (h, w, 3)
