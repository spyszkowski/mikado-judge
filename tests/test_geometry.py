"""Tests for the stick centre line (obb_to_line / obb_angle) and the Stick geometry API."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mikado.detect import UNKNOWN_CLASS_ID, UNKNOWN_CLASS_NAME, Stick, sticks_from_label_file
from mikado.utils import line_to_obb_corners, obb_angle, obb_to_corners, obb_to_line

CENTRE = np.array([300.0, 200.0])
LENGTH, WIDTH = 180.0, 6.0


def _ultralytics_corners(cx: float, cy: float, w: float, h: float, angle_deg: float) -> np.ndarray:
    """Corner order of Ultralytics ``xywhr2xyxyxyxy`` (the first edge is the ``h`` side)."""
    a = math.radians(angle_deg)
    v1 = np.array([math.cos(a), math.sin(a)]) * w / 2.0
    v2 = np.array([-math.sin(a), math.cos(a)]) * h / 2.0
    c = np.array([cx, cy])
    return np.array([c + v1 + v2, c + v1 - v2, c - v1 - v2, c - v1 + v2], dtype=np.float32)


def _true_ends(angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    u = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
    return CENTRE - u * LENGTH / 2, CENTRE + u * LENGTH / 2


def _corner_orders(angle_deg: float) -> dict[str, np.ndarray]:
    p1, p2 = _true_ends(angle_deg)
    return {
        "labels (line_to_obb_corners)": line_to_obb_corners(*p1, *p2, WIDTH),
        "ultralytics, w = long side": _ultralytics_corners(*CENTRE, LENGTH, WIDTH, angle_deg),
        "ultralytics, w = short side": _ultralytics_corners(*CENTRE, WIDTH, LENGTH, angle_deg + 90.0),
        "obb_to_corners": obb_to_corners(*CENTRE, LENGTH, WIDTH, angle_deg),
    }


@pytest.mark.parametrize("angle_deg", [0.0, 17.0, 89.0, 90.0, 133.0, 179.5])
def test_obb_to_line_and_angle_independent_of_corner_order(angle_deg: float) -> None:
    t1, t2 = _true_ends(angle_deg)
    for name, corners in _corner_orders(angle_deg).items():
        p1, p2, width = obb_to_line(corners)
        ends_ok = (np.allclose(p1, t1, atol=1e-3) and np.allclose(p2, t2, atol=1e-3)) or (
            np.allclose(p1, t2, atol=1e-3) and np.allclose(p2, t1, atol=1e-3)
        )
        assert ends_ok, f"{name}: ends {p1}, {p2} != {t1}, {t2}"
        assert width == pytest.approx(WIDTH, abs=1e-3), name
        angle = obb_angle(corners)
        assert 0.0 <= angle < 180.0, name
        diff = abs(angle - angle_deg % 180.0)
        assert min(diff, 180.0 - diff) < 1e-3, f"{name}: angle {angle} != {angle_deg}"


def test_obb_to_line_starting_corner_does_not_matter() -> None:
    corners = line_to_obb_corners(10.0, 20.0, 150.0, 90.0, 5.0)
    for shift in range(4):
        p1, p2, width = obb_to_line(np.roll(corners, shift, axis=0))
        assert {tuple(np.round(p1, 3)), tuple(np.round(p2, 3))} == {(10.0, 20.0), (150.0, 90.0)}
        assert width == pytest.approx(5.0, abs=1e-4)


def test_stick_from_line_properties() -> None:
    stick = Stick.from_line((10.0, 10.0), (130.0, 60.0), 4.0)
    p1, p2 = stick.endpoints
    assert np.allclose(p1, (10.0, 10.0), atol=1e-3) and np.allclose(p2, (130.0, 60.0), atol=1e-3)
    assert stick.length == pytest.approx(130.0, abs=1e-3)
    assert stick.width == pytest.approx(4.0, abs=1e-3)
    assert stick.class_id == UNKNOWN_CLASS_ID and stick.class_name == UNKNOWN_CLASS_NAME
    assert stick.colour_confidence == 0.0
    assert stick.angle == pytest.approx(math.degrees(math.atan2(50.0, 120.0)), abs=1e-3)


def test_sticks_from_label_file(tmp_path) -> None:
    w, h = 400, 200
    corners = line_to_obb_corners(40.0, 50.0, 340.0, 150.0, 8.0)
    norm = corners / np.array([w, h], dtype=np.float32)
    line = "2 " + " ".join(f"{v:.6f}" for v in norm.reshape(-1))
    path = tmp_path / "img.txt"
    path.write_text(line + "\n\n")
    sticks = sticks_from_label_file(path, w, h, {2: "red"})
    assert len(sticks) == 1
    s = sticks[0]
    assert s.class_id == 2 and s.class_name == "red" and s.confidence == 1.0
    p1, p2 = s.endpoints
    assert np.allclose(p1, (40.0, 50.0), atol=0.01) and np.allclose(p2, (340.0, 150.0), atol=0.01)
