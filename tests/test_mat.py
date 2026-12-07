"""Tests for the mat colour model on a shaded synthetic mat."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from mikado.mat import estimate_mat, mat_mask
from tests.helpers import PX_PER_MM, STICK_WIDTH_MM, SceneStick, render_mat, render_scene

SCENE = [
    SceneStick.at(450, 200, 8, "blue"),
    SceneStick.at(450, 380, -20, "red"),
    SceneStick.at(450, 560, 3, "yellow"),
    SceneStick.at(450, 740, 15, "green"),
    SceneStick.at(200, 450, 85, "green"),
]


def _line_mask(shape: tuple[int, int], sticks: list[SceneStick], thickness: int) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for s in sticks:
        cv2.line(mask, tuple(np.int32(np.round(s.p1))), tuple(np.int32(np.round(s.p2))), 255, thickness)
    return mask > 0


def test_plain_shaded_mat_is_mat() -> None:
    img = np.clip(render_mat(600, 800, seed=3), 0, 255).astype(np.uint8)
    mask = mat_mask(img, estimate_mat(img))
    assert mask.mean() > 0.995


def test_mat_mask_separates_sticks_from_shaded_mat() -> None:
    img = render_scene(SCENE, seed=1)
    mask = mat_mask(img, estimate_mat(img))
    near = _line_mask(mask.shape, SCENE, int(2 * 15 * PX_PER_MM))       # 15 mm around every stick
    assert mask[~near].mean() >= 0.99
    for stick in SCENE:
        centre_line = _line_mask(mask.shape, [stick], 1)
        not_mat = 1.0 - mask[centre_line].mean()
        assert not_mat >= 0.97, f"{stick.colour}: only {not_mat:.3f} of the centre line is not mat"


def test_mat_mask_marks_letterbox_bars_as_not_mat() -> None:
    img = render_scene(SCENE[:2], seed=2)
    img[:60] = 0
    img[-60:] = 0
    model = estimate_mat(img)
    assert model.content_box[1] == pytest.approx(60, abs=1) and model.content_box[3] == pytest.approx(img.shape[0] - 60, abs=1)
    mask = mat_mask(img, model)
    assert not mask[:60].any() and not mask[-60:].any()
    width = int(STICK_WIDTH_MM * PX_PER_MM)
    assert mask[200:-200, :][~_line_mask(img.shape[:2], SCENE[:2], 6 * width)[200:-200, :]].mean() > 0.99
