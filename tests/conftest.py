"""Shared pytest fixtures for Mikado Judge tests."""

from __future__ import annotations

import numpy as np
import pytest

from mikado.detect import Stick

from tests.helpers import make_stick


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def horizontal_stick() -> Stick:
    """A horizontal stick centred at (100, 100)."""
    return make_stick(cx=100.0, cy=100.0, w=80.0, h=6.0, angle_deg=0.0)


@pytest.fixture
def vertical_stick() -> Stick:
    """A vertical stick centred at (200, 200)."""
    return make_stick(cx=200.0, cy=200.0, w=80.0, h=6.0, angle_deg=90.0)


@pytest.fixture
def diagonal_stick() -> Stick:
    """A 45° diagonal stick centred at (150, 150)."""
    return make_stick(cx=150.0, cy=150.0, w=80.0, h=6.0, angle_deg=45.0)


@pytest.fixture
def blank_frame() -> np.ndarray:
    """A blank 640×480 BGR image."""
    return np.zeros((480, 640, 3), dtype=np.uint8)
