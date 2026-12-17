"""End-to-end test of the stick observer (detect -> refine -> colour) with a fake detector."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from mikado.colour import ColourClassifier, tip_features
from mikado.detect import Stick
from mikado.pipeline import StickObserver, build_observer
from mikado.refine import StickRefiner
from tests.helpers import CLASS_NAMES, PX_PER_MM, SceneStick, perturb, render_scene

REPO = Path(__file__).resolve().parent.parent


class FakeDetector:
    """Returns fixed proposals: what a YOLO model would give (short, rotated, a
    duplicate in another class, a false box on the mat)."""

    def __init__(self, proposals: list[Stick]) -> None:
        self.proposals = proposals
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[Stick]:
        self.calls += 1
        assert frame.dtype == np.uint8
        return list(self.proposals)


SCENE = [
    SceneStick.at(450, 160, 6, "blue"),
    SceneStick.at(450, 360, -10, "red"),
    SceneStick.at(450, 560, 4, "yellow"),
    SceneStick.at(450, 760, 172, "green"),
]


@pytest.fixture(scope="module")
def classifier() -> ColourClassifier:
    scene = [SceneStick.at(450, 120 + 220 * i, 10 - 7 * i, c)
             for i, c in enumerate(["green", "yellow", "red", "blue"])]
    image = render_scene(scene, seed=31)
    sticks = [s.as_stick() for s in scene]
    feats = np.array([tip_features(image, s, sticks, PX_PER_MM) for s in sticks])
    ids = np.array([s.class_id for s in sticks])
    return ColourClassifier.fit(np.concatenate([feats, feats + 0.5]), np.concatenate([ids, ids]), CLASS_NAMES)


def test_observer_end_to_end(classifier) -> None:
    image = render_scene(SCENE, seed=32).astype(np.float32)        # float frames are accepted
    proposals = [perturb(s, shorten=0.1, rotate_deg=0.7, class_id=0, class_name="item") for s in SCENE]
    duplicate = replace(perturb(SCENE[0], shorten=0.12, rotate_deg=-0.4, confidence=0.2), class_id=3)
    false_box = Stick.from_line((80.0, 470.0), (700.0, 475.0), 12.0, confidence=0.3)
    detector = FakeDetector(proposals + [duplicate, false_box])
    observer = StickObserver(detector, StickRefiner(), classifier)

    observation = observer.observe(image)

    assert detector.calls == 1
    assert observation.px_per_mm == pytest.approx(PX_PER_MM, rel=0.02)
    assert len(observation.sticks) == len(SCENE)
    for truth in SCENE:
        centre = (truth.p1 + truth.p2) / 2
        (stick,) = [s for s in observation.sticks if np.linalg.norm(np.mean(s.endpoints, axis=0) - centre) < 8]
        assert stick.class_name == truth.colour
        assert stick.length == pytest.approx(180 * PX_PER_MM, rel=0.01)


def test_observe_from_sticks_needs_no_detector(classifier) -> None:
    image = render_scene(SCENE[:2], seed=33)
    observer = StickObserver(None, StickRefiner(), classifier)
    observation = observer.observe_from_sticks(image, [s.as_stick() for s in SCENE[:2]])
    assert [s.class_name for s in observation.sticks] == ["blue", "red"]
    with pytest.raises(ValueError):
        observer.observe(image)


def test_build_observer_from_repo_configs() -> None:
    observer = build_observer(None, REPO / "configs" / "judge.yaml")
    assert observer.detector is None
    names = {r.name for r in observer.colour_classifier.references}
    assert names == {"blue", "red", "yellow", "green"}
    config = yaml.safe_load((REPO / "configs" / "judge.yaml").read_text())
    assert observer.refiner.config.length_mm == config["sticks"]["length_mm"]
    assert observer.colour_classifier.config.tip_window == tuple(config["colour"]["tip_window"])


def test_code_defaults_equal_judge_yaml() -> None:
    """Tunables have defaults in the code that equal configs/judge.yaml."""
    from mikado.colour import ColourConfig
    from mikado.mat import MatConfig
    from mikado.refine import RefineConfig

    config = yaml.safe_load((REPO / "configs" / "judge.yaml").read_text())
    assert RefineConfig.from_config(config) == RefineConfig()
    assert MatConfig.from_config(config) == MatConfig()
    assert replace(ColourConfig.from_config(config), references=None) == ColourConfig()
    for key in ("refine", "mat", "colour"):
        unknown = set(config[key]) - set({"refine": RefineConfig, "mat": MatConfig, "colour": ColourConfig}[key].__dataclass_fields__)
        assert not unknown, f"{key}: keys not read by the code: {unknown}"
