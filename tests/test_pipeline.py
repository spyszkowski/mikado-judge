"""End-to-end test of the stick observer (detect -> refine -> colour) with a fake detector."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from mikado.colour import ColourClassifier, tip_features
from mikado.detect import Stick
from mikado.align import FrameAligner
from mikado.judge import Judge
from mikado.pipeline import StickObserver, build_observer, judge_turn
from mikado.refine import StickRefiner
from mikado.track import StickMatcher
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


class SequenceDetector:
    """Returns the given proposal lists one call after the other (before, then after)."""

    def __init__(self, *proposals: list[Stick]) -> None:
        self.proposals = list(proposals)

    def detect(self, frame: np.ndarray) -> list[Stick]:
        return list(self.proposals.pop(0))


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
    assert vars(Judge.from_config(config)) == vars(Judge())
    for key in ("refine", "mat", "colour"):
        unknown = set(config[key]) - set({"refine": RefineConfig, "mat": MatConfig, "colour": ColourConfig}[key].__dataclass_fields__)
        assert not unknown, f"{key}: keys not read by the code: {unknown}"


def _judge_pair(classifier: ColourClassifier, after_scene: list[SceneStick]):
    """Render before (SCENE) and after with the same mat and noise, propose every
    stick like a detector would and judge the turn with the shared pipeline function."""
    before_image = render_scene(SCENE, seed=40)
    after_image = render_scene(after_scene, seed=40)
    detector = SequenceDetector([perturb(s, shorten=0.1, rotate_deg=0.5) for s in SCENE],
                                [perturb(s, shorten=0.1, rotate_deg=-0.5) for s in after_scene])
    observer = StickObserver(detector, StickRefiner(), classifier)
    return judge_turn(before_image, after_image, observer, FrameAligner(), StickMatcher(), Judge())


def _centre(stick: Stick) -> np.ndarray:
    return np.mean(stick.endpoints, axis=0)


def test_judge_turn_legal_removal(classifier) -> None:
    taken = SCENE[1]
    turn = _judge_pair(classifier, [SCENE[0], SCENE[2], SCENE[3]])
    result = turn.result
    assert len(turn.before.sticks) == len(SCENE) and len(turn.after.sticks) == len(SCENE) - 1
    assert not result.fault
    assert not result.ambiguous_target
    assert result.target_stick is not None
    assert np.linalg.norm(_centre(result.target_stick) - (taken.p1 + taken.p2) / 2) < 3.0
    assert result.target_stick.class_name == taken.colour == "red"


def test_judge_turn_removal_and_a_3mm_push_is_a_fault(classifier) -> None:
    pushed = SCENE[2]
    shift = np.array([0.0, 3.0 * PX_PER_MM])                       # 3 mm sideways
    after = [SCENE[0], SceneStick(pushed.p1 + shift, pushed.p2 + shift, pushed.colour), SCENE[3]]   # red taken
    result = _judge_pair(classifier, after).result
    assert result.fault
    assert result.target_stick.class_name == "red"
    (moved,) = result.moved_sticks
    assert moved.before.class_name == "yellow"
    assert moved.centroid_displacement_px == pytest.approx(3.0 * PX_PER_MM, abs=1.5)
