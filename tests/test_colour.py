"""Tests for the tip colour features and the nearest-centre colour classifier."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from mikado.colour import ColourClassifier, ColourConfig, tip_features
from mikado.detect import UNKNOWN_CLASS_ID, UNKNOWN_CLASS_NAME
from mikado.refine import StickRefiner
from tests.helpers import CLASS_IDS, CLASS_NAMES, PX_PER_MM, SceneStick, perturb, render_scene

COLOURS = ["blue", "red", "yellow", "green"]


def _training_scene(seed: int) -> list[SceneStick]:
    rng = np.random.default_rng(seed)
    return [
        SceneStick.at(450 + rng.uniform(-20, 20), 110 + 95 * i, rng.uniform(-8, 8), COLOURS[i % 4])
        for i in range(8)
    ]


@pytest.fixture(scope="module")
def classifier() -> ColourClassifier:
    """References fitted on two rendered scenes (labelled geometry)."""
    feats, ids = [], []
    for seed in (1, 2):
        scene = _training_scene(seed)
        image = render_scene(scene, seed=seed)
        sticks = [s.as_stick() for s in scene]
        for s in sticks:
            f = tip_features(image, s, sticks, PX_PER_MM)
            assert f is not None
            feats.append(f)
            ids.append(s.class_id)
    return ColourClassifier.fit(np.array(feats), np.array(ids), CLASS_NAMES)


def test_tip_feature_of_pale_tip_is_small_but_not_zero() -> None:
    scene = [SceneStick.at(450, 300, 0, "green"), SceneStick.at(450, 600, 0, "blue")]
    image = render_scene(scene, seed=3)
    sticks = [s.as_stick() for s in scene]
    green = tip_features(image, sticks[0], sticks, PX_PER_MM)
    blue = tip_features(image, sticks[1], sticks, PX_PER_MM)
    assert np.hypot(green[0], green[1]) < np.hypot(blue[0], blue[1])
    assert blue[1] < -20          # blue tips: b* far below the wood body


def test_every_class_including_the_pale_one_is_classified_on_refined_geometry(classifier) -> None:
    scene = [SceneStick.at(450, 150 + 170 * i, 25 - 15 * i, c) for i, c in enumerate(COLOURS)]
    image = render_scene(scene, seed=7)
    proposals = [perturb(s, shorten=0.1, rotate_deg=0.8) for s in scene]
    result = StickRefiner().refine(image, proposals)
    coloured = classifier.classify(image, result.sticks, result.px_per_mm)
    assert len(coloured) == 4
    for truth in scene:
        centre = (truth.p1 + truth.p2) / 2
        (stick,) = [s for s in coloured if np.linalg.norm(np.mean(s.endpoints, axis=0) - centre) < 10]
        assert stick.class_name == truth.colour
        assert stick.class_id == CLASS_IDS[truth.colour]
        assert 0.0 < stick.colour_confidence <= 1.0


def test_stick_with_both_tips_covered_is_unknown(classifier) -> None:
    target = SceneStick.at(450, 450, 0, "red")
    # two sticks on top, each lying over one painted tip at a shallow angle
    # (a steep crossing only hides a few mm of the tip window, which is then still used)
    tip_centre_mm = 13.5
    covers = [
        SceneStick.at(float(target.p1[0]) + tip_centre_mm * PX_PER_MM, 450, 8, "yellow"),
        SceneStick.at(float(target.p2[0]) - tip_centre_mm * PX_PER_MM, 450, -8, "yellow"),
    ]
    image = render_scene([target] + covers, seed=9)
    sticks = [s.as_stick() for s in [target] + covers]
    assert tip_features(image, sticks[0], sticks, PX_PER_MM) is None
    coloured = classifier.classify(image, sticks, PX_PER_MM)
    assert coloured[0].class_id == UNKNOWN_CLASS_ID
    assert coloured[0].class_name == UNKNOWN_CLASS_NAME
    assert coloured[0].colour_confidence == 0.0
    # with one tip free the colour is read from that tip
    image_one = render_scene([target, covers[0]], seed=9)
    one_free = classifier.classify(image_one, sticks[:2], PX_PER_MM)
    assert one_free[0].class_name == "red"


def test_classes_without_reference_are_never_predicted(classifier) -> None:
    predicted = {classifier.predict(np.array(f, dtype=float))[0]
                 for f in np.random.default_rng(0).uniform(-60, 60, size=(200, 3))}
    assert 0 not in predicted and predicted <= set(CLASS_IDS.values())


def test_references_round_trip_through_yaml(classifier, tmp_path) -> None:
    path = tmp_path / "colours.yaml"
    path.write_text(yaml.safe_dump(classifier.to_yaml_dict(), sort_keys=False))
    loaded = ColourClassifier.from_yaml(path, ColourConfig())
    feature = classifier.references[2].mean
    assert loaded.predict(feature)[:2] == classifier.predict(feature)[:2]
    assert {r.name for r in loaded.references} == set(COLOURS)
