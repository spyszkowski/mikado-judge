"""Stick observation pipeline: detect -> refine -> colour.

The detector proposes sticks, the refiner measures their geometry from the
pixels, the colour classifier reads the painted tips. Used to observe the sticks
of one photo (``scripts/run_inference.py``, ``evaluate_sticks.py``, the
pre-annotations of ``semi_auto_label.py``). A turn is judged from the pixels by
``mikado.turn.judge_stills``, without the detector.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import yaml

from mikado.colour import ColourClassifier
from mikado.detect import Detector, Stick
from mikado.mat import MatModel
from mikado.refine import StickRefiner

logger = logging.getLogger(__name__)


class StickProposer(Protocol):
    """Anything that proposes sticks for a frame (the YOLO ``Detector`` or a fake)."""

    def detect(self, frame: np.ndarray) -> list[Stick]: ...


@dataclass
class Observation:
    """Refined, coloured sticks of one frame with the scale and mat model used."""

    sticks: list[Stick]
    px_per_mm: float
    mat: MatModel


class StickObserver:
    """Runs detector, refiner and colour classifier on a frame."""

    def __init__(
        self,
        detector: StickProposer | None,
        refiner: StickRefiner,
        colour_classifier: ColourClassifier | None,
    ) -> None:
        self.detector = detector
        self.refiner = refiner
        self.colour_classifier = colour_classifier

    def observe(self, frame_bgr: np.ndarray) -> Observation:
        """Detect, refine and colour the sticks of one frame."""
        if self.detector is None:
            raise ValueError("StickObserver has no detector; use observe_from_sticks")
        frame = _as_uint8(frame_bgr)
        proposals = self.detector.detect(frame)
        logger.debug("%d proposals", len(proposals))
        return self.observe_from_sticks(frame, proposals)

    def observe_from_sticks(self, frame_bgr: np.ndarray, sticks: list[Stick]) -> Observation:
        """Refine and colour given sticks (e.g. labelled geometry) without the detector."""
        frame = _as_uint8(frame_bgr)
        result = self.refiner.refine(frame, sticks)
        refined = result.sticks
        if self.colour_classifier is not None and refined:
            refined = self.colour_classifier.classify(frame, refined, result.px_per_mm)
        return Observation(refined, result.px_per_mm, result.mat)


def build_observer(
    model_path: str | Path | None,
    config_path: str | Path = "configs/judge.yaml",
    colours_path: str | Path | None = None,
) -> StickObserver:
    """Build an observer from weights and the YAML files.

    ``colours_path`` overrides ``colour.references`` of the config (which is
    resolved relative to the repository root, the parent of the config folder).
    Without ``model_path`` the observer has no detector (``observe_from_sticks`` only).
    """
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text()) or {}
    detector = Detector.from_config(model_path, config) if model_path else None
    refiner = StickRefiner.from_config(config)
    if colours_path is not None:
        config.setdefault("colour", {})["references"] = str(Path(colours_path).resolve())
    base_dir = config_path.resolve().parent.parent
    classifier = ColourClassifier.from_config(config, base_dir=base_dir)
    return StickObserver(detector, refiner, classifier)


def _as_uint8(frame: np.ndarray) -> np.ndarray:
    if frame.dtype == np.uint8:
        return frame
    return np.clip(frame, 0, 255).astype(np.uint8)
