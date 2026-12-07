"""YOLO-OBB inference wrapper for Mikado stick detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mikado.utils import Corners, line_to_obb_corners, obb_angle, obb_centroid, obb_to_line

logger = logging.getLogger(__name__)

UNKNOWN_CLASS_ID = -1
UNKNOWN_CLASS_NAME = "unknown"


@dataclass
class Stick:
    """A single stick: oriented box, class and confidence.

    ``class_id``/``class_name`` are the colour of the stick (``-1``/``"unknown"``
    when it is not known). ``hidden_ends`` marks ends that were not seen on the
    mat and were placed from the known stick length; ``cut_by_border`` marks
    sticks that leave the image.
    """

    corners: Corners        # (4, 2) float32 array of corner points
    class_id: int
    confidence: float
    class_name: str = ""
    colour_confidence: float = 0.0
    hidden_ends: tuple[bool, bool] = (False, False)
    cut_by_border: bool = False

    @classmethod
    def from_line(
        cls,
        p1: np.ndarray | tuple[float, float],
        p2: np.ndarray | tuple[float, float],
        width: float,
        class_id: int = UNKNOWN_CLASS_ID,
        confidence: float = 1.0,
        class_name: str = UNKNOWN_CLASS_NAME,
    ) -> "Stick":
        """Build a stick from its centre line (tip to tip) and its width in pixels."""
        corners = line_to_obb_corners(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), width)
        return cls(corners=corners, class_id=class_id, confidence=confidence, class_name=class_name)

    @property
    def centroid(self) -> tuple[float, float]:
        return obb_centroid(self.corners)

    @property
    def angle(self) -> float:
        return obb_angle(self.corners)

    @property
    def endpoints(self) -> tuple[np.ndarray, np.ndarray]:
        """The two ends of the centre line (mid points of the short sides)."""
        p1, p2, _ = obb_to_line(self.corners)
        return p1, p2

    @property
    def length(self) -> float:
        """Tip-to-tip length in pixels."""
        p1, p2, _ = obb_to_line(self.corners)
        return float(np.linalg.norm(p2 - p1))

    @property
    def width(self) -> float:
        """Box width (short side) in pixels."""
        return obb_to_line(self.corners)[2]

    def __repr__(self) -> str:
        cx, cy = self.centroid
        return (
            f"Stick(class={self.class_name!r}, conf={self.confidence:.2f}, "
            f"centroid=({cx:.1f}, {cy:.1f}), angle={self.angle:.1f}°, length={self.length:.1f})"
        )


def sticks_from_label_file(
    path: str | Path,
    image_width: int,
    image_height: int,
    class_names: dict[int, str],
) -> list[Stick]:
    """Read a YOLO-OBB label file (normalised corners) into pixel-space sticks.

    Labels made from tip-to-tip clicks carry the exact stick geometry, so the
    sticks get confidence 1.
    """
    sticks: list[Stick] = []
    scale = np.array([image_width, image_height], dtype=np.float64)
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) != 9:
            continue
        class_id = int(parts[0])
        corners = (np.array(parts[1:], dtype=np.float64).reshape(4, 2) * scale).astype(np.float32)
        sticks.append(Stick(
            corners=corners,
            class_id=class_id,
            confidence=1.0,
            class_name=class_names.get(class_id, str(class_id)),
        ))
    return sticks


class Detector:
    """Wraps Ultralytics YOLO-OBB model for stick detection.

    The network only *proposes* sticks: geometry and colour are measured from the
    pixels afterwards (``mikado.refine``, ``mikado.colour``). NMS is class-agnostic
    (one stick must not survive as several colour classes). The confidence
    threshold depends on the weights and is chosen per model with
    ``scripts/evaluate_sticks.py --conf ...``. Works with single-class and colour-class weights and with both
    YOLO11 and YOLO26 output formats.

    Args:
        model_path: Path to the .pt weights file.
        confidence_threshold: Minimum confidence to include a proposal (per model).
        iou_nms_threshold: NMS IoU threshold (used by YOLO11, ignored by YOLO26).
        input_size: Inference image size (pixels).
        class_names: Optional mapping from class_id to name.
    """

    def __init__(
        self,
        model_path: str | Path,
        confidence_threshold: float = 0.25,
        iou_nms_threshold: float = 0.5,
        input_size: int = 1280,
        class_names: dict[int, str] | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("ultralytics is required: pip install ultralytics") from exc

        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_nms_threshold = iou_nms_threshold
        self.input_size = input_size
        self.class_names: dict[int, str] = class_names or {}

        logger.info("Loading YOLO-OBB model from %s", self.model_path)
        self._model = YOLO(str(self.model_path))
        logger.info("Model loaded successfully")

    @classmethod
    def from_config(cls, model_path: str | Path, config: dict[str, Any]) -> "Detector":
        """Create a Detector from a judge.yaml detection config block."""
        detection = config.get("detection", {})
        return cls(
            model_path=model_path,
            confidence_threshold=detection.get("confidence_threshold", 0.25),
            iou_nms_threshold=detection.get("iou_nms_threshold", 0.5),
            input_size=detection.get("input_size", 1280),
        )

    def detect(self, frame: np.ndarray) -> list[Stick]:
        """Run detection on a single frame.

        Args:
            frame: BGR image as a numpy array (H, W, 3).

        Returns:
            List of Stick objects, filtered by confidence threshold.
        """
        results = self._model.predict(
            frame,
            imgsz=self.input_size,
            conf=self.confidence_threshold,
            iou=self.iou_nms_threshold,
            agnostic_nms=True,
            verbose=False,
        )

        sticks: list[Stick] = []
        for result in results:
            if result.obb is None:
                continue
            sticks.extend(self._parse_obb_result(result))

        logger.debug("Detected %d sticks", len(sticks))
        return sticks

    def _parse_obb_result(self, result: Any) -> list[Stick]:
        """Parse an Ultralytics OBB result object into Stick instances."""
        obb = result.obb
        sticks: list[Stick] = []

        # obb.xyxyxyxy: (N, 4, 2) tensor of corner points in pixel coords
        # obb.cls: (N,) class indices
        # obb.conf: (N,) confidence scores
        if obb.xyxyxyxy is None or len(obb.xyxyxyxy) == 0:
            return sticks

        corners_batch = obb.xyxyxyxy.cpu().numpy()   # (N, 4, 2)
        classes = obb.cls.cpu().numpy().astype(int)  # (N,)
        confs = obb.conf.cpu().numpy()               # (N,)

        # Use model names if class_names not provided
        model_names: dict[int, str] = self.class_names
        if not model_names and hasattr(result, "names"):
            model_names = result.names or {}

        for corners, class_id, conf in zip(corners_batch, classes, confs):
            stick = Stick(
                corners=corners.astype(np.float32),
                class_id=int(class_id),
                confidence=float(conf),
                class_name=model_names.get(int(class_id), str(class_id)),
            )
            sticks.append(stick)

        return sticks
