"""Observe sticks on images or video and visualise them.

Runs the full stick observation (``mikado.pipeline``): the YOLO-OBB detector
proposes sticks, the refiner measures their geometry from the pixels and the
colour classifier reads the painted tips. Boxes are drawn in the stick colour
(white = unknown colour).

Usage:
    python scripts/run_inference.py --model weights/best.pt --input image.jpg
    python scripts/run_inference.py --model weights/best.pt --input frames/ --show
    python scripts/run_inference.py --model weights/best.pt --input video.mp4 --output out.mp4
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from mikado.detect import Stick
from mikado.pipeline import StickObserver, build_observer
from mikado.visualize import draw_sticks

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


# Drawing colour (BGR) per stick colour class; anything else is drawn white.
_CLASS_BGR = {"blue": (255, 80, 0), "red": (120, 60, 255), "yellow": (0, 200, 255), "green": (120, 255, 120)}
_UNKNOWN_BGR = (255, 255, 255)


def draw_observation(frame: np.ndarray, sticks: list[Stick]) -> np.ndarray:
    """Draw every stick in the colour of its class."""
    out = frame.copy()
    for name in sorted({s.class_name for s in sticks}):
        out = draw_sticks(out, [s for s in sticks if s.class_name == name], colour=_CLASS_BGR.get(name, _UNKNOWN_BGR))
    return out


def run_on_image(
    observer: StickObserver,
    image_path: Path,
    show: bool,
    output_dir: Path | None,
) -> None:
    frame = cv2.imread(str(image_path))
    if frame is None:
        logger.error("Cannot read image: %s", image_path)
        return

    observation = observer.observe(frame)
    vis = draw_observation(frame, observation.sticks)
    logger.info("%s: %d sticks (%.2f px/mm)", image_path.name, len(observation.sticks), observation.px_per_mm)

    if output_dir:
        out_path = output_dir / image_path.name
        cv2.imwrite(str(out_path), vis)

    if show:
        cv2.imshow(image_path.name, vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_on_video(
    observer: StickObserver,
    video_path: Path,
    show: bool,
    output_path: Path | None,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error("Cannot open video: %s", video_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        vis = draw_observation(frame, observer.observe(frame).sticks)

        if writer:
            writer.write(vis)
        if show:
            cv2.imshow("Mikado inference", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Observe sticks (detect, refine, colour) on images or video")
    parser.add_argument("--model", required=True, help="Path to YOLO .pt weights file")
    parser.add_argument("--input", required=True, help="Image file, image directory, or video file")
    parser.add_argument("--output", default=None, help="Output file or directory for results")
    parser.add_argument("--config", default="configs/judge.yaml", help="Path to judge.yaml")
    parser.add_argument("--show", action="store_true", help="Display results in a window")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    observer = build_observer(args.model, args.config)

    input_path = Path(args.input)

    if input_path.is_dir():
        output_dir = Path(args.output) if args.output else None
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
        images = [p for p in sorted(input_path.rglob("*")) if p.suffix.lower() in _IMAGE_EXTENSIONS]
        logger.info("Running inference on %d images", len(images))
        for img_path in images:
            run_on_image(observer, img_path, args.show, output_dir)

    elif input_path.suffix.lower() in _IMAGE_EXTENSIONS:
        output_dir = Path(args.output) if args.output else None
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
        run_on_image(observer, input_path, args.show, output_dir)

    elif input_path.suffix.lower() in _VIDEO_EXTENSIONS:
        output_path = Path(args.output) if args.output else None
        run_on_video(observer, input_path, args.show, output_path)

    else:
        logger.error("Unsupported input type: %s", input_path)


if __name__ == "__main__":
    main()
