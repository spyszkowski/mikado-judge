"""Generate pre-annotations for CVAT using a partially-trained model.

Runs the stick observation (detect -> refine -> colour, ``mikado.pipeline``) on
unlabelled frames and exports the refined, coloured sticks in YOLO-OBB txt
format, ready to be imported into CVAT for human correction. Sticks whose
colour is unknown (both tips hidden) have no valid class id and are not written;
their number is printed.

Usage:
    python scripts/semi_auto_label.py \\
        --model weights/best.pt \\
        --input frames/unlabelled/ \\
        --output labels/pre_annotated/ \\
        --confidence 0.25
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from mikado.detect import UNKNOWN_CLASS_ID
from mikado.pipeline import StickObserver, build_observer

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def _corners_to_yolo_obb(corners: np.ndarray, img_w: int, img_h: int) -> str:
    """Convert (4,2) corner array to a YOLO-OBB label line (normalised).

    Sticks cut by the image border have corners slightly outside the image;
    label coordinates are clipped to [0, 1].
    """
    coords = []
    for x, y in corners:
        coords.append(f"{min(max(x / img_w, 0.0), 1.0):.6f}")
        coords.append(f"{min(max(y / img_h, 0.0), 1.0):.6f}")
    return " ".join(coords)


def predict_and_save(
    observer: StickObserver,
    image_path: Path,
    output_dir: Path,
) -> tuple[int, int]:
    """Observe one image and write a pre-annotation .txt file.

    Returns ``(sticks written, sticks skipped because their colour is unknown)``.
    """
    frame = cv2.imread(str(image_path))
    if frame is None:
        logger.error("Cannot read: %s", image_path)
        return 0, 0

    h, w = frame.shape[:2]
    sticks = observer.observe(frame).sticks

    lines: list[str] = []
    skipped = 0
    for stick in sticks:
        if stick.class_id == UNKNOWN_CLASS_ID:
            skipped += 1
            continue
        coords = _corners_to_yolo_obb(stick.corners, w, h)
        lines.append(f"{stick.class_id} {coords}")

    out_path = output_dir / (image_path.stem + ".txt")
    out_path.write_text("\n".join(lines) + "\n" if lines else "")
    return len(lines), skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CVAT pre-annotations with a partially-trained model")
    parser.add_argument("--model", required=True, help="Path to YOLO .pt weights file")
    parser.add_argument("--input", required=True, help="Directory of unlabelled images")
    parser.add_argument("--output", required=True, help="Output directory for pre-annotation .txt files")
    parser.add_argument("--config", default="configs/judge.yaml", help="Path to judge.yaml")
    parser.add_argument("--confidence", type=float, default=None,
                        help="Detector confidence threshold for proposals (default: detection.confidence_threshold "
                             "of the config; proposals are verified against the pixels afterwards)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    observer = build_observer(args.model, args.config)
    if args.confidence is not None:
        observer.detector.confidence_threshold = args.confidence

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = [p for p in sorted(input_dir.rglob("*")) if p.suffix.lower() in _IMAGE_EXTENSIONS]
    if not images:
        logger.error("No images found in %s", input_dir)
        return

    total_sticks = total_skipped = 0
    for img_path in images:
        n, skipped = predict_and_save(observer, img_path, output_dir)
        total_sticks += n
        total_skipped += skipped
        logger.debug("%s → %d sticks (%d of unknown colour skipped)", img_path.name, n, skipped)

    print(f"Pre-annotated {len(images)} images, {total_sticks} sticks total → {output_dir}")
    if total_skipped:
        print(f"{total_skipped} sticks of unknown colour were not written (add them by hand).")
    print("Import the .txt files into CVAT for human review and correction.")


if __name__ == "__main__":
    main()
