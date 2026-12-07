"""Fit the stick colour references from labelled photos.

For every labelled stick the colour feature (Lab of the more colourful tip
minus Lab of the body, see ``mikado.colour``) is measured on the labelled
geometry. The script prints the leave-one-image-out accuracy of the
nearest-centre classifier and writes the references (mean and spread per
class) to a YAML file.

Usage:
    python scripts/fit_colours.py \\
        --images datasets/mikado/images/train --labels datasets/mikado/labels/train \\
        --classes configs/classes.yaml --output configs/colours.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import yaml

from mikado.colour import ColourClassifier, ColourConfig, tip_features
from mikado.detect import sticks_from_label_file

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def collect_features(
    images_dir: Path,
    labels_dir: Path,
    class_names: dict[int, str],
    colour_cfg: ColourConfig,
    length_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (features, class ids, image index per feature, sticks without a usable tip)."""
    feats: list[np.ndarray] = []
    ids: list[int] = []
    groups: list[int] = []
    unusable = 0
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS)
    for index, image_path in enumerate(images):
        label_path = labels_dir / (image_path.stem + ".txt")
        if not label_path.exists():
            logger.warning("No label file for %s", image_path.name)
            continue
        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        sticks = sticks_from_label_file(label_path, w, h, class_names)
        if not sticks:
            continue
        px_per_mm = float(np.median([s.length for s in sticks])) / length_mm
        for stick in sticks:
            feature = tip_features(image, stick, sticks, px_per_mm, colour_cfg)
            if feature is None:
                unusable += 1
                continue
            feats.append(feature)
            ids.append(stick.class_id)
            groups.append(index)
    return np.array(feats), np.array(ids), np.array(groups), unusable


def leave_one_image_out(
    features: np.ndarray, ids: np.ndarray, groups: np.ndarray,
    class_names: dict[int, str], colour_cfg: ColourConfig,
) -> tuple[int, int, np.ndarray]:
    """Accuracy when each image is classified with references fitted on all other images."""
    labels = sorted(set(int(i) for i in ids))
    confusion = np.zeros((len(labels), len(labels)), dtype=int)
    correct = 0
    for g in sorted(set(groups.tolist())):
        test = groups == g
        clf = ColourClassifier.fit(features[~test], ids[~test], class_names, colour_cfg)
        for x, y in zip(features[test], ids[test]):
            pred = clf.predict(x)[0]
            correct += int(pred == y)
            if pred in labels:
                confusion[labels.index(int(y)), labels.index(pred)] += 1
    return correct, len(ids), confusion


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit stick colour references from labelled photos")
    parser.add_argument("--images", required=True, help="Directory of labelled images")
    parser.add_argument("--labels", required=True, help="Directory of YOLO-OBB label files")
    parser.add_argument("--classes", default="configs/classes.yaml", help="classes.yaml with class names")
    parser.add_argument("--config", default="configs/judge.yaml", help="judge.yaml (colour and sticks sections)")
    parser.add_argument("--output", default="configs/colours.yaml", help="Output YAML with the references")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")

    class_names = {int(k): str(v) for k, v in yaml.safe_load(Path(args.classes).read_text())["names"].items()}
    config = yaml.safe_load(Path(args.config).read_text()) or {}
    colour_cfg = ColourConfig.from_config(config)
    length_mm = float((config.get("sticks") or {}).get("length_mm", 180.0))

    features, ids, groups, unusable = collect_features(
        Path(args.images), Path(args.labels), class_names, colour_cfg, length_mm
    )
    if len(features) == 0:
        raise SystemExit("No usable labelled sticks found")
    print(f"{len(features)} sticks with a usable tip from {len(set(groups.tolist()))} images "
          f"({unusable} sticks without a usable tip)")

    correct, total, confusion = leave_one_image_out(features, ids, groups, class_names, colour_cfg)
    print(f"Leave-one-image-out accuracy: {correct}/{total} = {100.0 * correct / total:.1f}%")
    labels = sorted(set(int(i) for i in ids))
    print("confusion (rows = label, columns = predicted):")
    print("          " + "".join(f"{class_names.get(c, c):>8}" for c in labels))
    for r, c in enumerate(labels):
        print(f"  {class_names.get(c, c):<8}" + "".join(f"{v:8d}" for v in confusion[r]))

    clf = ColourClassifier.fit(features, ids, class_names, colour_cfg)
    header = (
        "# Stick colour references: Lab of the more colourful tip minus Lab of the body\n"
        "# (feature order da*, db*, dL*), mean and spread per class.\n"
        f"# Produced by: python scripts/fit_colours.py --images {args.images} --labels {args.labels}\n"
        f"#   --classes {args.classes} --config {args.config} --output {args.output}\n"
        f"#   ({len(features)} labelled sticks; leave-one-image-out accuracy {100.0 * correct / total:.1f}%).\n"
        "# The windows (colour section of the config) must be the same when the references are used.\n"
        "# These values belong to ONE stick set and ONE camera / lighting setup.\n"
        "# Refit them for another set or camera.\n"
    )
    Path(args.output).write_text(header + yaml.safe_dump(clf.to_yaml_dict(), sort_keys=False))
    print(f"References written to {args.output}")


if __name__ == "__main__":
    main()
