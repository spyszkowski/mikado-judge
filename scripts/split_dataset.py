"""Re-split an existing YOLO dataset by game session into a NEW folder.

The source dataset is only read, never changed: the new split is written into
``--output``, which must not exist or be empty. After copying, the number of
images and labels in the output is checked against the source.

Note: the session key is the file name before the last ``_f`` (the source video),
which is not necessarily a game or an independent pile.

Usage:
    python scripts/split_dataset.py --dataset datasets/mikado/ --output datasets/mikado_resplit/ --val-ratio 0.2
"""

from __future__ import annotations

import argparse
import logging
import random
import shutil
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def _session_key(stem: str) -> str:
    if "_f" in stem:
        return stem.rsplit("_f", 1)[0]
    return stem


def collect_pairs(dataset_dir: Path) -> list[tuple[Path, Path]]:
    """Image/label pairs of every existing split (``images/<split>``, ``labels/<split>``)."""
    pairs: list[tuple[Path, Path]] = []
    for split in ("train", "val"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        if not img_dir.exists():
            continue
        for img in sorted(img_dir.rglob("*")):
            if img.suffix.lower() not in _IMAGE_EXTENSIONS:
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            if lbl.exists():
                pairs.append((img, lbl))
    return pairs


def split_dataset(dataset_dir: Path, output_dir: Path, val_ratio: float = 0.2, seed: int = 42) -> dict[str, int]:
    """Copy the pairs of ``dataset_dir`` into ``output_dir`` with a new split by session.

    Raises ``FileExistsError`` when ``output_dir`` exists and is not empty, ``ValueError``
    when the output is inside the source (or the same folder) or no pairs are found, and
    ``RuntimeError`` when the copied counts do not match. Returns the counts per split.
    """
    dataset_dir = Path(dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir == dataset_dir or dataset_dir in output_dir.parents or output_dir in dataset_dir.parents:
        raise ValueError(f"output {output_dir} must be separate from the dataset {dataset_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output {output_dir} exists and is not empty; choose a new folder")

    pairs = collect_pairs(dataset_dir)
    if not pairs:
        raise ValueError(f"no image/label pairs found in {dataset_dir}")
    names = [img.name for img, _ in pairs]
    if len(set(names)) != len(names):
        raise ValueError("the same image name occurs in more than one split; cannot merge them")
    logger.info("Collected %d pairs from %s", len(pairs), dataset_dir)

    sessions: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for pair in pairs:
        sessions[_session_key(pair[0].stem)].append(pair)
    session_keys = sorted(sessions)
    rng = random.Random(seed)
    rng.shuffle(session_keys)
    n_val = max(1, round(len(session_keys) * val_ratio))
    val_keys = set(session_keys[:n_val])

    for split in ("train", "val"):
        for sub in ("images", "labels"):
            (output_dir / sub / split).mkdir(parents=True, exist_ok=True)
    expected = {"train": 0, "val": 0}
    for key in session_keys:
        split = "val" if key in val_keys else "train"
        for img, lbl in sessions[key]:
            shutil.copy2(img, output_dir / "images" / split / img.name)
            shutil.copy2(lbl, output_dir / "labels" / split / lbl.name)
            expected[split] += 1

    for split, n in expected.items():
        n_img = sum(1 for p in (output_dir / "images" / split).iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS)
        n_lbl = sum(1 for p in (output_dir / "labels" / split).iterdir() if p.suffix == ".txt")
        if n_img != n or n_lbl != n:
            raise RuntimeError(f"{split}: expected {n} pairs, found {n_img} images and {n_lbl} labels")
    if sum(expected.values()) != len(pairs):
        raise RuntimeError(f"copied {sum(expected.values())} pairs of {len(pairs)}")
    expected["val_sessions"] = len(val_keys)
    return expected


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-split a YOLO dataset by game session into a new folder")
    parser.add_argument("--dataset", required=True, help="Source dataset (images/ and labels/); only read")
    parser.add_argument("--output", required=True, help="New folder for the split (must not exist or be empty)")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    counts = split_dataset(Path(args.dataset), Path(args.output), args.val_ratio, args.seed)
    print(f"Split into {args.output}: {counts['train']} train / {counts['val']} val "
          f"({counts['val_sessions']} val sessions); source unchanged")


if __name__ == "__main__":
    main()
