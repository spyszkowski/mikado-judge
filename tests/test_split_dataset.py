"""scripts/split_dataset.py writes a new split into a separate folder and never deletes data."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.split_dataset import split_dataset


def _make_dataset(root: Path) -> dict[str, bytes]:
    """Two splits, three sessions; returns relative path -> content of every file."""
    files: dict[str, bytes] = {}
    for split, stems in (("train", ["gameA_f001", "gameA_f002", "gameB_f001"]), ("val", ["gameC_f007"])):
        for stem in stems:
            img = root / "images" / split / f"{stem}.jpg"
            lbl = root / "labels" / split / f"{stem}.txt"
            img.parent.mkdir(parents=True, exist_ok=True)
            lbl.parent.mkdir(parents=True, exist_ok=True)
            img.write_bytes(f"image {stem}".encode())
            lbl.write_text(f"0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8  # {stem}\n")
            for p in (img, lbl):
                files[str(p.relative_to(root))] = p.read_bytes()
    return files


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_split_copies_into_a_new_folder_and_leaves_the_source_untouched(tmp_path: Path) -> None:
    src = tmp_path / "dataset"
    original = _make_dataset(src)
    out = tmp_path / "resplit"
    counts = split_dataset(src, out, val_ratio=0.34, seed=1)
    assert counts["train"] + counts["val"] == 4 and counts["val"] >= 1
    assert _snapshot(src) == original                         # nothing removed or changed in the source
    copied = _snapshot(out)
    assert len(copied) == 8
    by_name = {Path(k).name: v for k, v in copied.items()}
    for rel, content in original.items():                     # contents survive the copy
        assert by_name[Path(rel).name] == content
    # one session never ends up in both splits
    val = {Path(k).stem.rsplit("_f", 1)[0] for k in copied if k.startswith("images/val")}
    train = {Path(k).stem.rsplit("_f", 1)[0] for k in copied if k.startswith("images/train")}
    assert not val & train


def test_a_second_run_into_the_same_output_is_refused(tmp_path: Path) -> None:
    src = tmp_path / "dataset"
    original = _make_dataset(src)
    out = tmp_path / "resplit"
    split_dataset(src, out)
    before = _snapshot(out)
    with pytest.raises(FileExistsError):
        split_dataset(src, out, seed=7)
    assert _snapshot(out) == before and _snapshot(src) == original


def test_the_output_cannot_be_the_source(tmp_path: Path) -> None:
    src = tmp_path / "dataset"
    original = _make_dataset(src)
    with pytest.raises((ValueError, FileExistsError)):
        split_dataset(src, src)
    with pytest.raises(ValueError):
        split_dataset(src, src / "inside")
    assert _snapshot(src) == original


def test_an_empty_output_folder_is_accepted(tmp_path: Path) -> None:
    src = tmp_path / "dataset"
    _make_dataset(src)
    out = tmp_path / "empty"
    out.mkdir()
    assert split_dataset(src, out)["train"] >= 1
