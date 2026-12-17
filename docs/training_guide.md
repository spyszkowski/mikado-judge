# Training Guide — YOLO-OBB on Google Colab

## Prerequisites

- A Google account with Google Drive (15 GB free, or paid)
- A prepared dataset (see annotation and preparation workflow below)
- Access to [Google Colab](https://colab.research.google.com) (free T4 GPU)

---

## Full Workflow

```
Record videos → extract_frames.py → Annotate in CVAT → lines_to_obb.py
    → prepare_dataset.py → Upload to Drive → train.ipynb → Download best.pt
    → evaluate_sticks.py (confidence threshold) → fit_colours.py
    → run_inference.py / demo.py
```

The detector is trained with **one class** ("stick"): it only proposes where
sticks are. Geometry is measured from the pixels afterwards (refine) and the
colour is read from the painted tips (colour references fitted from the
labelled photos). The label files keep their colour class ids for that fit.

---

## Step 1: Collect Training Data

Record short videos (30–60 seconds each) of a Mikado stick pile from above.
Vary:
- Lighting conditions
- Camera angle (slightly)
- Number of sticks on the table
- Different stick configurations

Aim for at least **50 diverse images** to start. More is always better.

## Step 2: Extract Frames

```bash
python scripts/extract_frames.py \
    --input recordings/ \
    --output frames/ \
    --fps 1 \
    --ssim-threshold 0.98
```

This extracts ~1 frame per second, skipping near-duplicates.

## Step 3: Annotate in CVAT

See [annotation_guide.md](annotation_guide.md) for detailed instructions.

Export in **CVAT for images 1.1** format (keeps the polylines).

## Step 4: Convert Annotations

```bash
python scripts/lines_to_obb.py \
    --cvat-xml annotations.xml \
    --output labels/ \
    --classes configs/classes.yaml
```

## Step 5: Prepare Dataset

```bash
python scripts/prepare_dataset.py \
    --frames frames/ \
    --labels labels/ \
    --output datasets/mikado/ \
    --val-ratio 0.2
```

## Step 6: Upload to Google Drive

Upload the entire `datasets/mikado/` directory to your Google Drive:

```
MyDrive/
└── mikado-judge/
    ├── datasets/
    │   └── mikado/
    │       ├── images/
    │       │   ├── train/
    │       │   └── val/
    │       └── labels/
    │           ├── train/
    │           └── val/
    └── weights/    ← trained weights saved here
```

## Step 7: Train on Colab

1. Open `notebooks/train.ipynb` in Google Colab.
2. Set **Runtime → Change runtime type → T4 GPU**.
3. Update `DRIVE_ROOT` and the paths in the config cell.
4. Run all cells in order.

The notebook trains on the full photos at `imgsz=1280` with `single_cls=True`.
Optional synthetic images (`SYNTHETIC_COUNT`) are rendered with mikado-blender at
its default resolution (1280x960, seconds per image) and copied into the train split.

### Training settings

| Parameter  | Value  | Reason |
|------------|--------|--------|
| model      | `yolo26s-obb.pt` | measured best on the val photos; see the note in the notebook |
| `single_cls` | True | colour is read from the tips, not by the detector |
| `imgsz`    | 1280   | full frame; a stick is ~490 px long at this size |
| `batch`    | 4      | fits a T4 at 1280 |
| `epochs` / `patience` | 300 / 80 | 120 epochs was clearly worse than 300 |
| `degrees`, `flipud`, `fliplr` | 180, 0.5, 0.5 | sticks have no preferred orientation |
| `mosaic` / `close_mosaic` | 0.5 / 20 | more configurations per image; clean last epochs |
| `scale`, `translate` | 0.3, 0.1 | moderate, sticks stay visible |
| `hsv_h/s/v` | 0.015 / 0.5 / 0.3 | lighting variation |
| optimizer, loss weights | library defaults | |

## Step 8: Evaluate, choose the threshold, fit colours

The notebook then runs `model.val` and the stick-level evaluation on the val
photos — the number that matters (sticks found, false sticks, end-point error
in mm):

```bash
python scripts/evaluate_sticks.py --model weights/best.pt \
    --images datasets/mikado/images/val --labels datasets/mikado/labels/val \
    --conf 0.15 0.2 0.25 0.3 0.35
```

The right confidence threshold depends on the weights. Take the value with the
best "after refine + colour" row (many sticks found, few false sticks and
duplicates) and copy it into `detection.confidence_threshold` in
`configs/judge.yaml`.

Fit the colour references on the train photos (needs the colour labels):

```bash
python scripts/fit_colours.py \
    --images datasets/mikado/images/train --labels datasets/mikado/labels/train \
    --output configs/colours.yaml
```

Weights are saved to Drive as `weights/<RUN_NAME>_<timestamp>_best.pt`. Download
them and place locally at `weights/best.pt` (path excluded from git).

## Step 9: Run Inference

```bash
python scripts/run_inference.py \
    --model weights/best.pt \
    --input frames/test/ \
    --show
```

## Step 10: Iterate

Check the validation visualisations and annotation guide to identify:
- Missed sticks (add more training examples at that camera angle)
- Wrong colours (refit `configs/colours.yaml`; it belongs to one stick set and camera)
- Sticks that refine drops or shortens (check `evaluate_sticks.py` end-point errors)

Use `semi_auto_label.py` to accelerate the next annotation round:

```bash
python scripts/semi_auto_label.py \
    --model weights/best.pt \
    --input frames/new_unlabelled/ \
    --output labels/pre_annotated/
```

---

## Troubleshooting

### "CUDA out of memory"
Reduce `batch` to 2.

### Many false or missed sticks after refine
Re-run the `evaluate_sticks.py --conf` sweep: the threshold must match the weights.

### Alignment failures at inference
The homography requires texture in the background (table surface).
If the table is plain white/black, add a patterned cloth underneath.

### Judge gives many false faults
The judge (`mikado.turn.judge_stills`) does not use the detector; its thresholds
(`movement.min_displacement_mm`, `movement.min_significance`) come from the null check
of `scripts/judge_video.py --null-check` on recordings of the camera in use. Re-run it
for a new camera, and `scripts/evaluate_judge.py` on labelled before/after stills.
