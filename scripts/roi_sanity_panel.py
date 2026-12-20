"""Visual sanity panel for --mask-mode prob_geom_quality_roi_dual: samples N
rows with a resolvable, non-degenerate lesion mask from a real train.csv and
saves a grid of (full image with the ROI box drawn on it) next to (the actual
cropped-and-resized ROI tensor the model would see), so a human can eyeball
whether the mask-guided crop is doing something sane before spending any GPU
time on it.

CPU-only, no torch/model needed -- safe to run on the Myriad LOGIN node:

    python scripts/roi_sanity_panel.py \\
        --metadata-csv data/processed/isic2019/split_v6_fov/train.csv \\
        --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input \\
        --image-id-col image --mask-col mask_path \\
        --roi-scale 1.25 --img-size 320 --n 16 --seed 42 \\
        --output outputs/roi_sanity/seed42_roi_examples.png

Uses the exact same lesion_roi_box/roi_image_to_tensor functions data_loader.py's
SkinLesionDataset calls at training time -- not a reimplementation -- so what
this script draws is provably what the model actually receives.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_loader import lesion_roi_box, roi_image_to_tensor  # noqa: E402


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Inverse of roi_image_to_tensor's ImageNet normalize, for display only."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    arr = (t * std + mean).clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr)


def resolve_mask_path(row: pd.Series, mask_col: str, mask_dir: str | None) -> str | None:
    value = row.get(mask_col)
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return None
    p = Path(str(value))
    if p.is_absolute() and p.exists():
        return str(p)
    if mask_dir is not None:
        candidate = Path(mask_dir) / p.name
        if candidate.exists():
            return str(candidate)
    return str(p) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--image-id-col", default="image")
    ap.add_argument("--mask-col", default="mask_path")
    ap.add_argument("--mask-dir", default=None)
    ap.add_argument("--roi-scale", type=float, default=1.25)
    ap.add_argument("--img-size", type=int, default=320)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    frame = pd.read_csv(args.metadata_csv)
    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(frame))

    panels = []
    for idx in order:
        if len(panels) >= args.n:
            break
        row = frame.iloc[idx]
        image_id = str(row[args.image_id_col])
        mask_path = resolve_mask_path(row, args.mask_col, args.mask_dir)
        if mask_path is None:
            continue
        image_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            candidate = Path(args.image_dir) / f"{image_id}{ext}"
            if candidate.exists():
                image_path = candidate
                break
        if image_path is None:
            continue
        try:
            image = Image.open(image_path).convert("RGB")
            mask = Image.open(mask_path).convert("L")
        except (FileNotFoundError, OSError):
            continue
        mask_array = np.asarray(mask) > 127
        if mask_array.shape != (image.height, image.width):
            continue
        box = lesion_roi_box(mask_array, args.roi_scale, image.width, image.height)
        if box is None:
            continue

        roi_tensor = roi_image_to_tensor(image.crop(box), args.img_size)
        roi_view = tensor_to_pil(roi_tensor)

        thumb = image.copy()
        thumb.thumbnail((args.img_size, args.img_size))
        scale_x, scale_y = thumb.width / image.width, thumb.height / image.height
        draw_box = [box[0] * scale_x, box[1] * scale_y, box[2] * scale_x, box[3] * scale_y]
        annotated = thumb.convert("RGB")
        ImageDraw.Draw(annotated).rectangle(draw_box, outline=(255, 0, 0), width=3)

        panels.append((image_id, annotated, roi_view))
        print(f"  [{len(panels):2d}/{args.n}] {image_id}: bbox={box}  "
             f"orig_size={image.size}", flush=True)

    if not panels:
        sys.exit("ERROR: no row produced a usable (image, mask, box) triple -- "
                 "check --image-dir / --mask-col / --mask-dir.")

    cell_w, cell_h = args.img_size, args.img_size
    cols = 4
    rows = (len(panels) + cols - 1) // cols
    pad = 8
    label_h = 18
    canvas = Image.new("RGB", (cols * (2 * cell_w + pad) + pad,
                               rows * (cell_h + label_h + pad) + pad), (255, 255, 255))
    from PIL import ImageFont
    try:
        font = ImageFont.load_default()
    except Exception:  # pragma: no cover - font loading is best-effort
        font = None
    draw = ImageDraw.Draw(canvas)
    for i, (image_id, annotated, roi_view) in enumerate(panels):
        r, c = divmod(i, cols)
        x = pad + c * (2 * cell_w + pad)
        y = pad + r * (cell_h + label_h + pad)
        left = annotated.resize((cell_w, cell_h))
        right = roi_view.resize((cell_w, cell_h))
        canvas.paste(left, (x, y + label_h))
        canvas.paste(right, (x + cell_w, y + label_h))
        draw.text((x, y), f"{image_id}  (full w/ box | ROI crop)", fill=(0, 0, 0), font=font)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"\nwrote {len(panels)}-example sanity panel to {out_path}")


if __name__ == "__main__":
    main()
