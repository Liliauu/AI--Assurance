"""
Figure 4.5 -- what a passing and a failing mask actually look like.

The QC table says admission differs by inferred tone group; this says what is
being admitted and rejected. Four examples are shown: a pass and a fail from a
lighter-toned group, and a pass and a fail from a darker one, chosen at the
median quality score within each cell so that neither the best nor the worst
case is presented as typical.

Each panel overlays the generated mask boundary and the peri-lesional ring from
which ITA is inferred, because the coupling between the two is the point: when
the mask fails the ring is measured somewhere it should not be, which is the
mechanism Section 5.1 examines.

Must run on the cluster; it reads the original images.

    python tools/figs/fig_mask_examples.py \
        --manifest data/processed/isic2019/fov_run/mask_manifest_fov.csv \
        --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input \
        --out thesis/figures/mask_qc_comparison.pdf
"""
from __future__ import annotations

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

from _style import apply_style, MUTED, INK
from preprocess import (PreprocessConfig, preprocess_image_with_field,
                        peri_lesional_skin_region, _resolve_single_image_path)

RING_WIDTH, RING_BORDER_MARGIN = 40, 15
LIGHT_GROUPS = ("very_light", "light")
DARK_GROUPS = ("brown", "dark")
NAVY, WINE = "#332288", "#882255"


def outline(binary: np.ndarray, width: int = 3) -> np.ndarray:
    """Boundary band of a binary region, thick enough to survive being printed
    at a quarter of page width."""
    b = binary.astype(bool)
    inner = b.copy()
    for _ in range(width):
        inner = (inner
                 & np.roll(inner, 1, 0) & np.roll(inner, -1, 0)
                 & np.roll(inner, 1, 1) & np.roll(inner, -1, 1))
    return b & ~inner


def pick(frame: pd.DataFrame, groups, passed: bool) -> pd.Series | None:
    """The median-quality row of a cell, so the panel is representative rather
    than the most flattering or the most damning example available."""
    sub = frame[frame.qc_skin_tone.isin(groups) & (frame.mask_available == passed)]
    sub = sub.dropna(subset=["mask_quality"])
    if sub.empty:
        return None
    return sub.iloc[(sub.mask_quality - sub.mask_quality.median()).abs().argsort().iloc[0]]


def panel(ax, row, image_dir, title, cfg):
    from pathlib import Path as _P
    try:
        path = _resolve_single_image_path(str(row.image_id), _P(image_dir))
    except Exception:
        path = None
    if path is None or not _P(path).exists():
        ax.text(0.5, 0.5, f"image not found\n{row.image_id}", ha="center", va="center",
                fontsize=7, color=MUTED, transform=ax.transAxes)
        ax.set_axis_off()
        return
    img = Image.open(path).convert("RGB")
    _, mask, _, field = preprocess_image_with_field(img, cfg)
    # Ring geometry matches build_lesion_masks.py's defaults (40 px wide,
    # 15 px border margin), which are the values the manifest was built with.
    ring = peri_lesional_skin_region(mask, RING_WIDTH, RING_BORDER_MARGIN, field)

    rgb = np.asarray(img.resize(mask.shape[::-1], Image.BILINEAR)).astype(float) / 255.0
    over = rgb.copy()
    # The ring is filled at low alpha and the mask outlined, so the two are
    # distinguishable without relying on colour alone in a monochrome print.
    ring_px = ring.astype(bool)
    over[ring_px] = 0.55 * over[ring_px] + 0.45 * np.array([0.53, 0.67, 0.60])
    for c, v in enumerate((0.20, 0.13, 0.53)):
        over[..., c][outline(mask)] = v

    ax.imshow(np.clip(over, 0, 1))
    ax.set_axis_off()
    ax.set_title(title, fontsize=7.5, color=INK, pad=3)
    # Two short lines rather than one long one: at four panels across a text
    # width the single-line version collides with its neighbours.
    ax.text(0.5, -0.03, f"$q$ = {row.mask_quality:.2f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.8, color=INK)
    ax.text(0.5, -0.115,
            f"area {row.area_ratio:.2f} / border {row.border_touch_ratio:.2f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.2, color=MUTED)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", default="thesis/figures/mask_qc_comparison.pdf")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    frame = pd.read_csv(args.manifest)
    frame["mask_available"] = frame["mask_available"].astype(bool)
    cfg = PreprocessConfig()

    cells = [
        (LIGHT_GROUPS, True,  "lighter group, passes QC"),
        (LIGHT_GROUPS, False, "lighter group, fails QC"),
        (DARK_GROUPS,  True,  "darker group, passes QC"),
        (DARK_GROUPS,  False, "darker group, fails QC"),
    ]
    apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.35))
    for ax, (groups, passed, title) in zip(axes, cells):
        row = pick(frame, groups, passed)
        if row is None:
            ax.text(0.5, 0.5, "no example", ha="center", va="center",
                    fontsize=7, color=MUTED, transform=ax.transAxes)
            ax.set_axis_off()
            continue
        panel(ax, row, args.image_dir, title, cfg)

    fig.subplots_adjust(wspace=0.06)
    fig.text(0.5, -0.10,
             "mask boundary outlined in indigo; peri-lesional ITA ring shaded",
             ha="center", fontsize=7, color=MUTED)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.03)
    print(f"wrote {args.out}")
    for groups, passed, title in cells:
        r = pick(frame, groups, passed)
        if r is not None:
            print(f"  {title:<28} {r.image_id}  q={r.mask_quality:.3f}  "
                  f"tone={r.qc_skin_tone}")


if __name__ == "__main__":
    main()
