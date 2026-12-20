"""
Figure 3.1 -- the mask pipeline, one image per stage.

Two rows: an image whose mask passes quality control, and one whose mask fails.
Showing both matters more than showing the stages, because the stages look
identical in the abstract and the difference only appears in what they produce.

Every panel is the real intermediate: the functions called here are the ones
build_lesion_masks.py calls, in the same order and with the same configuration.

Runs on the cluster; reads original images.

    python tools/figs/fig_mask_pipeline.py \
        --manifest data/processed/isic2019/fov_run/mask_manifest_fov.csv \
        --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input \
        --out thesis/figures/mask_pipeline_filmstrip.pdf
"""
from __future__ import annotations

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.getcwd())

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from _style import apply_style, MUTED, INK
from preprocess import (PreprocessConfig, remove_hair_dullrazor,
                        remove_highlight_artifacts, detect_field_of_view,
                        otsu_threshold_mask, chan_vese_refine,
                        peri_lesional_skin_region, _resolve_single_image_path)

RING_WIDTH, RING_MARGIN = 40, 15
NAVY, TEAL = "#332288", "#44AA99"
STAGES = ["(a) raw image", "(b) hair removal", "(c) highlight suppression",
          "(d) field of view", "(e) Otsu threshold", "(f) Chan--Vese $+$ ring"]


def edge(b: np.ndarray, w: int = 3) -> np.ndarray:
    b = b.astype(bool); inner = b.copy()
    for _ in range(w):
        inner = (inner & np.roll(inner, 1, 0) & np.roll(inner, -1, 0)
                       & np.roll(inner, 1, 1) & np.roll(inner, -1, 1))
    return b & ~inner


def stages_for(img: Image.Image, cfg: PreprocessConfig):
    """Reproduce preprocess_image_with_field stage by stage, keeping each."""
    hair = remove_hair_dullrazor(img, cfg.hair_kernel, cfg.hair_threshold)
    clean = remove_highlight_artifacts(hair, cfg.highlight_threshold)
    field = (detect_field_of_view(clean, cfg.vignette_dark_threshold,
                                  cfg.vignette_erode_frac, cfg.vignette_min_field_frac)
             if cfg.exclude_vignette else None)
    otsu = otsu_threshold_mask(clean, field)
    refined = chan_vese_refine(clean, otsu, cfg.chan_vese_iterations)
    if field is not None:
        refined = refined & field
    ring = peri_lesional_skin_region(refined, RING_WIDTH, RING_MARGIN, field)
    return hair, clean, field, otsu, refined, ring


def draw_row(axes, img, cfg, row_label):
    hair, clean, field, otsu, refined, ring = stages_for(img, cfg)
    base = np.asarray(img.convert("RGB")).astype(float) / 255.0

    def show(ax, arr, title):
        ax.imshow(np.clip(arr, 0, 1)); ax.set_axis_off()
        if title: ax.set_title(title, fontsize=7.2, color=INK, pad=3)

    show(axes[0], base, None)
    show(axes[1], np.asarray(hair.convert("RGB")).astype(float) / 255.0, None)
    show(axes[2], np.asarray(clean.convert("RGB")).astype(float) / 255.0, None)

    # (d) the excluded vignette dimmed, so the retained field is what stands out
    fov = np.asarray(clean.convert("RGB")).astype(float) / 255.0
    if field is not None:
        fov[~field.astype(bool)] *= 0.28
    show(axes[3], fov, None)

    # (e) Otsu candidate as a filled overlay: at this stage it is a region, not a contour
    ot = np.asarray(clean.convert("RGB")).astype(float) / 255.0
    m = otsu.astype(bool)
    ot[m] = 0.45 * ot[m] + 0.55 * np.array([0.20, 0.13, 0.53])
    show(axes[4], ot, None)

    # (f) final mask outlined, ITA ring shaded
    fin = base.copy()
    r = ring.astype(bool)
    fin[r] = 0.55 * fin[r] + 0.45 * np.array([0.27, 0.67, 0.60])
    for c, v in enumerate((0.20, 0.13, 0.53)):
        fin[..., c][edge(refined)] = v
    show(axes[5], fin, None)

    axes[0].text(-0.09, 0.5, row_label, transform=axes[0].transAxes, rotation=90,
                 ha="center", va="center", fontsize=8, color=INK)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", default="thesis/figures/mask_pipeline_filmstrip.pdf")
    ap.add_argument("--pass-id", default=None, help="override the automatic choice")
    ap.add_argument("--fail-id", default=None)
    args = ap.parse_args()

    frame = pd.read_csv(args.manifest)
    frame["mask_available"] = frame["mask_available"].astype(bool)

    def median_of(passed: bool) -> str:
        sub = frame[frame.mask_available == passed].dropna(subset=["mask_quality"])
        # Prefer a mid-sized lesion so the stages are legible at this scale.
        if passed:
            sized = sub[sub.area_ratio.between(0.10, 0.30)]
            sub = sized if len(sized) else sub
        return str(sub.iloc[(sub.mask_quality - sub.mask_quality.median())
                            .abs().argsort().iloc[0]].image_id)

    pass_id = args.pass_id or median_of(True)
    fail_id = args.fail_id or median_of(False)
    cfg = PreprocessConfig()

    apply_style()
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.75),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.10})
    for j, t in enumerate(STAGES):
        axes[0, j].set_title(t, fontsize=7.2, color=INK, pad=4)

    for i, (iid, lab) in enumerate(((pass_id, "passes QC"), (fail_id, "fails QC"))):
        img = Image.open(_resolve_single_image_path(iid, Path(args.image_dir))).convert("RGB")
        draw_row(axes[i], img, cfg, lab)

    fig.text(0.5, -0.02,
             "(d) dims the region excluded as vignette; (e) fills the Otsu candidate; "
             "(f) outlines the final mask and shades the ITA ring.",
             ha="center", fontsize=6.8, color=MUTED)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.03)
    print(f"wrote {args.out}\n  passes: {pass_id}\n  fails:  {fail_id}")


if __name__ == "__main__":
    main()
