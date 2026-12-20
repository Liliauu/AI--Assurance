"""
Figure 3.2 -- one image through the whole construction, on real data.

Six panels, left to right and top to bottom: the dermoscopy image; the
automatically generated mask; the coverage map obtained by pooling that mask to
the node grid; the region label each node receives from its coverage; the
spatial edges; and the cosine-KNN edges added on top.

Nothing here is drawn decoratively. The mask comes from preprocess.py, the
coverage from the same average-pooling the model uses, the region labels from
the thresholds in Equation 3.x, and both edge families from
graph_builder.build_grid_spatial_edges and build_cosine_knn_edges applied to the
actual ResNet-18 tokens for this image. A figure that illustrated the pipeline
with invented edges would be showing the reader something the model does not do.

Runs on the cluster; needs the original image and torch.

    python tools/figs/fig_image_to_graph.py \
        --image-id ISIC_0000123 \
        --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input \
        --out thesis/figures/image_to_graph.pdf
"""
from __future__ import annotations

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.getcwd())

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from _style import apply_style, MUTED, INK
from preprocess import PreprocessConfig, preprocess_image_with_field, _resolve_single_image_path
from graph_builder import (GraphBuildConfig, GraphBuilder,
                           build_grid_spatial_edges, build_cosine_knn_edges)

G = 7
CORE_T, SURR_T = 0.67, 0.05
CORE, BOUND, SURR = "#332288", "#997700", "#44AA99"
REGION_COLOR = [CORE, BOUND, SURR]
REGION_NAME = ["core", "boundary", "surrounding"]


def outline(b: np.ndarray, width: int = 3) -> np.ndarray:
    b = b.astype(bool); inner = b.copy()
    for _ in range(width):
        inner = (inner & np.roll(inner, 1, 0) & np.roll(inner, -1, 0)
                       & np.roll(inner, 1, 1) & np.roll(inner, -1, 1))
    return b & ~inner


def grid_lines(ax, n=G, color="white", lw=0.7, alpha=0.85):
    for k in range(1, n):
        ax.axhline(k / n, color=color, lw=lw, alpha=alpha, zorder=4)
        ax.axvline(k / n, color=color, lw=lw, alpha=alpha, zorder=4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image-id", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", default="thesis/figures/image_to_graph.pdf")
    ap.add_argument("--knn-k", type=int, default=4)
    args = ap.parse_args()

    from pathlib import Path
    path = _resolve_single_image_path(str(args.image_id), Path(args.image_dir))
    img = Image.open(path).convert("RGB")

    # ---- mask, from the real pipeline ----
    _, mask, _, _ = preprocess_image_with_field(img, PreprocessConfig())
    rgb = np.asarray(img.resize((224, 224), Image.BILINEAR)).astype(float) / 255.0
    m224 = np.asarray(Image.fromarray((mask * 255).astype(np.uint8))
                      .resize((224, 224), Image.NEAREST)) > 127

    # ---- coverage, by the same pooling the model uses ----
    cov = F.adaptive_avg_pool2d(torch.tensor(m224, dtype=torch.float32)[None, None],
                                (G, G))[0, 0].numpy()
    region = np.where(cov >= CORE_T, 0, np.where(cov <= SURR_T, 2, 1))

    # ---- edges, from the real graph builder on this image's own tokens ----
    gb = GraphBuilder(GraphBuildConfig(clinical_dim=0, grid_size=G, knn_k=args.knn_k,
                                       visual_token_mode="auto",
                                       knn_direction="neighbour_to_query",
                                       knn_feature_source="visual", mask_mode="none"))
    gb.eval()
    with torch.no_grad():
        x = torch.tensor(rgb.transpose(2, 0, 1), dtype=torch.float32)[None]
        x = (x - gb.image_mean) / gb.image_std
        tokens = gb.extract_feature_map(x).flatten(2).transpose(1, 2)[0]
    spatial = build_grid_spatial_edges(G, 8, torch.device("cpu")).numpy()
    knn = build_cosine_knn_edges(tokens, args.knn_k).numpy()

    xs = (np.arange(G) + 0.5) / G
    pos = np.array([[xs[c], 1 - xs[r]] for r in range(G) for c in range(G)])

    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0),
                             gridspec_kw={"wspace": 0.06, "hspace": 0.20})
    for ax in axes.ravel():
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_axis_off()

    def show(ax, arr):
        ax.imshow(arr, extent=(0, 1, 0, 1), zorder=1)

    # (a) image
    show(axes[0, 0], rgb)
    axes[0, 0].set_title("(a) dermoscopy image", fontsize=8, color=INK, pad=4)

    # (b) mask
    over = rgb.copy()
    for c, v in enumerate((0.20, 0.13, 0.53)):
        over[..., c][outline(m224)] = v
    show(axes[0, 1], np.clip(over, 0, 1))
    axes[0, 1].set_title("(b) generated lesion mask", fontsize=8, color=INK, pad=4)

    # (c) coverage
    show(axes[0, 2], rgb * 0.35 + 0.65)
    axes[0, 2].imshow(cov, extent=(0, 1, 0, 1), cmap="Purples", vmin=0, vmax=1,
                      alpha=0.85, zorder=2, interpolation="nearest")
    grid_lines(axes[0, 2])
    for i in range(G):
        for j in range(G):
            v = cov[i, j]
            if v > 0.02:
                axes[0, 2].text(xs[j], 1 - xs[i], f"{v:.1f}".lstrip("0"),
                                ha="center", va="center", fontsize=5.2, zorder=5,
                                color="white" if v > 0.55 else INK)
    axes[0, 2].set_title("(c) coverage $c_i$ after pooling", fontsize=8, color=INK, pad=4)

    # (d) region labels
    show(axes[1, 0], rgb * 0.30 + 0.70)
    for i in range(G):
        for j in range(G):
            axes[1, 0].add_patch(Rectangle((j / G, 1 - (i + 1) / G), 1 / G, 1 / G,
                                           facecolor=REGION_COLOR[region[i, j]],
                                           alpha=0.72, edgecolor="white", lw=0.7, zorder=3))
    axes[1, 0].set_title("(d) region label per node", fontsize=8, color=INK, pad=4)

    # (e) spatial edges
    show(axes[1, 1], rgb * 0.22 + 0.78)
    for s_, t_ in zip(*spatial):
        if s_ < t_:
            axes[1, 1].plot(*zip(pos[s_], pos[t_]), color=MUTED, lw=0.5, alpha=0.8, zorder=3)
    axes[1, 1].scatter(pos[:, 0], pos[:, 1], s=11,
                       c=[REGION_COLOR[r] for r in region.ravel()],
                       zorder=4, edgecolors="white", linewidths=0.4)
    axes[1, 1].set_title("(e) spatial edges (8-connectivity)", fontsize=8, color=INK, pad=4)

    # (f) + KNN
    show(axes[1, 2], rgb * 0.22 + 0.78)
    for s_, t_ in zip(*spatial):
        if s_ < t_:
            axes[1, 2].plot(*zip(pos[s_], pos[t_]), color="#c9c9c9", lw=0.45, zorder=2)
    for s_, t_ in zip(*knn):
        axes[1, 2].annotate("", xy=pos[t_], xytext=pos[s_], zorder=3,
                            arrowprops=dict(arrowstyle="-|>", color="#882255",
                                            lw=0.5, alpha=0.55,
                                            shrinkA=1.5, shrinkB=1.5,
                                            mutation_scale=5))
    axes[1, 2].scatter(pos[:, 0], pos[:, 1], s=11,
                       c=[REGION_COLOR[r] for r in region.ravel()],
                       zorder=4, edgecolors="white", linewidths=0.4)
    axes[1, 2].set_title(f"(f) $+$ cosine-KNN edges, $k={args.knn_k}$",
                         fontsize=8, color=INK, pad=4)

    # One legend for the whole figure, below the panels, so it cannot collide
    # with a panel's own contents.
    handles = [plt.Line2D([], [], marker="s", ls="", ms=6, color=c) for c in REGION_COLOR]
    fig.legend(handles, REGION_NAME, loc="lower center", bbox_to_anchor=(0.5, 0.075),
               ncol=3, fontsize=7.5, handletextpad=0.35, columnspacing=1.6,
               frameon=False)
    fig.text(0.5, 0.012,
             "KNN edges point neighbour $\\rightarrow$ query: the arrowhead marks the node that "
             "selected the other. Both edge\nfamilies are computed from the visual tokens alone, "
             "so changing the mask mode does not change them.",
             ha="center", fontsize=6.8, color=MUTED, linespacing=1.55)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.03)
    print(f"wrote {args.out}")
    n_core = int((region == 0).sum()); n_b = int((region == 1).sum())
    print(f"  {args.image_id}: {n_core} core, {n_b} boundary, {49 - n_core - n_b} surrounding nodes")


if __name__ == "__main__":
    main()
