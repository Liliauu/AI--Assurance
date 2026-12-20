"""Thesis figure (Chapter 3, real data): what the residual mask branch
actually sees. Loads real images and their generated masks and renders, side
by side, the two residual-mask families graph_builder.py implements:

  coverage family (raw_residual/soft_residual):
      lesion c_i, boundary 4*c_i*(1-c_i), surrounding 1-c_i
      -- graph_builder.py::GraphBuilder._continuous_mask_features

  geometric [p, d, u] family (prob_geom_residual/prob_geom_quality_residual):
      p_i = AvgPool(P), d = signed distance to the mask boundary (normalised
      by the image diagonal, clipped to [-1, 1]), u = AvgPool(Bernoulli
      entropy of P) / log(2)
      -- graph_builder.py::GraphBuilder._geometric_mask_features /
         _signed_distance_normalized (the exact function cited in
         thesis/3.materials.tex's \\S\\ref{subsec:geometry-mask})

No --mask-prob-col is passed here, matching every checkpoint this thesis
actually reports on (Section~\\ref{subsec:res-*} / \\S\\ref{sec:res-prediction}):
P falls back to the binary mask, so u is ~0 everywhere by construction --
this is the real, documented behaviour (see graph_builder.py's own
"[graph] WARNING" message), not a rendering bug, and the figure caption says
so explicitly rather than hiding it.

CPU-only (no GPU, no CNN forward pass -- only mask arithmetic), safe on the
Myriad login node.

    python scripts/fig_mask_residual_channels.py \\
        --metadata-csv data/processed/isic2019/split_v6_fov/train.csv \\
        --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input \\
        --image-id-col image --mask-col mask_path \\
        --grid-size 10 --n 2 --seed 42 \\
        --output outputs/thesis_figures/mask_residual_channels.pdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from graph_builder import GraphBuilder  # noqa: E402


def load_binary_mask(mask_path: str, size: tuple[int, int]) -> np.ndarray:
    m = Image.open(mask_path).convert("L").resize(size, Image.NEAREST)
    return np.array(m) > 127


def bernoulli_entropy(p: np.ndarray) -> np.ndarray:
    """U(x) = -[p log2 p + (1-p) log2 (1-p)], with 0*log2(0) := 0 -- the exact
    formula quoted in GraphBuilder._geometric_mask_features's own docstring.
    """
    eps = 1e-12
    p = np.clip(p, 0.0, 1.0)
    term1 = np.where(p > eps, p * np.log2(np.clip(p, eps, 1.0)), 0.0)
    term2 = np.where((1 - p) > eps, (1 - p) * np.log2(np.clip(1 - p, eps, 1.0)), 0.0)
    return -(term1 + term2)


def pool_to_grid(full_res: np.ndarray, grid_size: int) -> np.ndarray:
    t = torch.from_numpy(full_res).float()[None, None]
    return F.adaptive_avg_pool2d(t, (grid_size, grid_size))[0, 0].numpy()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata-csv", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--image-id-col", default="image")
    ap.add_argument("--mask-col", default="mask_path")
    ap.add_argument("--grid-size", type=int, default=10,
                    help="10 for the final architecture (320x320/32); 7 reproduces the "
                         "preliminary architecture's grid instead.")
    ap.add_argument("--n", type=int, default=2, help="number of example images (rows)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-extensions", default=".jpg,.jpeg,.png")
    ap.add_argument("--output", required=True)
    return ap.parse_args()


def resolve_image_path(image_dir: Path, image_id: str, exts: list[str]) -> Path:
    for ext in exts:
        p = image_dir / f"{image_id}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no image found for {image_id!r} under {image_dir} with {exts}")


def main() -> None:
    args = parse_args()
    exts = [e if e.startswith(".") else f".{e}" for e in args.image_extensions.split(",")]
    frame = pd.read_csv(args.metadata_csv)
    if args.mask_col not in frame.columns:
        sys.exit(f"ERROR: --mask-col {args.mask_col!r} not found in {args.metadata_csv}. "
                 f"Columns present: {list(frame.columns)[:20]}...")
    frame = frame[frame[args.mask_col].notna()].reset_index(drop=True)
    if len(frame) == 0:
        sys.exit("ERROR: no rows with a non-null mask column value")
    rng = np.random.RandomState(args.seed)
    idx = rng.choice(len(frame), size=min(args.n, len(frame)), replace=False)

    image_dir = Path(args.image_dir)
    G = args.grid_size
    fig, axes = plt.subplots(len(idx), 6, figsize=(18, 3.1 * len(idx)))
    if len(idx) == 1:
        axes = axes[None, :]
    col_titles = ["image", "binary mask $M$",
                 "coverage $c_i$ (raw/soft\\_residual)",
                 "signed distance $d(x)$",
                 "pooled $d_i$ ($G{=}%d$)" % G,
                 "boundary uncertainty $U(x)$\n(binary fallback: $\\approx0$)"]

    for row, i in enumerate(idx):
        rec = frame.iloc[i]
        img_path = resolve_image_path(image_dir, str(rec[args.image_id_col]), exts)
        image = Image.open(img_path).convert("RGB")
        w, h = image.size
        binary = load_binary_mask(str(rec[args.mask_col]), (w, h))

        # --- coverage family (identical arithmetic to
        # GraphBuilder._continuous_mask_features, at full resolution here for
        # visualisation rather than the model's native GxG pooling only) ---
        coverage_full = binary.astype(np.float32)
        coverage_grid = pool_to_grid(coverage_full, G)

        # --- geometric [p, d, u] family ---
        diag = float(np.hypot(h, w))
        d_full = GraphBuilder._signed_distance_normalized(binary, diag)
        d_grid = pool_to_grid(d_full, G)
        u_full = bernoulli_entropy(binary.astype(np.float32))  # P is binary here -> U == 0 exactly

        # d is normalised by the full image diagonal (see
        # _signed_distance_normalized's own docstring), so its actual range
        # is usually much narrower than the [-1, 1] clip bound -- a fixed
        # vmin/vmax=[-1, 1] would under-use the colour scale for almost every
        # real mask. Auto-scale symmetrically per image instead, and use the
        # SAME limit for both the full-resolution and pooled panels so they
        # stay directly comparable to each other; the underlying values are
        # unchanged, only the display range is.
        d_limit = max(float(np.abs(d_full).max()), 1e-3)

        axes[row, 0].imshow(image)
        axes[row, 1].imshow(binary, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(coverage_grid, cmap="viridis", vmin=0, vmax=1)
        axes[row, 3].imshow(d_full, cmap="RdBu", vmin=-d_limit, vmax=d_limit)
        axes[row, 4].imshow(d_grid, cmap="RdBu", vmin=-d_limit, vmax=d_limit)
        im5 = axes[row, 5].imshow(u_full, cmap="magma", vmin=0, vmax=1)
        for c in range(6):
            axes[row, c].set_xticks([]); axes[row, c].set_yticks([])
            if row == 0:
                axes[row, c].set_title(col_titles[c], fontsize=9)
        axes[row, 0].set_ylabel(str(rec[args.image_id_col]), fontsize=8)
        # d's colour scale is auto-scaled per row (see above) -- print the
        # actual +/- bound each row's red/blue extremes correspond to,
        # otherwise "red" would mean a different distance in every row.
        axes[row, 3].set_xlabel(f"$\\pm${d_limit:.3f}", fontsize=8)
        axes[row, 4].set_xlabel(f"$\\pm${d_limit:.3f}", fontsize=8)

    fig.colorbar(im5, ax=axes[:, 5], shrink=0.7, label="bits")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    print(f"wrote {out_path} ({len(idx)} example row(s))")
    print("u is exactly 0 everywhere in this figure because no --mask-prob-col was used "
         "anywhere in this thesis's reported checkpoints -- P falls back to the binary "
         "mask, whose entropy is 0 by construction. This matches graph_builder.py's own "
         "documented behaviour; it is not something this script hides or works around.")


if __name__ == "__main__":
    main()
