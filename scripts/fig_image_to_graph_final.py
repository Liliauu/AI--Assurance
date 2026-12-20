"""Thesis figure (Chapter 3, real data): image-to-graph construction for the
FINAL architecture (ResNet-50, 320x320 -> 10x10x2048, 100 nodes), matching
Figure~\\ref{fig:architecture} and \\S\\ref{sec:graph}/\\S\\ref{subsec:node-features}
of thesis/3.materials.tex.

The existing figures/image_to_graph.pdf is for the PRELIMINARY architecture
(ResNet-18, 7x7=49 nodes, \\S\\ref{subsec:legacy-mask-controls}) and should not
be reused for the final model's own diagram -- the grid size, node count and
backbone are all different. This script builds the real 10x10 graph instead,
reusing graph_builder.py's own edge-construction functions directly (not a
reimplementation):

  - CNNFeatureExtractor(backbone="resnet50", feature_stage="layer4") for the
    2048-D visual token per node (same class the final CNNViGHybrid uses,
    with build_backbone=False / an externally supplied feature map in
    production -- here used standalone, which is equivalent for a real
    forward pass through the same architecture)
  - build_grid_spatial_edges(grid_size=10, connectivity=8) -- spatial adjacency
  - build_cosine_knn_edges(k=4) -- directed visual-similarity edges, built
    from the visual tokens alone (unaffected by mask_mode, confirmed in
    thesis/3.materials.tex's Figure~\\ref{fig:image-to-graph} caption for the
    preliminary architecture; the same property holds here since edges are
    still built from t_i alone)

Pass --checkpoint to use the actual trained CNN anchor's backbone weights
(recommended -- matches what the reported model actually saw); omitted
defaults to ImageNet-pretrained weights, which still draws the correct grid
and edge topology but not the fine-tuned features.

CPU-only: one ResNet-50 forward pass per example image, a few seconds each,
safe on the Myriad login node (no job submission needed).

    python scripts/fig_image_to_graph_final.py \\
        --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input \\
        --image-id img_0034769 \\
        --checkpoint outputs/cnn_vig_hybrid/cnn_vig_prob_geom_quality_residual_seed42/best.pt \\
        --output outputs/thesis_figures/image_to_graph_final.pdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from graph_builder import CNNFeatureExtractor, build_cosine_knn_edges, build_grid_spatial_edges  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_image_path(image_dir: Path, image_id: str, exts: list[str]) -> Path:
    for ext in exts:
        p = image_dir / f"{image_id}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no image found for {image_id!r} under {image_dir} with {exts}")


# Both CNNViGHybrid and ResNet50Classifier (models/cnn_vig_hybrid.py,
# train_cnn_performance.py) build the backbone as
#   self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
#   self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1..layer4
# i.e. named attributes, not the numeric nn.Sequential indices
# CNNFeatureExtractor.features uses internally (list(net.children())[:-2] for
# resnet50 = index 0..7 = conv1,bn1,relu,maxpool,layer1,layer2,layer3,layer4).
# relu/maxpool (stem.2/stem.3) have no parameters, so only the four prefixes
# below ever need remapping.
STEM_LAYER_TO_SEQUENTIAL_INDEX = {"stem.0.": "0.", "stem.1.": "1.",
                                  "layer1.": "4.", "layer2.": "5.",
                                  "layer3.": "6.", "layer4.": "7."}


def load_backbone_state(checkpoint: str) -> dict | None:
    """Remap a real checkpoint's named backbone attributes onto
    CNNFeatureExtractor.features's numeric nn.Sequential keys (verified
    against both class definitions directly, not guessed) so a real
    checkpoint's fine-tuned weights can be loaded into the same standalone
    feature-extractor class this thesis's GraphBuilder wraps.
    """
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ck["model"]
    remapped = {}
    for k, v in state.items():
        for src_prefix, dst_prefix in STEM_LAYER_TO_SEQUENTIAL_INDEX.items():
            if k.startswith(src_prefix):
                remapped[dst_prefix + k[len(src_prefix):]] = v
                break
    if not remapped:
        print(f"  NOTE: found no stem./layer[1-4]. keys in {checkpoint}'s state_dict "
             f"(checked keys: {list(state)[:5]}...); using ImageNet-pretrained weights "
             f"instead (topology is identical, only the fine-tuned feature values differ).")
        return None
    return remapped


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--image-id", required=True)
    ap.add_argument("--image-extensions", default=".jpg,.jpeg,.png")
    ap.add_argument("--checkpoint", default=None,
                    help="a real best.pt to load backbone weights from; omit for "
                         "ImageNet-pretrained (topology-only) weights")
    ap.add_argument("--img-size", type=int, default=320)
    ap.add_argument("--grid-size", type=int, default=10)
    ap.add_argument("--knn-k", type=int, default=4)
    ap.add_argument("--connectivity", type=int, default=8)
    ap.add_argument("--knn-highlight-n", type=int, default=15,
                    help="draw the k outgoing KNN edges for only this many randomly chosen "
                         "query nodes (all edges are still computed over all 100 nodes -- "
                         "this only limits what is DRAWN, for legibility). Cosine-KNN "
                         "connects visually similar patches wherever they lie in the image, "
                         "so drawing all 100 nodes' edges at once produces mostly clutter, "
                         "not a wrong figure. Pass a number >= grid_size**2 to draw every edge.")
    ap.add_argument("--knn-seed", type=int, default=0)
    ap.add_argument("--output", required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    exts = [e if e.startswith(".") else f".{e}" for e in args.image_extensions.split(",")]
    img_path = resolve_image_path(Path(args.image_dir), args.image_id, exts)
    image = Image.open(img_path).convert("RGB")
    display_image = image.resize((args.img_size, args.img_size))

    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    x = tfm(image).unsqueeze(0)

    extractor = CNNFeatureExtractor(backbone="resnet50", pretrained=(args.checkpoint is None),
                                    freeze=True, feature_stage="layer4")
    if args.checkpoint:
        backbone_state = load_backbone_state(args.checkpoint)
        if backbone_state is not None:
            missing, unexpected = extractor.features.load_state_dict(backbone_state, strict=False)
            print(f"  loaded backbone weights from {args.checkpoint} "
                 f"(missing={len(missing)}, unexpected={len(unexpected)} keys)")
    extractor.eval()
    with torch.no_grad():
        feat = extractor(x)  # (1, 2048, G, G)

    actual_g = feat.shape[-1]
    if actual_g != args.grid_size:
        sys.exit(f"ERROR: backbone produced a {actual_g}x{actual_g} feature map at "
                 f"img_size={args.img_size}, not {args.grid_size}x{args.grid_size}. "
                 f"320/32=10 exactly; check --img-size.")
    G = args.grid_size
    tokens = feat[0].permute(1, 2, 0).reshape(G * G, -1)  # (100, 2048), row-major i = row*G+col

    spatial_edges = build_grid_spatial_edges(G, args.connectivity, tokens.device)
    knn_edges = build_cosine_knn_edges(tokens, k=args.knn_k)

    cell = args.img_size / G
    centers = np.array([((c + 0.5) * cell, (r + 0.5) * cell) for r in range(G) for c in range(G)])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, title in zip(axes, [f"(a) image + {G}x{G} node grid",
                               f"(b) 8-neighbour spatial edges (grey)",
                               f"(c) directed cosine-KNN edges, k={args.knn_k} (colour = query node)"]):
        ax.imshow(display_image)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=10)
        for r in range(G + 1):
            ax.axhline(r * cell, color="white", lw=0.4, alpha=0.6)
        for c in range(G + 1):
            ax.axvline(c * cell, color="white", lw=0.4, alpha=0.6)
        ax.scatter(centers[:, 0], centers[:, 1], s=6, c="yellow", zorder=3)

    se = spatial_edges.numpy()
    for j in range(se.shape[1]):
        i0, i1 = se[0, j], se[1, j]
        axes[1].plot([centers[i0, 0], centers[i1, 0]], [centers[i0, 1], centers[i1, 1]],
                    color="lightgray", lw=0.5, alpha=0.7, zorder=2)

    ke = knn_edges.numpy()
    cmap = plt.get_cmap("tab20")
    n_highlight = min(args.knn_highlight_n, G * G) if args.knn_highlight_n > 0 else G * G
    knn_rng = np.random.RandomState(args.knn_seed)
    highlighted_targets = set(knn_rng.choice(G * G, size=n_highlight, replace=False).tolist())
    for j in range(ke.shape[1]):
        src, tgt = ke[0, j], ke[1, j]  # src (neighbour) -> tgt (query)
        if int(tgt) not in highlighted_targets:
            continue
        axes[2].annotate("", xy=centers[tgt], xytext=centers[src],
                         arrowprops=dict(arrowstyle="->", color=cmap(tgt % 20), lw=0.9, alpha=0.8,
                                        shrinkA=2, shrinkB=2))
    axes[2].scatter(centers[list(highlighted_targets), 0], centers[list(highlighted_targets), 1],
                    s=22, facecolors="none", edgecolors="black", linewidths=0.8, zorder=4)
    axes[2].set_title(f"(c) directed cosine-KNN edges, k={args.knn_k}\n"
                      f"({n_highlight}/{G*G} query nodes shown, circled; colour = query node)",
                      fontsize=10)

    fig.suptitle(f"Image-to-graph construction, final architecture: ResNet-50/layer4 "
                f"-> {G}x{G}x2048, {G*G} nodes, k={args.knn_k} cosine-KNN "
                f"(image: {args.image_id})", fontsize=10)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    print(f"wrote {out_path}: {spatial_edges.shape[1]} spatial edges, "
         f"{knn_edges.shape[1]} cosine-KNN edges over {G*G} nodes")


if __name__ == "__main__":
    main()
