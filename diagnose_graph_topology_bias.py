"""
Diagnose whether the graph's own *topology* -- the KNN edges built in
graph_builder.py from generic CNN-feature cosine similarity -- is itself
correlated with skin tone, independently of the mask_mode ablation.

The mask_mode experiments (train_prune.py --mask-mode none/hard_qc/raw/soft)
test one path by which bias could enter the graph representation: whether
mask-derived *node features* differ by skin tone. This script tests the other,
parallel path that has not been examined so far: whether the *edges*
themselves -- which node connects to which -- already encode a skin-tone
correlated structure, before any mask information is even introduced.

To isolate this cleanly, the graph here is built with mask_mode="none" (no
region-type features at all, so node features are pure CNN + position +
clinical signal -- exactly what a mask-agnostic model would see). The lesion
mask is then used *only* as an analysis label -- never fed to the model -- to
tag each node as core / boundary / surrounding, purely so this script can ask
whether lesion nodes end up cleanly separated from skin nodes in that graph,
or already blended together. If mean KNN similarity, hub concentration, or
core-node self-connectivity systematically differ by skin tone, that is
evidence the topology itself is a bias-propagation channel, distinct from and
prior to anything the mask_mode mechanism can fix.

Computes three metrics per image, using only KNN edges (edge_type == 1),
never spatial edges (those are purely positional and not content-based):

1. mean_knn_similarity -- average cosine similarity of connected node pairs.
   A proxy for how visually homogeneous the image's node-feature space is.
2. neighbour_selection_gini -- Gini coefficient of how often each node is
   selected as another node's neighbour (0 = every node is chosen equally
   often, 1 = a single hub absorbs all selections). High concentration means a
   few patches dominate the graph's connectivity. Formerly reported as
   "indegree_gini"; the values are identical, but in-degree is the wrong name
   for it now that edges point neighbour -> query, under which in-degree is
   uniformly k by construction.
3. core_self_connectivity -- of a lesion ("core") node's KNN edges, the
   fraction that connect to another core node rather than to a
   boundary/surrounding node. Only computed for mask_available=True samples,
   since it needs a real lesion region to label. Low values mean the lesion
   is not cleanly separated from surrounding skin in the graph's own
   connectivity -- not just in the raw mask.

Requires only a frozen pretrained CNN backbone (graph_builder.py's default),
not a trained ViG checkpoint.

Usage:
    python diagnose_graph_topology_bias.py \\
        --csv data/processed/isic2019/split_v4_full/val.csv \\
        --image-dir $IMAGE_DIR \\
        --image-id-col image \\
        --mask-col mask_path \\
        --max-samples 2000
"""
from __future__ import annotations

import argparse
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from data_loader import DataConfig, SkinLesionDataset, make_dataloader
from graph_builder import GraphBuildConfig, GraphBuilder


def gini_coefficient(values: torch.Tensor) -> float:
    values = values.float()
    if values.numel() == 0 or values.sum() == 0:
        return 0.0
    sorted_vals, _ = torch.sort(values)
    n = sorted_vals.numel()
    index = torch.arange(1, n + 1, dtype=torch.float32, device=values.device)
    return float((2.0 * (index * sorted_vals).sum() / (n * sorted_vals.sum())) - (n + 1) / n)


def node_region_labels(
    lesion_mask: torch.Tensor,
    grid_size: int,
    core_threshold: float,
    surrounding_threshold: float,
) -> torch.Tensor:
    """Per-node region label for one image: 0=core, 1=boundary, 2=surrounding.
    Mirrors GraphBuilder._region_features's thresholding exactly, but kept
    separate so it can be computed without feeding the mask to the model."""
    coverage = F.adaptive_avg_pool2d(lesion_mask.unsqueeze(0), (grid_size, grid_size)).flatten()
    core = coverage >= core_threshold
    surrounding = coverage <= surrounding_threshold
    labels = torch.full_like(coverage, fill_value=1, dtype=torch.long)  # default: boundary
    labels[core] = 0
    labels[surrounding & ~core] = 2
    return labels


def compute_topology_stats(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    region_labels: Optional[torch.Tensor],
    knn_direction: str = "neighbour_to_query",
) -> Dict[str, float]:
    """Topology statistics for the KNN edge family, expressed in query/neighbour
    terms so they are invariant to the edge-orientation convention.

    This matters because the orientation changed. Edges are now emitted as
    neighbour -> query (correct for PyTorch Geometric's source_to_target flow);
    they used to be emitted as query -> neighbour. Reading row 0 as "the node
    doing the choosing" is therefore only valid under the old convention, and
    two of the three statistics below would silently change meaning if they
    kept indexing by row.

    One consequence is worth stating plainly. Under the corrected orientation
    every query node has in-degree exactly k by construction, so the Gini
    coefficient of *in-degree* is identically zero and carries no information.
    The quantity that actually varies -- and that the previous
    "indegree_gini" column was measuring -- is how often a node is *selected*
    as someone else's neighbour: a hubness statistic. It is renamed
    neighbour_selection_gini here and is numerically identical to the old
    column, so results computed under the old orientation remain valid; only
    the name and its interpretation were wrong.
    """
    knn_mask = edge_type == 1
    row0, row1 = edge_index[0, knn_mask], edge_index[1, knn_mask]
    # query = the node doing the choosing; neighbour = the node it selected.
    if knn_direction == "neighbour_to_query":
        neighbour, query = row0, row1
    else:
        query, neighbour = row0, row1

    if query.numel() == 0:
        return {"mean_knn_similarity": float("nan"),
                "neighbour_selection_gini": float("nan"),
                "core_self_connectivity": float("nan")}

    x_norm = F.normalize(x, dim=-1)
    similarity = (x_norm[query] * x_norm[neighbour]).sum(dim=-1)
    mean_similarity = similarity.mean().item()

    # How unevenly nodes are chosen as neighbours: 0 = every node is selected
    # equally often, 1 = a single hub absorbs every selection.
    selection_count = torch.bincount(neighbour, minlength=x.size(0)).float()
    gini = gini_coefficient(selection_count)

    core_self_connectivity = float("nan")
    if region_labels is not None:
        core_mask = region_labels == 0
        # Of the neighbours chosen *by* core nodes, how many are themselves
        # core. Conditioning on the query, not on whichever row happens to be
        # first.
        core_query = core_mask[query]
        if core_query.any():
            core_self_connectivity = core_mask[neighbour[core_query]].float().mean().item()

    return {
        "mean_knn_similarity": mean_similarity,
        "neighbour_selection_gini": gini,
        "core_self_connectivity": core_self_connectivity,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--image-id-col", default="image_id")
    parser.add_argument(
        "--knn-direction",
        default="neighbour_to_query",
        choices=["neighbour_to_query", "query_to_neighbour"],
        help="Edge orientation. The statistics are computed in query/neighbour terms and are "
        "invariant to this, so it exists to match whatever a compared checkpoint used.",
    )
    parser.add_argument("--label-col", default="label", help="Must match the diagnosis/label column actually present in --csv (train_prune.py defaults to 'diagnosis'; prepare_dataset.py's own split CSVs normally rename it to 'label').")
    parser.add_argument("--mask-col", default="mask_path")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--grid-size", type=int, default=4)
    parser.add_argument("--knn-k", type=int, default=4)
    parser.add_argument("--core-threshold", type=float, default=0.67)
    parser.add_argument("--surrounding-threshold", type=float, default=0.05)
    parser.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet50", "efficientnet_b0"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-csv", default=None, help="Optional: write per-image stats here.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = DataConfig(
        metadata_csv=args.csv,
        image_dir=args.image_dir,
        image_id_col=args.image_id_col,
        label_col=args.label_col,
        mask_col=args.mask_col,
        img_size=args.img_size,
        augment=False,
    )
    dataset = SkinLesionDataset(data_cfg)
    loader = make_dataloader(dataset, args.batch_size, args.num_workers, fair_sampling=False, shuffle=False)

    # mask_mode="none": node features (and therefore the KNN edges built from
    # them) never see the mask. include_node_position stays on since that's
    # positional, not mask-derived. clinical_dim=0 keeps this self-contained
    # (clinical columns aren't needed to answer a topology question).
    graph_cfg = GraphBuildConfig(
        backbone=args.backbone,
        pretrained=True,
        freeze_backbone=True,
        grid_size=args.grid_size,
        knn_k=args.knn_k,
        clinical_dim=0,
        node_mode="grid",
        edge_mode="spatial_knn",
        include_node_position=True,
        include_region_type=False,
        mask_mode="none",
        # State the orientation and the KNN source explicitly rather than
        # inheriting the dataclass defaults, which are the legacy values.
        knn_direction=args.knn_direction,
        knn_feature_source="full",
        core_threshold=args.core_threshold,
        surrounding_threshold=args.surrounding_threshold,
    )
    graph_builder = GraphBuilder(graph_cfg).to(device).eval()

    rows: List[Dict] = []
    seen = 0
    for batch in loader:
        images = batch["image"].to(device)
        lesion_masks = batch["lesion_mask"].to(device)
        mask_available = batch["mask_available"]
        sensitive_names = batch["sensitive_name"]
        image_ids = batch["image_id"]

        graph_batch = graph_builder(images, clinical=None, lesion_masks=None, mask_available=None)
        graphs = graph_batch.to_data_list()

        for i, data in enumerate(graphs):
            region_labels = None
            if bool(mask_available[i]):
                region_labels = node_region_labels(
                    lesion_masks[i], args.grid_size, args.core_threshold, args.surrounding_threshold
                ).to(device)

            stats = compute_topology_stats(data.x, data.edge_index, data.edge_type,
                                           region_labels, graph_cfg.knn_direction)
            rows.append({
                "image_id": image_ids[i],
                "skin_tone": sensitive_names[i],
                "mask_available": bool(mask_available[i]),
                **stats,
            })
            seen += 1

        print(f"[diagnose_graph_topology_bias] processed {seen} images", flush=True)
        if args.max_samples is not None and seen >= args.max_samples:
            break

    import pandas as pd
    frame = pd.DataFrame(rows)

    if args.output_csv:
        frame.to_csv(args.output_csv, index=False)
        print(f"[diagnose_graph_topology_bias] wrote per-image stats to {args.output_csv}")

    print(f"\n[diagnose_graph_topology_bias] {len(frame)} images total\n")

    print("--- mean_knn_similarity and neighbour_selection_gini by skin_tone (all samples) ---")
    print(frame.groupby("skin_tone")[["mean_knn_similarity", "neighbour_selection_gini"]]
          .agg(["mean", "std", "count"]).to_string())

    core_frame = frame[frame["mask_available"] & frame["core_self_connectivity"].notna()]
    print("\n--- core_self_connectivity by skin_tone (mask_available=True only) ---")
    if core_frame.empty:
        print("  no samples with a usable core region -- nothing to report.")
    else:
        print(core_frame.groupby("skin_tone")["core_self_connectivity"]
              .agg(["mean", "std", "count"]).to_string())


if __name__ == "__main__":
    main()
