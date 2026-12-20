from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

try:
    from torch_geometric.data import Batch, Data
except Exception as exc:  # pragma: no cover - dependency guard
    Batch = None
    Data = None
    _PYG_IMPORT_ERROR = exc
else:
    _PYG_IMPORT_ERROR = None

try:
    from torchvision import models
except Exception as exc:  # pragma: no cover - dependency guard
    models = None
    _TORCHVISION_IMPORT_ERROR = exc
else:
    _TORCHVISION_IMPORT_ERROR = None

try:
    from skimage.segmentation import slic
except Exception as exc:  # pragma: no cover - dependency guard
    slic = None
    _SKIMAGE_IMPORT_ERROR = exc
else:
    _SKIMAGE_IMPORT_ERROR = None

try:
    from scipy.ndimage import distance_transform_edt
except Exception as exc:  # pragma: no cover - dependency guard
    distance_transform_edt = None
    _SCIPY_IMPORT_ERROR = exc
else:
    _SCIPY_IMPORT_ERROR = None

# mask_mode in ("raw_residual", "soft_residual") -- coverage-derived
# [lesion, boundary, surrounding] scores, see _continuous_mask_features.
COVERAGE_RESIDUAL_MODES = ("raw_residual", "soft_residual")
# mask_mode in ("prob_geom_residual", "prob_geom_quality_residual") --
# probability/signed-distance/uncertainty geometry, see _geometric_mask_features.
GEOMETRIC_RESIDUAL_MODES = ("prob_geom_residual", "prob_geom_quality_residual")
# Every mask_mode whose mask information enters as a post-projector residual
# (forward()'s injection code, shared verbatim by all four) rather than a
# concatenated node_projector input.
RESIDUAL_MASK_MODES = COVERAGE_RESIDUAL_MODES + GEOMETRIC_RESIDUAL_MODES
# Residual modes that additionally scale the residual by the image-level
# mask_quality score (see _soft_residual_quality_gate, reused verbatim by both).
QUALITY_WEIGHTED_RESIDUAL_MODES = ("soft_residual", "prob_geom_quality_residual")


@dataclass
class GraphBuildConfig:
    backbone: str = "resnet18"
    pretrained: bool = True
    freeze_backbone: bool = True
    # How much of the CNN backbone receives gradient. 0 (default) reproduces the
    # fully-frozen behaviour exactly. N > 0 unfreezes the last N modules of the
    # backbone -- for ResNet, 1 is layer4 (8.4M of the 11.2M backbone parameters),
    # 2 adds layer3. -1 unfreezes everything. Batch-norm running statistics stay
    # frozen in every case: they were estimated on ImageNet over far more data
    # than this dataset provides, and holding them fixed preserves the argument
    # that differences between configurations are not batch-norm drift.
    backbone_trainable_blocks: int = 0
    # False: skip constructing CNNFeatureExtractor entirely. For a caller that
    # always supplies feature_map= to forward() (a shared external backbone,
    # e.g. a hybrid model's own ResNet50), the internal backbone this class
    # would otherwise build is never called, never receives gradient, and
    # would sit in memory as a second, wastefully-duplicated copy of the same
    # network. external_feature_dim/external_source_hw take over the values
    # that would otherwise come from probing the internal backbone. Every
    # existing caller leaves this True and is completely unaffected --
    # train_prune.py never sets it, so its own construction and shape probe
    # happen exactly as before.
    build_backbone: bool = True
    external_feature_dim: Optional[int] = None
    external_source_hw: Optional[tuple] = None
    # Which residual stage supplies the visual tokens. "layer4" is the original
    # behaviour; "layer3" gives a 14x14 source map that can be genuinely pooled
    # down to a 7x7 node grid.
    feature_stage: str = "layer4"
    # Spatial size of the network input, used at construction time to measure
    # the backbone's output resolution so the node projector can be sized
    # correctly without guessing.
    input_size: int = 224
    # How the feature map becomes visual tokens.
    #   "avg_max" -- always concatenate average- and max-pooled maps (legacy).
    #   "auto"    -- concatenate only when the grid is genuinely coarser than
    #                the source map. When grid_size equals the source spatial
    #                size, adaptive average and max pooling are both the
    #                identity, so the concatenation is literally [f || f]: half
    #                the projector's input width carries no information. In
    #                that case the feature locations are used directly.
    # The dataclass default is the legacy value so that checkpoints saved
    # before this field existed reconstruct exactly; the CLI default is "auto".
    visual_token_mode: str = "avg_max"
    # Which representation the cosine-KNN graph is built from.
    #   "full"   -- the projected node state, i.e. visual + clinical + position
    #               + mask region (legacy). Clinical features are broadcast
    #               identically to every node of an image, so they shift every
    #               cosine similarity by the same amount; and because the mask
    #               region block is part of the vector, changing mask_mode
    #               changes the topology as well as the features, confounding
    #               the mask ablation.
    #   "visual" -- the CNN-derived visual tokens only, so edges mean visual
    #               similarity and mask_mode cannot alter the graph.
    # Legacy default for checkpoint fidelity; CLI defaults to "visual".
    knn_feature_source: str = "full"
    # Edge orientation for the KNN family. "neighbour_to_query" is correct for
    # PyG's source_to_target flow; "query_to_neighbour" reproduces the
    # pre-fix behaviour, under which each node aggregated over its reverse-KNN
    # set. Legacy default for checkpoint fidelity; CLI defaults to the fix.
    knn_direction: str = "query_to_neighbour"
    grid_size: int = 4
    knn_k: int = 4
    node_dim: int = 256
    clinical_dim: int = 0
    clinical_hidden_dim: int = 32
    node_mode: str = "grid"
    edge_mode: str = "spatial_knn"
    spatial_connectivity: int = 4
    include_node_position: bool = True
    include_region_type: bool = True
    core_threshold: float = 0.67
    surrounding_threshold: float = 0.05
    superpixel_segments: int = 32
    superpixel_compactness: float = 10.0
    # How region features (core/boundary/surrounding) consult mask_available /
    # mask_quality:
    #   "none"    -- no region features at all (equivalent to include_region_type=False).
    #   "raw"     -- use whatever mask the loader attached, gated only by whether a
    #                mask tensor exists at all (mask_available); ignores mask_quality
    #                and any QC verdict. Requires the loader's DataConfig.ignore_mask_qc
    #                to actually see QC-failing masks -- otherwise identical to hard_qc.
    #   "hard_qc" -- today's original behavior: region features gated by the boolean
    #                mask_available (which under the default DataConfig.ignore_mask_qc
    #                =False already encodes the QC verdict). Default, zero behavior
    #                change from before this field existed.
    #   "soft"    -- region features scaled by a learned gate over
    #                [mask_quality, mask_available] instead of a hard multiply.
    #                Unrelated to "soft_residual" below despite the similar
    #                name: this is the ORIGINAL learned-MLP-gate mode and is
    #                completely unchanged by raw_residual/soft_residual's
    #                existence.
    #   "raw_residual" / "soft_residual" -- both load a mask even when QC
    #                failed (requires ignore_mask_qc upstream, same as "raw"),
    #                and NEITHER concatenates a region block into
    #                node_projector's input at all -- the base node
    #                representation is built exactly as "none" would be (see
    #                _region_features, which treats both the same as "none").
    #                Instead, continuous lesion/boundary/surrounding coverage
    #                scores (no hard thresholds -- see _continuous_mask_
    #                features) are encoded by a shared mask_residual_encoder
    #                and added to the base node embedding as a learned
    #                residual (see forward()). The two differ in exactly one
    #                factor, by design (this is the whole point of having
    #                both): "raw_residual" never reads mask_quality at all;
    #                "soft_residual" additionally multiplies the residual by
    #                clamp(mask_quality, 0, 1). Neither uses core_threshold,
    #                surrounding_threshold, region_mode or region_softness --
    #                those parameters have no effect in either mode.
    #   "prob_geom_residual" / "prob_geom_quality_residual" -- a second,
    #                independent residual family (additional experimental
    #                modes; raw_residual/soft_residual are unmodified by
    #                their existence). Node semantics are geometric rather
    #                than coverage-based: soft lesion probability p_i, signed
    #                distance to the lesion boundary d_i, and boundary
    #                (Bernoulli entropy) uncertainty u_i -- see
    #                _geometric_mask_features. Which of {p, d, u} actually
    #                reach the encoder is controlled by
    #                mask_geometry_components, so a p-only / p+d / p+d+u
    #                ablation is a config change, not a new mode. Exactly
    #                like the coverage-residual pair, the two differ in only
    #                one factor: "prob_geom_residual" never reads
    #                mask_quality; "prob_geom_quality_residual" additionally
    #                multiplies the residual by clamp(mask_quality, 0, 1),
    #                reusing _soft_residual_quality_gate verbatim. Requires a
    #                real soft segmentation probability map (forward()'s
    #                mask_prob=) for p/d/u to mean what their names say; if
    #                none is supplied, these modes fall back to running the
    #                same geometry on the existing binary lesion mask so the
    #                signed-distance/entropy plumbing can still be exercised
    #                and tested -- printed as an explicit warning, since
    #                boundary uncertainty computed from a binary map is ~0
    #                everywhere by construction and must not be read as
    #                genuine segmentation uncertainty.
    mask_mode: str = "hard_qc"
    # Which of the geometric features feed mask_residual_encoder for
    # mask_mode in ("prob_geom_residual", "prob_geom_quality_residual"). A
    # subset (e.g. "p" or "pd") lets an ablation isolate which geometric
    # factor -- probability, distance, uncertainty -- drives an effect,
    # without a second copy of _geometric_mask_features or the encoder: the
    # same builder always computes all three, and this just selects which
    # columns are stacked before the encoder sees them (and therefore its
    # input width). Ignored by every other mask_mode.
    mask_geometry_components: str = "pdu"
    # Bumped whenever the schema/semantics of a NEW residual family are
    # introduced or changed, independent of mask_residual_version (which
    # tracks the ORIGINAL coverage-based raw_residual/soft_residual pair
    # only). Version 1: prob_geom_residual/prob_geom_quality_residual as
    # introduced here (p, d, u as defined in _geometric_mask_features).
    # Stored in model_config / printed at startup, same rationale as
    # mask_residual_version.
    mask_geometry_version: int = 1
    # "hard": today's threshold + one-hot core/boundary/surrounding.
    # "soft": continuous per-node scores that sum to 1, sharpness set by
    # region_softness (-> 0 recovers "hard" thresholding exactly). Applies to
    # mask_mode="soft" only -- raw_residual/soft_residual never read this.
    region_mode: str = "hard"
    region_softness: float = 0.05
    # mask_mode in ("raw_residual", "soft_residual") only: sigmoid(
    # mask_fusion_logit_init) = 0.05, matching CNNViGHybridConfig.
    # fusion_logit_init's role for the CNN/ViG fusion -- shared identically by
    # both modes (point 6: one architecture, not two beta parameterisations)
    # so raw_residual/soft_residual == none almost exactly at initialisation
    # (exactly zero once the encoder's zero-initialised final layer is
    # accounted for).
    mask_fusion_logit_init: float = -2.944
    # Bumped when the raw_residual/soft_residual semantics change in a way
    # that would silently change a checkpoint's meaning without this: version
    # 1 was raw_residual's original (2026-09-06) implementation, which
    # incorrectly scaled its residual by mask_quality -- indistinguishable
    # from today's soft_residual. Version 2 is the corrected split (this
    # revision): raw_residual never reads mask_quality; soft_residual does.
    # Stored in model_config / printed at startup so a checkpoint or log from
    # before this fix is never mistaken for one after it.
    mask_residual_version: int = 2


def _require_pyg() -> None:
    if Data is None or Batch is None:
        raise ImportError("torch_geometric is required for graph construction.") from _PYG_IMPORT_ERROR


def _require_torchvision() -> None:
    if models is None:
        raise ImportError("torchvision is required for CNN feature extraction.") from _TORCHVISION_IMPORT_ERROR


def _require_skimage() -> None:
    if slic is None:
        raise ImportError("scikit-image is required for superpixel graph construction.") from _SKIMAGE_IMPORT_ERROR


def _require_scipy() -> None:
    if distance_transform_edt is None:
        raise ImportError(
            "scipy is required for mask_mode in "
            f"{GEOMETRIC_RESIDUAL_MODES} (signed distance transform)."
        ) from _SCIPY_IMPORT_ERROR


class CNNFeatureExtractor(nn.Module):
    """CNN backbone that returns spatial feature maps."""

    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze: bool = True,
        trainable_blocks: int = 0,
        feature_stage: str = "layer4",
    ) -> None:
        super().__init__()
        _require_torchvision()
        weights = "DEFAULT" if pretrained else None
        if feature_stage not in {"layer3", "layer4"}:
            raise ValueError("feature_stage must be 'layer3' or 'layer4'")
        # layer3 stops one residual stage earlier, halving the stride: at
        # 224x224 a ResNet-18 gives 14x14x256 instead of 7x7x512. Pooling that
        # down to a 7x7 node grid is a genuine spatial reduction, whereas
        # pooling a 7x7 map to a 7x7 grid is the identity.
        self.feature_stage = feature_stage
        cut = -2 if feature_stage == "layer4" else -3

        if backbone == "resnet18":
            try:
                net = models.resnet18(weights=weights)
            except TypeError:
                net = models.resnet18(pretrained=pretrained)
            self.out_channels = 512 if feature_stage == "layer4" else 256
            self.features = nn.Sequential(*list(net.children())[:cut])
        elif backbone == "resnet50":
            try:
                net = models.resnet50(weights=weights)
            except TypeError:
                net = models.resnet50(pretrained=pretrained)
            self.out_channels = 2048 if feature_stage == "layer4" else 1024
            self.features = nn.Sequential(*list(net.children())[:cut])
        elif backbone == "efficientnet_b0":
            if feature_stage != "layer4":
                raise ValueError("feature_stage='layer3' is only defined for the ResNet backbones")
            try:
                net = models.efficientnet_b0(weights=weights)
            except TypeError:
                net = models.efficientnet_b0(pretrained=pretrained)
            self.out_channels = 1280
            self.features = net.features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.trainable_blocks = trainable_blocks
        if freeze and trainable_blocks == 0:
            for param in self.features.parameters():
                param.requires_grad = False
        else:
            children = list(self.features.children())
            keep = len(children) if trainable_blocks < 0 else min(trainable_blocks, len(children))
            frozen = children[: len(children) - keep]
            for module in frozen:
                for param in module.parameters():
                    param.requires_grad = False
        # Always eval(): freezes batch-norm running statistics regardless of how
        # many blocks receive gradient.
        self.features.eval()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images)


def build_cosine_knn_edges(x: torch.Tensor, k: int = 4, legacy_direction: bool = False) -> torch.Tensor:
    """Directed KNN edges for one sample, oriented neighbour -> query.

    PyTorch Geometric's MessagePassing defaults to flow="source_to_target":
    edge_index[0] is the source, edge_index[1] the target, and inside message()
    x_j is gathered from row 0 while x_i is gathered from row 1. A node
    therefore aggregates over the edges that *point at it*.

    The intended semantics are: node i attends to the k nodes most similar to
    it, so for each query i with neighbour set N(i) the graph must contain
    j -> i for every j in N(i). Emitting i -> j instead makes each node
    aggregate over its *reverse* KNN set -- the nodes that happened to select
    it -- which is a different and much less regular neighbourhood, and one
    whose size varies per node. That was the behaviour before this fix.

    legacy_direction=True restores the old query -> neighbour orientation, for
    reproducing pre-fix checkpoints only.
    """
    num_nodes = x.size(0)
    k = min(max(k, 0), num_nodes - 1)
    if num_nodes <= 1 or k == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)

    x_norm = F.normalize(x, p=2, dim=-1)
    sim = x_norm @ x_norm.t()
    sim.fill_diagonal_(-float("inf"))
    neighbors = torch.topk(sim, k=k, dim=-1).indices          # (N, k)
    query = torch.arange(num_nodes, device=x.device).repeat_interleave(k)
    neighbour = neighbors.reshape(-1)
    if legacy_direction:
        return torch.stack([query, neighbour], dim=0)
    # source = the selected neighbour j, target = the query node i
    return torch.stack([neighbour, query], dim=0)


def build_grid_spatial_edges(grid_size: int, connectivity: int, device: torch.device) -> torch.Tensor:
    """Build directed spatial adjacency for a square token grid."""
    if connectivity not in (4, 8):
        raise ValueError("spatial_connectivity must be 4 or 8")

    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])

    edges = []
    for row in range(grid_size):
        for col in range(grid_size):
            src = row * grid_size + col
            for row_offset, col_offset in offsets:
                neighbor_row = row + row_offset
                neighbor_col = col + col_offset
                if 0 <= neighbor_row < grid_size and 0 <= neighbor_col < grid_size:
                    edges.append((src, neighbor_row * grid_size + neighbor_col))

    if not edges:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    return torch.tensor(edges, dtype=torch.long, device=device).t().contiguous()


def build_label_spatial_edges(label_grid: torch.Tensor, connectivity: int) -> torch.Tensor:
    """Build directed adjacency between neighboring superpixel labels."""
    grid_size = label_grid.size(0)
    grid_edges = build_grid_spatial_edges(grid_size, connectivity, label_grid.device)
    if grid_edges.numel() == 0:
        return grid_edges

    src = label_grid.flatten()[grid_edges[0]]
    dst = label_grid.flatten()[grid_edges[1]]
    edges = torch.stack([src, dst], dim=0)
    edges = edges[:, src.ne(dst)]
    if edges.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=label_grid.device)
    return torch.unique(edges, dim=1)


class GraphBuilder(nn.Module):
    """Convert image, clinical, position and mask tensors into PyG graph batches."""

    def __init__(self, config: GraphBuildConfig) -> None:
        super().__init__()
        _require_pyg()
        if config.node_mode not in {"grid", "superpixel"}:
            raise ValueError("node_mode must be 'grid' or 'superpixel'")
        if config.edge_mode not in {"knn", "spatial", "spatial_knn"}:
            raise ValueError("edge_mode must be 'knn', 'spatial' or 'spatial_knn'")
        if config.surrounding_threshold > config.core_threshold:
            raise ValueError("surrounding_threshold cannot exceed core_threshold")
        valid_mask_modes = {"none", "raw", "hard_qc", "soft"} | set(RESIDUAL_MASK_MODES)
        if config.mask_mode not in valid_mask_modes:
            raise ValueError(f"mask_mode must be one of {sorted(valid_mask_modes)}")
        if config.region_mode not in {"hard", "soft"}:
            raise ValueError("region_mode must be 'hard' or 'soft'")
        if config.mask_mode in GEOMETRIC_RESIDUAL_MODES:
            if not config.mask_geometry_components or set(config.mask_geometry_components) - set("pdu"):
                raise ValueError("mask_geometry_components must be a non-empty subset of "
                                "'p'/'d'/'u' characters, e.g. 'p', 'pd' or 'pdu', "
                                f"got {config.mask_geometry_components!r}")

        if config.visual_token_mode not in {"avg_max", "auto"}:
            raise ValueError("visual_token_mode must be 'avg_max' or 'auto'")
        if config.knn_feature_source not in {"full", "visual"}:
            raise ValueError("knn_feature_source must be 'full' or 'visual'")
        if config.knn_direction not in {"neighbour_to_query", "query_to_neighbour"}:
            raise ValueError("knn_direction must be 'neighbour_to_query' or 'query_to_neighbour'")

        self.config = config
        if config.build_backbone:
            self.backbone = CNNFeatureExtractor(
                config.backbone, config.pretrained, config.freeze_backbone,
                config.backbone_trainable_blocks, config.feature_stage,
            )
            # Measure the backbone's output resolution once, rather than
            # assuming it, so the projector width is right for any
            # backbone/stage/input size.
            with torch.no_grad():
                probe = torch.zeros(1, 3, config.input_size, config.input_size)
                source_hw = tuple(self.backbone(probe).shape[-2:])
            out_channels = self.backbone.out_channels
        else:
            # No internal network at all: the caller always supplies
            # feature_map= to forward(), so there is nothing here to probe
            # and nothing here to ever call. extract_feature_map() raises if
            # it is reached, which only happens if a caller forgets
            # feature_map= -- a clear error instead of a silent None.
            if config.external_feature_dim is None or config.external_source_hw is None:
                raise ValueError(
                    "build_backbone=False requires external_feature_dim and "
                    "external_source_hw (the channel count and (H, W) the shared "
                    "external backbone actually produces)")
            self.backbone = None
            source_hw = tuple(config.external_source_hw)
            out_channels = config.external_feature_dim

        self.avg_pool = nn.AdaptiveAvgPool2d((config.grid_size, config.grid_size))
        self.max_pool = nn.AdaptiveMaxPool2d((config.grid_size, config.grid_size))
        self.source_spatial = source_hw
        self._reject_upsampled_grid(source_hw)
        self.duplicates_tokens = (
            config.visual_token_mode == "avg_max"
            and source_hw == (config.grid_size, config.grid_size)
        )
        self.use_identity_tokens = (
            config.visual_token_mode == "auto"
            and source_hw == (config.grid_size, config.grid_size)
        )
        pooled_channels = out_channels if self.use_identity_tokens else out_channels * 2
        self.visual_dim = pooled_channels
        self._out_channels = out_channels          # used by _report_token_geometry
        self._report_token_geometry()

        self.clinical_encoder = (
            nn.Sequential(
                nn.Linear(config.clinical_dim, config.clinical_hidden_dim),
                nn.GELU(),
                nn.LayerNorm(config.clinical_hidden_dim),
            )
            if config.clinical_dim > 0
            else None
        )
        clinical_width = config.clinical_hidden_dim if config.clinical_dim > 0 else 0
        position_width = 2 if config.include_node_position else 0
        region_width = 3 if config.include_region_type else 0
        self.node_projector = nn.Sequential(
            nn.Linear(pooled_channels + clinical_width + position_width + region_width, config.node_dim),
            nn.GELU(),
            nn.LayerNorm(config.node_dim),
        )

        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Learned confidence gate for mask_mode="soft": maps [mask_quality,
        # mask_available] to a per-sample scalar in (0, 1) via sigmoid (applied in
        # _region_features), which scales the soft/hard region features instead of
        # a hard multiply -- lets the model learn how much to trust a given
        # quality level rather than a fixed linear discount.
        self.mask_gate = (
            nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 1))
            if config.mask_mode == "soft"
            else None
        )

        # mask_mode in RESIDUAL_MASK_MODES only. One shared encoder/gate
        # architecture per feature family (point 5/6: not a separate
        # parameterisation per mode) -- within a family, the only
        # behavioural difference between the two modes is which gate
        # forward() multiplies the encoder's output by (see
        # _continuous_mask_features/_geometric_mask_features and
        # _soft_residual_quality_gate, shared verbatim by both families),
        # never a difference in this module itself.
        # mask_residual_encoder's final Linear is zero-initialised (weight AND
        # bias), so encoder(anything) == 0 at construction regardless of
        # input -- combined with the multiplicative availability gate applied
        # at the point of use in forward() (never relying on the encoder
        # producing exactly 0 for a zeroed input once its bias has moved
        # during training), every residual mode's node embeddings are
        # identical to "none"'s at initialisation and a missing mask
        # contributes exactly zero at every later training step too.
        self.mask_residual_encoder = None
        self.mask_fusion_logit = None
        self.last_mask_beta = None
        self.last_mean_mask_embedding_norm = None
        self.last_mean_effective_mask_delta_norm = None
        self.last_mean_base_node_norm = None
        self.last_loaded_mask_fraction = None
        self.last_mean_mask_quality = None
        self.last_median_mask_quality = None
        self.last_mean_effective_quality_gate = None
        # prob_geom_residual/prob_geom_quality_residual diagnostics only --
        # None for every other mode, including the coverage-residual pair.
        self.last_mean_pooled_probability = None
        self.last_mean_abs_signed_distance = None
        self.last_mean_boundary_uncertainty = None
        self.last_used_binary_geometry_fallback = None
        self._warned_binary_geometry_once = False
        if config.mask_mode in RESIDUAL_MASK_MODES:
            if config.mask_mode in GEOMETRIC_RESIDUAL_MODES:
                _require_scipy()
                in_width = len(config.mask_geometry_components)
            else:
                in_width = 3
            self.mask_residual_encoder = nn.Sequential(
                nn.Linear(in_width, 64), nn.GELU(), nn.Linear(64, config.node_dim),
            )
            final_linear = self.mask_residual_encoder[-1]
            nn.init.zeros_(final_linear.weight)
            nn.init.zeros_(final_linear.bias)
            self.mask_fusion_logit = nn.Parameter(torch.tensor(float(config.mask_fusion_logit_init)))
            quality_note = ("quality NOT used" if config.mask_mode not in QUALITY_WEIGHTED_RESIDUAL_MODES
                            else "linearly quality weighted")
            if config.mask_mode in GEOMETRIC_RESIDUAL_MODES:
                semantics = (f"geometric mask residual [{config.mask_geometry_components}] "
                            f"(p=soft lesion probability, d=signed distance, u=boundary uncertainty), "
                            f"{quality_note}")
                version_note = f"mask_geometry_version={config.mask_geometry_version}"
            else:
                semantics = f"continuous mask residual, {quality_note}"
                version_note = f"mask_residual_version={config.mask_residual_version}"
            print(f"[graph] mask_mode={config.mask_mode}: {semantics} "
                 f"({version_note}); mask residual encoder "
                 f"final layer zero-initialised, beta(init)={torch.sigmoid(self.mask_fusion_logit).item():.4f}, "
                 f"raw masks loaded despite QC failure, KNN source={config.knn_feature_source}",
                 flush=True)

    @property
    def mask_beta(self) -> Optional[torch.Tensor]:
        return torch.sigmoid(self.mask_fusion_logit) if self.mask_fusion_logit is not None else None

    def _continuous_mask_features(
        self,
        lesion_masks: Optional[torch.Tensor],
        mask_available: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Continuous per-node lesion/boundary/surrounding coverage
        descriptors, shared VERBATIM by mask_mode="raw_residual" and
        "soft_residual" -- NOT _region_features's hard-thresholded one-hot
        (that method treats both residual modes identically to "none", i.e.
        returns zeros, so node_projector's input is unaffected -- the mask
        enters only once, through this path). region_mode, region_softness,
        core_threshold and surrounding_threshold are never read here by
        construction, so they cannot affect either residual mode even by
        accident.

        Returns (mask_features, availability): mask_features is
        (batch, num_nodes, 3); availability is (batch,), 1.0 exactly where a
        real mask file loaded and 0.0 otherwise -- mask_quality plays NO part
        in this method at all (that is handled separately, only for
        "soft_residual", by _soft_residual_quality_gate), which is what makes
        "raw_residual never reads mask_quality" true by construction rather
        than by convention.
        """
        shape = (batch_size, self.num_nodes, 3)
        if lesion_masks is None:
            return (torch.zeros(shape, device=device, dtype=dtype),
                   torch.zeros(batch_size, device=device, dtype=dtype))

        coverage = F.adaptive_avg_pool2d(
            lesion_masks.to(device=device, dtype=dtype),
            (self.config.grid_size, self.config.grid_size),
        ).flatten(1).clamp(0.0, 1.0)
        lesion_score = coverage
        boundary_score = 4.0 * coverage * (1.0 - coverage)
        surrounding_score = 1.0 - coverage
        mask_features = torch.stack([lesion_score, boundary_score, surrounding_score], dim=-1)

        availability = (mask_available.to(device=device, dtype=dtype) if mask_available is not None
                       else torch.ones(batch_size, device=device, dtype=dtype))
        # Belt-and-suspenders: also zero the encoder's input for a missing
        # mask (not just the gate applied in forward()), so an all-zero
        # lesion tensor never reads as genuine "0% coverage everywhere"
        # evidence -- missing mask must mean "no information", not "no lesion".
        mask_features = mask_features * availability.view(-1, 1, 1)
        return mask_features, availability

    def _soft_residual_quality_gate(
        self,
        mask_quality: Optional[torch.Tensor],
        mask_quality_missing: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """q for mask_mode in QUALITY_WEIGHTED_RESIDUAL_MODES (soft_residual,
        prob_geom_quality_residual) ONLY -- never called for raw_residual or
        prob_geom_residual, which is what makes "invariant to mask_quality"
        true structurally rather than by discipline, for both families alike.

        clamp(mask_quality, 0, 1), forced to exactly 0 wherever
        mask_quality_missing says the quality value at the source row was
        itself missing/unparseable -- deliberately NOT the silent fallback to
        1.0 that data_loader.py's own _mask_quality column applies for every
        OTHER mode (hard_qc/soft), which must keep that default. Without
        mask_quality_missing as an independent signal there would be no way
        to tell a genuinely-measured quality of 1.0 apart from a defaulted
        one after the fact -- that ambiguity is exactly why this argument
        exists.
        """
        if mask_quality is None:
            return torch.zeros(batch_size, device=device, dtype=dtype)
        q = mask_quality.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        if mask_quality_missing is not None:
            missing = mask_quality_missing.to(device=device, dtype=torch.bool)
            q = torch.where(missing, torch.zeros_like(q), q)
        return q

    @staticmethod
    def _signed_distance_normalized(binary: np.ndarray, diag: float) -> np.ndarray:
        """Deterministic signed Euclidean distance to the boundary of
        ``binary`` (True = inside the lesion support), normalised by the
        image diagonal and clipped to [-1, 1]. Positive = inside, ~0 =
        boundary, negative = outside -- see GraphBuildConfig's mask_mode
        docstring for the full [p, d, u] specification.

        Empty (``binary`` all False) and full (all True) inputs are handled
        explicitly rather than passed to scipy: verified directly (not
        assumed) that ``distance_transform_edt`` does NOT treat an input with
        no zero-valued pixel as "no reference point" -- it instead measures
        distance from the array border, which is a real segmentation-geometry
        signal for neither case. An empty mask has no lesion at all, so every
        pixel is defined maximally "outside" (-1); a full mask has no
        background at all, so every pixel is defined maximally "inside" (+1).
        Both are deterministic and NaN/Inf-free by construction, independent
        of image size or aspect ratio.
        """
        if not binary.any():
            return np.full(binary.shape, -1.0, dtype=np.float32)
        if binary.all():
            return np.full(binary.shape, 1.0, dtype=np.float32)
        # Standard two-call EDT trick: for x inside, distance_transform_edt(B)
        # gives the distance from x to the nearest OUTSIDE (zero) pixel, i.e.
        # to the boundary; for x outside, distance_transform_edt(~B) gives the
        # distance to the nearest INSIDE pixel, i.e. also to the boundary.
        inside = distance_transform_edt(binary)
        outside = distance_transform_edt(~binary)
        signed = np.where(binary, inside, -outside).astype(np.float32)
        return np.clip(signed / diag, -1.0, 1.0)

    def _geometric_mask_features(
        self,
        mask_prob: Optional[torch.Tensor],
        mask_prob_available: Optional[torch.Tensor],
        lesion_masks: Optional[torch.Tensor],
        mask_available: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """[p, d, u] (or the mask_geometry_components subset of it) for
        mask_mode in GEOMETRIC_RESIDUAL_MODES, shared VERBATIM by
        prob_geom_residual and prob_geom_quality_residual -- exactly parallel
        to _continuous_mask_features for the coverage-residual pair, and
        never called by any other mask_mode.

            p_i = AvgPool(P)_i                          soft lesion probability
            B(x) = 1[P(x) >= 0.5]
            D(x) = +dist(x, boundary B) if x in B else -dist(x, boundary B)
            d_i  = AvgPool(clip(D / diag(H, W), -1, 1))_i    signed distance
            U(x) = bernoulli_entropy(P(x)) / log(2)      boundary uncertainty
            u_i  = AvgPool(U)_i

        P is mask_prob (a real, continuous soft-segmentation probability map
        in [0, 1]) when the caller supplies one. If mask_prob is None, this
        falls back to lesion_masks (the existing binary {0, 1} mask) as P --
        printed as an explicit one-time WARNING (self._warned_binary_geometry_
        once), never silently, because entropy computed from a binary map is
        ~0 everywhere by construction and is NOT meaningful segmentation
        uncertainty; that fallback exists only so the signed-distance/entropy
        plumbing itself can be exercised and tested before a real probability
        map is available (see GraphBuildConfig.mask_mode).

        Returns (features (batch, num_nodes, len(mask_geometry_components)),
        availability (batch,)) -- availability is 1.0 exactly where a real
        P source loaded for that sample (mask_prob_available when a real
        probability map is in use, mask_available in binary fallback), 0.0
        otherwise, mirroring _continuous_mask_features so forward()'s
        injection code is identical for both families. The two availability
        signals are deliberately not conflated: a probability map and the
        binary mask are resolved from independent CSV columns/files (see
        data_loader.py) and can be present or absent independently of one
        another.
        """
        n_components = len(self.config.mask_geometry_components)
        shape = (batch_size, self.num_nodes, n_components)
        source = mask_prob if mask_prob is not None else lesion_masks
        if source is None:
            self.last_used_binary_geometry_fallback = None
            return (torch.zeros(shape, device=device, dtype=dtype),
                   torch.zeros(batch_size, device=device, dtype=dtype))

        used_binary_fallback = mask_prob is None
        if used_binary_fallback and not self._warned_binary_geometry_once:
            print(f"[graph] WARNING: mask_mode={self.config.mask_mode!r} was not given a real "
                 "probability map (no mask_prob -- pass --mask-prob-col upstream); running "
                 "signed-distance/boundary-uncertainty geometry on the BINARY lesion mask "
                 "instead. This tests the p/d/u plumbing only -- it is BINARY GEOMETRY, NOT "
                 "probabilistic segmentation, and boundary uncertainty (u) will be ~0 "
                 "everywhere by construction. Do not report this run's u as segmentation "
                 "uncertainty.", flush=True)
            self._warned_binary_geometry_once = True
        self.last_used_binary_geometry_fallback = used_binary_fallback

        eps = 1e-6
        G = self.config.grid_size
        P = source.to(device=device, dtype=dtype).clamp(0.0, 1.0)  # (B, 1, H, W)
        availability_source = mask_prob_available if mask_prob is not None else mask_available
        availability = (availability_source.to(device=device, dtype=dtype) if availability_source is not None
                       else torch.ones(batch_size, device=device, dtype=dtype))

        components: Dict[str, torch.Tensor] = {}

        if "p" in self.config.mask_geometry_components:
            components["p"] = F.adaptive_avg_pool2d(P, (G, G)).flatten(1)

        if "d" in self.config.mask_geometry_components:
            h, w = P.shape[-2], P.shape[-1]
            diag = float(math.sqrt(h * h + w * w))
            # scipy is CPU/2D-only: one call per sample. Skipped entirely for
            # an unavailable sample (P is an all-zero placeholder tensor from
            # data_loader.py in that case, i.e. an "empty" mask under
            # _signed_distance_normalized) -- correct and NaN/Inf-free either
            # way, this just avoids a wasted scipy call, since availability
            # zeroes the result below regardless of what d_i comes out as.
            binary_cpu = (P >= 0.5).squeeze(1).detach().cpu().numpy()
            d_map = torch.empty((batch_size, 1, h, w), device=device, dtype=dtype)
            for b in range(batch_size):
                signed = self._signed_distance_normalized(binary_cpu[b], diag)
                d_map[b, 0] = torch.from_numpy(signed).to(device=device, dtype=dtype)
            components["d"] = F.adaptive_avg_pool2d(d_map, (G, G)).flatten(1).clamp(-1.0, 1.0)

        if "u" in self.config.mask_geometry_components:
            entropy = (-P * torch.log(P + eps) - (1.0 - P) * torch.log(1.0 - P + eps)) / math.log(2.0)
            entropy = entropy.clamp(0.0, 1.0)
            components["u"] = F.adaptive_avg_pool2d(entropy, (G, G)).flatten(1)

        features = torch.stack(
            [components[c] for c in self.config.mask_geometry_components], dim=-1)
        # Same belt-and-suspenders reasoning as _continuous_mask_features:
        # zero the encoder's input for an unavailable sample too, not only
        # the gate applied at the point of use in forward().
        features = features * availability.view(-1, 1, 1)
        return features, availability

    def _reject_upsampled_grid(self, source_hw) -> None:
        """Refuse a node grid finer than the feature map it is drawn from.

        AdaptiveAvgPool2d will happily produce a larger output than its input,
        but it does so by replication: a 7x7 map pooled to 14x14 yields 196
        nodes carrying 49 distinct values. Pooling cannot manufacture spatial
        information that the convolutional stack never encoded. The result is a
        graph with more nodes, more edges and a longer runtime, whose extra
        nodes are copies -- and in a results table it would sit under a column
        headed "resolution" and look like a finer one.

        The right way to get a finer grid is an earlier residual stage, which
        genuinely has more spatial detail, so the error says so.
        """
        cfg = self.config
        limit = min(source_hw)
        if cfg.grid_size <= limit:
            return
        stage_hint = ""
        if cfg.feature_stage == "layer4":
            stage_hint = (" Use --feature-stage layer3, whose map is twice as wide in each "
                          f"dimension ({limit * 2}x{limit * 2} here), for grids up to "
                          f"{limit * 2}.")
        message = (
            f"grid_size={cfg.grid_size} exceeds the source feature resolution "
            f"{source_hw[0]}x{source_hw[1]} of {cfg.backbone}/{cfg.feature_stage}. Adaptive "
            f"pooling would upsample by replication, so the extra nodes would be copies of "
            f"existing ones rather than new spatial detail.{stage_hint}")
        if cfg.visual_token_mode == "auto":
            raise ValueError(message)
        # Legacy mode stays permissive so that any checkpoint saved under it can
        # still be reconstructed, but never silently.
        print(f"[graph] WARNING: {message} Proceeding because visual_token_mode="
              f"'avg_max' is the legacy path; do not report these nodes as a finer "
              f"resolution.", flush=True)

    def _report_token_geometry(self) -> None:
        """State how visual tokens are formed, and flag comparisons it breaks.

        Printed at construction because two of these facts are easy to assume
        wrongly and impossible to see from a loss curve: whether the avg/max
        concatenation is doing anything, and which residual stage
        backbone_trainable_blocks is actually unfreezing.
        """
        cfg = self.config
        h, w = self.source_spatial
        how = ("feature locations used directly (avg/max pooling would be the identity here)"
               if self.use_identity_tokens
               else f"avg+max pooled {h}x{w} -> {cfg.grid_size}x{cfg.grid_size}")
        backbone_label = cfg.backbone if self.backbone is not None else f"{cfg.backbone} (external)"
        print(f"[graph] {backbone_label}/{cfg.feature_stage} -> {h}x{w}x"
              f"{self._out_channels}; {cfg.grid_size**2} nodes; "
              f"visual token {self.visual_dim}D ({how})", flush=True)

        if self.duplicates_tokens:
            print("[graph] WARNING: the source map is already at the node resolution, so the "
                  "avg+max concatenation is [f || f] -- half the token carries no information. "
                  "Use --visual-token-mode auto unless reproducing a legacy run.", flush=True)

        if cfg.feature_stage == "layer4" and cfg.grid_size != self.source_spatial[0]:
            print(f"[graph] NOTE: token width depends on the grid here. At "
                  f"grid={cfg.grid_size} the tokens are avg+max ({self.visual_dim}D); at "
                  f"grid={h} they would be single-stage ({self._out_channels}D). A "
                  f"grid comparison across that boundary changes token width and aggregation "
                  f"as well as node count. For a clean resolution ablation use "
                  f"--feature-stage layer3, under which every grid coarser than "
                  f"{h}x{w} is avg+max at the same width.", flush=True)

        # Both diagnostics below inspect the internal backbone's own module
        # tree; with build_backbone=False there is no such tree to inspect
        # (the real, trained backbone lives outside this class entirely), so
        # they are skipped rather than raising on self.backbone being None.
        if self.backbone is not None and cfg.feature_stage == "layer3" and cfg.backbone_trainable_blocks != 0:
            n_blocks = len(list(self.backbone.features.children()))
            trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            print(f"[graph] NOTE: feature_stage=layer3, so the backbone ends at layer3 and "
                  f"--backbone-trainable-blocks={cfg.backbone_trainable_blocks} unfreezes the "
                  f"last {abs(cfg.backbone_trainable_blocks)} of {n_blocks} remaining blocks, "
                  f"i.e. layer3 rather than layer4 -- {trainable/1e6:.2f}M parameters against "
                  f"8.39M for the same flag under layer4. Fine-tuning depth is therefore NOT "
                  f"held fixed across feature_stage.", flush=True)

    @property
    def num_nodes(self) -> int:
        return self.config.grid_size * self.config.grid_size

    def extract_feature_map(self, images: torch.Tensor) -> torch.Tensor:
        if self.backbone is None:
            raise RuntimeError(
                "this GraphBuilder was constructed with build_backbone=False, so it has no "
                "internal network to run images through -- forward() must be called with "
                "feature_map=<externally computed feature map> instead of relying on this.")
        # eval() throughout keeps batch-norm statistics fixed; only requires_grad
        # (set in CNNFeatureExtractor) decides which blocks actually learn.
        self.backbone.eval()
        if self.config.freeze_backbone and self.config.backbone_trainable_blocks == 0:
            with torch.no_grad():
                return self.backbone(images)
        return self.backbone(images)

    def _grid_positions(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        coordinates = torch.linspace(0.0, 1.0, self.config.grid_size, device=device, dtype=dtype)
        rows, cols = torch.meshgrid(coordinates, coordinates, indexing="ij")
        return torch.stack([cols, rows], dim=-1).reshape(-1, 2)

    def _soft_region_scores(self, coverage: torch.Tensor) -> torch.Tensor:
        """Continuous core/boundary/surrounding scores per node, summing to 1.
        region_softness -> 0 makes the sigmoids sharp enough to reproduce the
        hard threshold+one-hot version almost exactly."""
        softness = max(self.config.region_softness, 1e-4)
        core_score = torch.sigmoid((coverage - self.config.core_threshold) / softness)
        surround_score = torch.sigmoid((self.config.surrounding_threshold - coverage) / softness)
        boundary_score = (1.0 - core_score - surround_score).clamp_min(0.0)
        regions = torch.stack([core_score, boundary_score, surround_score], dim=-1)
        return regions / regions.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def _region_features(
        self,
        lesion_masks: Optional[torch.Tensor],
        mask_available: Optional[torch.Tensor],
        mask_quality: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        shape = (batch_size, self.num_nodes, 3)
        # Every mode in RESIDUAL_MASK_MODES is deliberately treated exactly
        # like "none" here: their mask information never goes through
        # node_projector at all (see _continuous_mask_features /
        # _geometric_mask_features / forward(), which add it as a separate
        # post-projector residual instead), so the concatenated region block
        # must stay zero for the base node representation to match "none" --
        # injecting it here TOO would double-count the mask and break the
        # clean none/raw_residual/soft_residual/prob_geom_residual/
        # prob_geom_quality_residual ablation.
        if (not self.config.include_region_type
               or self.config.mask_mode in ("none",) + RESIDUAL_MASK_MODES
               or lesion_masks is None):
            return torch.zeros(shape, device=device, dtype=dtype)

        coverage = F.adaptive_avg_pool2d(
            lesion_masks.to(device=device, dtype=dtype),
            (self.config.grid_size, self.config.grid_size),
        ).flatten(1)

        if self.config.region_mode == "soft":
            regions = self._soft_region_scores(coverage)
        else:
            core = coverage >= self.config.core_threshold
            surrounding = coverage <= self.config.surrounding_threshold
            boundary = ~(core | surrounding)
            regions = torch.stack([core, boundary, surrounding], dim=-1).to(dtype)

        # A sample with no mask arrives as an all-zero lesion tensor (see
        # data_loader.py::SkinLesionDataset.__getitem__), so coverage is zero
        # everywhere and the thresholding above labels *every* node
        # "surrounding". That asserts "this image contains no lesion", which is
        # a different and stronger claim than "the lesion location is unknown",
        # and it is asserted precisely on the samples where segmentation failed
        # -- disproportionately, some demographic groups more than others.
        # hard_qc escapes this by multiplying through by mask_available below;
        # soft, whose learned gate is strictly positive, would otherwise pass
        # the false claim on to the encoder. Zero the block instead, so a
        # missing mask contributes no region signal in any mode.
        empty = coverage.sum(dim=-1) <= 0
        if empty.any():
            regions = regions * (~empty).to(dtype).view(-1, 1, 1)

        if self.config.mask_mode == "soft":
            # mask_available means "did a mask tensor actually load" (see
            # data_loader.py's SkinLesionDataset.__getitem__), so it stays a
            # meaningful "no mask at all" signal even under ignore_mask_qc=True.
            quality = mask_quality if mask_quality is not None else torch.ones(batch_size, device=device, dtype=dtype)
            availability = mask_available if mask_available is not None else torch.ones(batch_size, device=device, dtype=dtype)
            gate_input = torch.stack(
                [quality.to(device=device, dtype=dtype), availability.to(device=device, dtype=dtype)],
                dim=-1,
            )
            gate = torch.sigmoid(self.mask_gate(gate_input)).view(batch_size, 1, 1)
            regions = regions * gate
        elif mask_available is not None:
            # "raw" and "hard_qc" both gate on "does a mask exist at all"; the only
            # difference between them lives upstream in whether the loader's
            # ignore_mask_qc let a QC-failing mask through in the first place.
            available = mask_available.to(device=device, dtype=dtype).view(batch_size, 1, 1)
            regions = regions * available
        return regions

    def _build_token_inputs(
        self,
        feature_map: torch.Tensor,
        clinical: Optional[torch.Tensor],
        lesion_masks: Optional[torch.Tensor],
        mask_available: Optional[torch.Tensor],
        mask_quality: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (full node inputs, visual-only tokens).

        The second element is the block the KNN graph is built from when
        knn_feature_source="visual", so that topology depends on the image
        alone and not on clinical metadata, node position or mask mode.
        """
        if self.use_identity_tokens:
            # Source map already at the node resolution: adaptive average and
            # max pooling are both the identity here, so concatenating them
            # would produce [f || f]. Take the locations directly instead.
            tokens = feature_map.flatten(2).transpose(1, 2)
        else:
            avg_tokens = self.avg_pool(feature_map)
            max_tokens = self.max_pool(feature_map)
            tokens = torch.cat([avg_tokens, max_tokens], dim=1).flatten(2).transpose(1, 2)
        visual_tokens = tokens

        if self.clinical_encoder is not None:
            if clinical is None:
                raise ValueError("clinical tensor is required when clinical_dim > 0")
            clinical_feat = self.clinical_encoder(clinical)
            tokens = torch.cat(
                [tokens, clinical_feat[:, None, :].expand(-1, tokens.size(1), -1)],
                dim=-1,
            )

        if self.config.include_node_position:
            positions = self._grid_positions(tokens.device, tokens.dtype)
            tokens = torch.cat([tokens, positions.unsqueeze(0).expand(tokens.size(0), -1, -1)], dim=-1)

        if self.config.include_region_type:
            regions = self._region_features(
                lesion_masks,
                mask_available,
                mask_quality,
                tokens.size(0),
                tokens.device,
                tokens.dtype,
            )
            tokens = torch.cat([tokens, regions], dim=-1)
        return tokens, visual_tokens

    def _superpixel_labels(self, image: torch.Tensor) -> torch.Tensor:
        _require_skimage()
        rgb = (image.unsqueeze(0) * self.image_std + self.image_mean).clamp(0.0, 1.0)
        image_array = rgb.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        labels = slic(
            image_array,
            n_segments=self.config.superpixel_segments,
            compactness=self.config.superpixel_compactness,
            start_label=0,
            enforce_connectivity=False,
            channel_axis=-1,
        )
        label_tensor = torch.as_tensor(labels, dtype=torch.float32, device=image.device)[None, None]
        label_grid = F.interpolate(
            label_tensor,
            size=(self.config.grid_size, self.config.grid_size),
            mode="nearest",
        ).squeeze(0).squeeze(0).long()

        _, contiguous = torch.unique(label_grid, sorted=True, return_inverse=True)
        return contiguous.view_as(label_grid)

    def _typed_edges(
        self,
        x: torch.Tensor,
        spatial_edges: torch.Tensor,
        knn_source: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Spatial edges are left bidirectional and untouched; only the KNN
        family is oriented. ``knn_source`` is the representation similarity is
        measured on, defaulting to the full node state for legacy behaviour."""
        edge_groups = []
        edge_types = []
        if self.config.edge_mode in {"spatial", "spatial_knn"}:
            edge_groups.append(spatial_edges)
            edge_types.append(torch.zeros(spatial_edges.size(1), dtype=torch.long, device=x.device))
        if self.config.edge_mode in {"knn", "spatial_knn"}:
            source = x if knn_source is None else knn_source
            knn_edges = build_cosine_knn_edges(
                source, self.config.knn_k,
                legacy_direction=self.config.knn_direction == "query_to_neighbour",
            )
            edge_groups.append(knn_edges)
            edge_types.append(torch.ones(knn_edges.size(1), dtype=torch.long, device=x.device))

        if not edge_groups:
            empty_edges = torch.empty((2, 0), dtype=torch.long, device=x.device)
            empty_types = torch.empty((0,), dtype=torch.long, device=x.device)
            return empty_edges, empty_types
        return torch.cat(edge_groups, dim=1), torch.cat(edge_types, dim=0)

    def forward(
        self,
        images: torch.Tensor,
        clinical: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        sensitive: Optional[torch.Tensor] = None,
        lesion_masks: Optional[torch.Tensor] = None,
        mask_available: Optional[torch.Tensor] = None,
        mask_quality: Optional[torch.Tensor] = None,
        mask_quality_missing: Optional[torch.Tensor] = None,
        mask_prob: Optional[torch.Tensor] = None,
        mask_prob_available: Optional[torch.Tensor] = None,
        feature_map: Optional[torch.Tensor] = None,
    ):
        """feature_map lets a caller that already ran a backbone forward pass
        elsewhere (e.g. a ResNet50 shared with a separate CNN head) hand the
        result straight in, instead of this class running self.backbone(images)
        a second time on the same pixels. images is still required in that
        case for node_mode="superpixel", which segments the raw image rather
        than the feature map; grid mode never touches it once feature_map is
        given. Every existing caller that omits this argument gets the
        original behaviour exactly -- extract_feature_map(images) runs here as
        before -- so this is additive, not a change to any current call site.

        mask_prob is a real, continuous soft-segmentation probability map in
        [0, 1] (batch, 1, H, W), consulted ONLY by mask_mode in
        GEOMETRIC_RESIDUAL_MODES (see _geometric_mask_features); every other
        mode ignores it, so passing it alongside lesion_masks never changes
        their behaviour. mask_prob_available is that map's OWN per-sample
        availability flag -- independent of mask_available, which describes
        the binary lesion mask -- and is what gates the geometric residual
        when a real probability map is in use (mask_available still gates it
        in binary-mask fallback, i.e. when mask_prob is None).
        """
        _require_pyg()
        if feature_map is None:
            feature_map = self.extract_feature_map(images)
        token_inputs, visual_tokens = self._build_token_inputs(
            feature_map, clinical, lesion_masks, mask_available, mask_quality)
        data_list: List[Data] = []

        is_residual_mode = self.config.mask_mode in RESIDUAL_MASK_MODES
        is_geometric_mode = self.config.mask_mode in GEOMETRIC_RESIDUAL_MODES
        uses_quality_gate = self.config.mask_mode in QUALITY_WEIGHTED_RESIDUAL_MODES
        mask_embeddings_batch = availability_batch = quality_gate_batch = None
        base_node_norms: List[float] = []
        embedding_norms: List[float] = []
        delta_norms: List[float] = []
        if is_residual_mode:
            if self.config.node_mode != "grid":
                raise NotImplementedError(
                    f"mask_mode='{self.config.mask_mode}' is only implemented for "
                    "node_mode='grid' -- the residual is computed per grid node, and a "
                    "superpixel's aggregated node set has no fixed correspondence to that grid.")
            if is_geometric_mode:
                mask_features, availability_batch = self._geometric_mask_features(
                    mask_prob, mask_prob_available, lesion_masks, mask_available,
                    token_inputs.size(0), token_inputs.device, token_inputs.dtype)
                self.last_mean_pooled_probability = (
                    float(mask_features[..., self.config.mask_geometry_components.index("p")].mean())
                    if "p" in self.config.mask_geometry_components else None)
                self.last_mean_abs_signed_distance = (
                    float(mask_features[..., self.config.mask_geometry_components.index("d")].abs().mean())
                    if "d" in self.config.mask_geometry_components else None)
                self.last_mean_boundary_uncertainty = (
                    float(mask_features[..., self.config.mask_geometry_components.index("u")].mean())
                    if "u" in self.config.mask_geometry_components else None)
            else:
                mask_features, availability_batch = self._continuous_mask_features(
                    lesion_masks, mask_available, token_inputs.size(0), token_inputs.device, token_inputs.dtype)
            # One vectorised call over the whole batch rather than once per
            # sample inside the loop below -- mask_residual_encoder is a tiny
            # MLP, but a Python-level per-sample call would still be needless
            # overhead for a batch of this size.
            mask_embeddings_batch = self.mask_residual_encoder(mask_features)
            if uses_quality_gate:
                quality_gate_batch = self._soft_residual_quality_gate(
                    mask_quality, mask_quality_missing,
                    token_inputs.size(0), token_inputs.device, token_inputs.dtype)

        for idx in range(token_inputs.size(0)):
            if self.config.node_mode == "superpixel":
                label_grid = self._superpixel_labels(images[idx])
                flat_labels = label_grid.flatten()
                num_superpixels = int(flat_labels.max().item()) + 1
                counts = torch.bincount(flat_labels, minlength=num_superpixels).to(token_inputs.dtype).unsqueeze(-1)
                aggregated = token_inputs[idx].new_zeros((num_superpixels, token_inputs.size(-1)))
                aggregated.index_add_(0, flat_labels, token_inputs[idx])
                node_inputs = aggregated / counts.clamp_min(1.0)
                # The visual block must be pooled the same way, or the KNN graph
                # would be built over a different node set than the features.
                visual_agg = visual_tokens[idx].new_zeros((num_superpixels, visual_tokens.size(-1)))
                visual_agg.index_add_(0, flat_labels, visual_tokens[idx])
                node_visual = visual_agg / counts.clamp_min(1.0)
                spatial_edges = build_label_spatial_edges(label_grid, self.config.spatial_connectivity)
            else:
                node_inputs = token_inputs[idx]
                node_visual = visual_tokens[idx]
                spatial_edges = build_grid_spatial_edges(
                    self.config.grid_size,
                    self.config.spatial_connectivity,
                    node_inputs.device,
                )

            x = self.node_projector(node_inputs)
            if is_residual_mode:
                base_node_norms.append(float(x.detach().norm(dim=-1).mean()))
                beta = torch.sigmoid(self.mask_fusion_logit)
                embedding = mask_embeddings_batch[idx]
                embedding_norms.append(float(embedding.detach().norm(dim=-1).mean()))
                # availability_batch[idx] is exactly 0 for a sample with no
                # mask, so this term is exactly 0 regardless of what the
                # encoder produced for it -- see _continuous_mask_features's /
                # _geometric_mask_features's docstrings for why that must not
                # rely on the encoder's own zero-initialisation alone. Within
                # each residual family, the quality-weighted mode additionally
                # multiplies by the quality gate; its unweighted sibling never
                # does -- this is the ONLY line where either pair differs.
                gate = availability_batch[idx]
                if uses_quality_gate:
                    gate = gate * quality_gate_batch[idx]
                residual = beta * gate * embedding
                delta_norms.append(float(residual.detach().norm(dim=-1).mean()))
                x = x + residual
            knn_source = node_visual if self.config.knn_feature_source == "visual" else x
            edge_index, edge_type = self._typed_edges(x, spatial_edges, knn_source)
            data = Data(
                x=x,
                edge_index=edge_index,
                edge_type=edge_type,
                edge_attr=F.one_hot(edge_type, num_classes=2).to(x.dtype),
            )
            if labels is not None:
                data.y = labels[idx].view(1)
            if sensitive is not None:
                data.sensitive = sensitive[idx].view(1)
            data_list.append(data)

        if is_residual_mode:
            # Exposed for train_cnn_vig_hybrid.py's per-epoch diagnostics --
            # forward()'s return type is a PyG Batch with an established
            # contract every existing caller (train_prune.py included) relies
            # on, so these are instance attributes rather than additional
            # return values.
            self.last_mask_beta = float(torch.sigmoid(self.mask_fusion_logit).item())
            self.last_mean_mask_embedding_norm = (
                sum(embedding_norms) / len(embedding_norms) if embedding_norms else 0.0)
            self.last_mean_effective_mask_delta_norm = (
                sum(delta_norms) / len(delta_norms) if delta_norms else 0.0)
            self.last_mean_base_node_norm = (
                sum(base_node_norms) / len(base_node_norms) if base_node_norms else 0.0)
            self.last_loaded_mask_fraction = float(availability_batch.mean().item())
            if uses_quality_gate:
                self.last_mean_mask_quality = float(quality_gate_batch.mean().item())
                self.last_median_mask_quality = float(quality_gate_batch.median().item())
                # effective_quality_gate = mask_available * mask_quality (point 15) --
                # quality_gate_batch here is already mask_quality_missing-corrected
                # (see _soft_residual_quality_gate), availability_batch is
                # mask_available itself.
                self.last_mean_effective_quality_gate = float(
                    (availability_batch * quality_gate_batch).mean().item())

        return Batch.from_data_list(data_list)
