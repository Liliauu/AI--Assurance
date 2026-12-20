"""ResNet-50 backbone with a residual graph head reused from the mask-aware
ViG line, not the GATv2 hybrid.

    Image_320 -> shared ResNet50 -> F --+--> GAP -> cnn_head -----------> z_cnn
                                         \\-> mask-aware GraphBuilder
                                              -> ViGEncoder -----------> z_vig

    z_fused = z_cnn + alpha * z_vig,   alpha = sigmoid(a), alpha(init) = 0.05

This is an extension of graph_builder.py / models/vig_encoder.py -- the same
mask-mode handling (none/raw/hard_qc/soft), lesion-relative region features,
visual-token cosine KNN and MaxRelativeGraphConv encoder used by
train_prune.py's ViGNN runs -- wired onto a ResNet-50 trunk shared with a CNN
head, rather than models/cnn_gnn_hybrid.py's GATv2 graph branch. Neither
graph_builder.py nor models/vig_encoder.py has its mask, KNN or ViG logic
touched; the only change graph_builder.py needed was additive
(GraphBuilder.forward(..., feature_map=...) and the build_backbone=False
construction path), verified not to alter train_prune.py's existing
behaviour: the same input produces byte-identical output with and without
the new keyword.

ONE real ResNet50, not two. GraphBuilder normally builds its own internal
CNNFeatureExtractor -- a flat nn.Sequential of torchvision's raw children,
whose parameter names (0.weight, 1.weight, ...) have no relationship to
ResNet50Classifier's stem/layer1..layer4 naming, so a trained CNN checkpoint
cannot be loaded into it. Building one anyway (as an earlier version of this
file did) would leave a second, never-called, gradient-free ResNet50 sitting
in memory. Passing build_backbone=False here removes it from existence
rather than merely from the forward pass: GraphBuilder.backbone is None, its
graph_builder.parameters() contains no backbone tensor at all, and there is
therefore no way for it to end up in an optimiser group by accident. The one
real backbone is this class's own named stem/layer1-4 (identical layout to
models/cnn_gnn_hybrid.py::CNNGraphHybrid, so the same load_cnn_branch-style
transfer works unchanged); its feature map is computed once and handed to
both branches.

Native resolution, not the old 7x7. The strong CNN checkpoint this hybrid
initialises from was trained at 320x320, where ResNet-50's layer4 output is
exactly (not approximately) 10x10x2048 -- verified directly, not assumed:
stem->80x80, layer1->80x80, layer2->40x40, layer3->20x20, layer4->10x10, at
320 = 32*10 with no rounding. grid_size is therefore set to 10 (not the old
ResNet18-224 line's 7), which GraphBuilder's own existing
grid_size == source_resolution check turns into identity tokens (no avg/max
pooling) automatically -- the same mechanism that already gave the mask-
research ViGNN its native 7x7 tokens at 224px, unmodified, now producing 100
native tokens at 2048D instead of 49 at 512D. Region features
(_region_features), spatial grid edges and the KNN graph all key off this
same self.config.grid_size internally, so all three are already computed at
10x10 with no separate change.

No clinical/demographic vector is fed to either branch: clinical_dim=0.
train_prune.py's own default feeds age/sex/site into the graph nodes; this
experiment does not, so sex and every other grouping variable this project
cares about are available for post-hoc evaluation only, exactly as in
models/cnn_gnn_hybrid.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

from graph_builder import GraphBuildConfig, GraphBuilder
from models.vig_encoder import ViGConfig, ViGEncoder

# Verified once, directly (see module docstring), not assumed: ResNet-50's
# layer4 output at exactly this input size. Recomputed at construction time
# below as a live assertion, so a future torchvision change that altered
# this would fail loudly here rather than silently mis-size the graph.
NATIVE_IMG_SIZE = 320
NATIVE_GRID = 10
NATIVE_CHANNELS = 2048


@dataclass
class CNNViGHybridConfig:
    num_classes: int = 8
    img_size: int = NATIVE_IMG_SIZE
    dropout: float = 0.30            # cnn_head dropout, matches ResNet50Classifier

    # --- graph branch: graph_builder.py / models/vig_encoder.py defaults,
    # carried over from the mask-research ViGNN line rather than re-chosen,
    # so this is an extension of it and not a fresh design. grid_size is the
    # one geometry field NOT carried over (was 7, for ResNet18/224) -- see
    # module docstring for why 10 is the correct native value at 320px. ---
    grid_size: int = NATIVE_GRID
    knn_k: int = 4
    node_dim: int = 256
    hidden_dim: int = 256
    vig_depth: int = 4
    vig_dropout: float = 0.1
    edge_gate: str = "residual"
    knn_feature_source: str = "visual"
    knn_direction: str = "neighbour_to_query"
    visual_token_mode: str = "auto"
    node_mode: str = "grid"
    edge_mode: str = "spatial_knn"
    spatial_connectivity: int = 4
    include_node_position: bool = True
    include_region_type: bool = True
    core_threshold: float = 0.67
    surrounding_threshold: float = 0.05
    region_mode: str = "hard"
    region_softness: float = 0.05
    # none | raw | hard_qc | soft | raw_residual | soft_residual |
    # prob_geom_residual | prob_geom_quality_residual | prob_geom_quality_roi_dual
    mask_mode: str = "none"
    use_graph_conv: bool = True      # False = FFN-only, no-message-passing control

    fusion_logit_init: float = -2.944  # sigmoid(-2.944) = 0.05 to 4 significant figures
    mask_residual_version: int = 2   # see graph_builder.py::GraphBuildConfig.mask_residual_version
    # prob_geom_residual/prob_geom_quality_residual only -- see
    # graph_builder.py::GraphBuildConfig.mask_geometry_components/_version.
    mask_geometry_components: str = "pdu"
    mask_geometry_version: int = 1
    # mask_mode="prob_geom_quality_roi_dual" only. NOT a new graph_builder.py
    # mask_mode: this wrapper builds its internal GraphBuilder with
    # mask_mode="prob_geom_quality_residual" unchanged (see __init__) and adds
    # a second, mask-bbox-cropped RGB view processed by the SAME backbone/
    # cnn_head, fused as a small per-class residual correction. roi_scale is
    # the square-crop expansion factor around the lesion bounding box (1.25 =
    # 25% extra context); roi_gate_bound bounds |gamma| so the ROI branch can
    # only ever correct the existing prediction, never dominate it.
    roi_scale: float = 1.25
    roi_gate_bound: float = 0.25


class CNNViGHybrid(nn.Module):
    def __init__(self, cfg: CNNViGHybridConfig, pretrained: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        net = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.cnn_head = nn.Sequential(
            nn.Dropout(cfg.dropout), nn.Linear(NATIVE_CHANNELS, cfg.num_classes))

        # Live check, not a comment: if this ever fails, the hard-coded
        # NATIVE_GRID/NATIVE_CHANNELS above no longer describe this backbone
        # at this image size, and graph construction below would silently
        # size itself wrong rather than fail here where the cause is obvious.
        with torch.no_grad():
            probe = self.features(torch.zeros(1, 3, cfg.img_size, cfg.img_size))
        actual_hw, actual_c = tuple(probe.shape[-2:]), probe.shape[1]
        if actual_hw != (cfg.grid_size, cfg.grid_size) or actual_c != NATIVE_CHANNELS:
            raise RuntimeError(
                f"ResNet50 layer4 at {cfg.img_size}px produced {actual_c}x{actual_hw[0]}x"
                f"{actual_hw[1]}, but this config expects {NATIVE_CHANNELS}x{cfg.grid_size}x"
                f"{cfg.grid_size}. img_size and grid_size must describe the same real geometry.")

        # "prob_geom_quality_roi_dual" is NOT a new graph_builder.py mask_mode:
        # it reuses "prob_geom_quality_residual"'s graph representation
        # completely unchanged (same node features, same KNN topology, same
        # mask_residual_encoder/beta) and adds a second RGB view fused at the
        # logits level, outside the graph entirely. Passing "prob_geom_
        # quality_residual" here rather than cfg.mask_mode literally is what
        # makes graph_builder.py require zero changes for this feature.
        self.is_roi_dual = cfg.mask_mode == "prob_geom_quality_roi_dual"
        graph_mask_mode = "prob_geom_quality_residual" if self.is_roi_dual else cfg.mask_mode

        graph_cfg = GraphBuildConfig(
            backbone="resnet50",                 # label only; build_backbone=False below
            build_backbone=False,                # no internal ResNet50 at all -- see module docstring
            external_feature_dim=NATIVE_CHANNELS,
            external_source_hw=(cfg.grid_size, cfg.grid_size),
            feature_stage="layer4", input_size=cfg.img_size,
            visual_token_mode=cfg.visual_token_mode,
            knn_feature_source=cfg.knn_feature_source, knn_direction=cfg.knn_direction,
            grid_size=cfg.grid_size, knn_k=cfg.knn_k, node_dim=cfg.node_dim,
            clinical_dim=0, node_mode=cfg.node_mode, edge_mode=cfg.edge_mode,
            spatial_connectivity=cfg.spatial_connectivity,
            include_node_position=cfg.include_node_position,
            include_region_type=cfg.include_region_type,
            core_threshold=cfg.core_threshold, surrounding_threshold=cfg.surrounding_threshold,
            mask_mode=graph_mask_mode, region_mode=cfg.region_mode,
            region_softness=cfg.region_softness,
            mask_residual_version=cfg.mask_residual_version,
            mask_geometry_components=cfg.mask_geometry_components,
            mask_geometry_version=cfg.mask_geometry_version,
        )
        self.graph_builder = GraphBuilder(graph_cfg)
        assert self.graph_builder.backbone is None, \
            "build_backbone=False must leave GraphBuilder with no internal network"
        assert self.graph_builder.use_identity_tokens, \
            "grid_size must equal the native source resolution -- no pooling was intended here"

        self.vig = ViGEncoder(ViGConfig(
            in_dim=cfg.node_dim, hidden_dim=cfg.hidden_dim, num_classes=cfg.num_classes,
            depth=cfg.vig_depth, dropout=cfg.vig_dropout, num_edge_types=2,
            use_graph_conv=cfg.use_graph_conv, edge_gate=cfg.edge_gate,
        ))
        self.fusion_logit = nn.Parameter(torch.tensor(float(cfg.fusion_logit_init)))

        # ROI dual-view residual gate: one scalar per class, zero-initialised
        # so gamma = roi_gate_bound*tanh(g) == 0 and z_final == z_existing
        # EXACTLY at construction (see forward()). None for every other mode
        # -- not a zero-valued tensor -- so accidentally reading it elsewhere
        # fails loudly instead of silently contributing nothing.
        self.roi_fusion_logit = (nn.Parameter(torch.zeros(cfg.num_classes))
                                 if self.is_roi_dual else None)
        self.roi_gate_bound_value = float(cfg.roi_gate_bound)

    # ---- freezing schedule and BN policy, mirroring CNNGraphHybrid exactly ----
    def train(self, mode: bool = True):
        """BatchNorm never re-enters training mode -- overridden rather than
        set once, so a later model.train() cannot re-enable it (see
        CNNGraphHybrid for the same argument in full). There is only one
        backbone's worth of BatchNorm now (GraphBuilder carries none of its
        own, having no internal network), so this sweeps self.stem/layer1-4
        only, not a duplicate copy.
        """
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self

    @property
    def config(self) -> CNNViGHybridConfig:
        return self.cfg

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.fusion_logit)

    def features(self, image: torch.Tensor) -> torch.Tensor:
        x = self.stem(image)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        return x

    def _forward_cnn(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(feature_map, cnn_logits) for one RGB view through the shared
        backbone + cnn_head. Pure extraction of what forward() already did
        inline for the full image -- verified byte-identical to the
        pre-refactor inline version (see scripts/test_roi_dual_view.py) -- so
        the ROI view can reuse the exact same weights via a second call
        without a second module or any duplicated logic.
        """
        fmap = self.features(image)
        logits = self.cnn_head(torch.flatten(self.pool(fmap), 1))
        return fmap, logits

    def forward(self, image: torch.Tensor, clinical: Optional[torch.Tensor] = None,
               lesion_masks: Optional[torch.Tensor] = None,
               mask_available: Optional[torch.Tensor] = None,
               mask_quality: Optional[torch.Tensor] = None,
               mask_quality_missing: Optional[torch.Tensor] = None,
               mask_prob: Optional[torch.Tensor] = None,
               mask_prob_available: Optional[torch.Tensor] = None,
               roi_image: Optional[torch.Tensor] = None,
               roi_available: Optional[torch.Tensor] = None,
               roi_crop_area_ratio: Optional[torch.Tensor] = None,
               mask_qc_pass: Optional[torch.Tensor] = None):
        fmap, cnn_logits = self._forward_cnn(image)        # the ONLY full-image ResNet50 pass

        batch = self.graph_builder(
            image,                                         # unused (build_backbone=False, grid mode);
            clinical=clinical, lesion_masks=lesion_masks,   # kept as a positional arg only because
            mask_available=mask_available, mask_quality=mask_quality,  # GraphBuilder.forward requires it
            mask_quality_missing=mask_quality_missing,      # mask_mode="soft_residual" only
            mask_prob=mask_prob,                            # mask_mode in GEOMETRIC_RESIDUAL_MODES only
            mask_prob_available=mask_prob_available,        # ditto -- the prob map's OWN availability
            feature_map=fmap,                               # this is what actually gets used
        )
        vig_out = self.vig(batch)
        vig_logits = vig_out["logits"]

        alpha = self.alpha
        existing_logits = cnn_logits + alpha * vig_logits   # z_existing -- unchanged from every other mode

        out = {"logits": existing_logits, "cnn_logits": cnn_logits, "vig_logits": vig_logits,
              "alpha": alpha, "node_embeddings": vig_out["node_embeddings"],
              "existing_logits": existing_logits}

        if self.is_roi_dual:
            roi_gamma = self.roi_gate_bound_value * torch.tanh(self.roi_fusion_logit)   # (num_classes,)
            out["roi_gamma"] = roi_gamma
            if roi_image is not None:
                # A second real forward pass through the SAME backbone/head --
                # not a second network -- on the mask-bbox-cropped view (see
                # data_loader.py's ROI cropping, done at ORIGINAL resolution
                # before either view is resized to img_size).
                _, roi_logits = self._forward_cnn(roi_image)
                out["roi_logits"] = roi_logits

                # a_QC: the ROI is used as a SELECTIVE residual refinement,
                # not an unconditional second view -- z_final == z_existing
                # exactly whenever the mask is missing, its bbox/crop is
                # empty or invalid (roi_available=False), OR it fails the
                # project's EXISTING mask QC verdict (mask_qc_pass=False,
                # data_loader.py -- the same _qc_disallows_mask definition
                # every other mask_mode already uses, no new QC rule).
                # ignore_mask_qc=True (set for this mode) still loads a QC-
                # failing mask for the quality-weighted graph residual and
                # for descriptive ROI diagnostics, but it must not be trusted
                # as a localisation instruction for this fusion gate.
                avail_bool = (roi_available.bool() if roi_available is not None
                             else torch.zeros(existing_logits.size(0), dtype=torch.bool,
                                             device=existing_logits.device))
                qc_pass_bool = (mask_qc_pass.bool() if mask_qc_pass is not None
                                else torch.zeros(existing_logits.size(0), dtype=torch.bool,
                                                device=existing_logits.device))
                a_qc = (avail_bool & qc_pass_bool).to(existing_logits.dtype)
                out["roi_available"] = avail_bool.to(existing_logits.dtype)
                out["roi_qc_pass"] = qc_pass_bool.to(existing_logits.dtype)
                out["roi_a_qc"] = a_qc

                if mask_quality is not None:
                    q = mask_quality.clamp(0.0, 1.0).to(existing_logits.dtype)
                    if mask_quality_missing is not None:
                        # data_loader.py's _mask_quality fallback can leave a
                        # literal NaN in mask_quality for a row whose quality
                        # column value was missing/unparseable on a numeric-
                        # dtype column (existing, independent behaviour --
                        # not something this mode changes). graph_builder.py's
                        # own quality gate already guards against this via
                        # mask_quality_missing; torch.where does the same here
                        # -- NOT `a_qc * q`, since 0 * nan is nan, not 0, and
                        # would otherwise poison the whole batch's loss even
                        # though a_qc is already 0 for that row.
                        q = torch.where(mask_quality_missing, torch.zeros_like(q), q)
                else:
                    q = torch.ones(existing_logits.size(0), device=existing_logits.device)

                # g_zoom = 1 - sqrt(r), r = roi_crop_area_ratio (data_loader.py)
                # clamped to [0, 1] -- a DETERMINISTIC, geometry-only signal,
                # not a trainable parameter: r=1 (the final crop IS the full
                # image, no real zoom at all) -> g_zoom=0 exactly, regardless
                # of a_qc/q/gamma; a tight crop (r->0) -> g_zoom->1. This is
                # what turns the ROI branch off for the >55% of masks a real-
                # data audit found already crop to (near-)the full image, on
                # top of the QC gate above.
                if roi_crop_area_ratio is not None:
                    # roi_crop_area_ratio is NaN exactly when roi_available is
                    # False (data_loader.py) -- avail_bool already zeroes a_qc
                    # for those rows, but 0 * nan is nan, not 0, so
                    # torch.where discards the NaN branch entirely instead of
                    # letting it multiply through (same pattern as q above).
                    r_raw = roi_crop_area_ratio.to(existing_logits.dtype)
                    r = torch.where(avail_bool, r_raw, torch.zeros_like(r_raw)).clamp(0.0, 1.0)
                else:
                    r = torch.ones(existing_logits.size(0), device=existing_logits.device)
                g_zoom = 1.0 - torch.sqrt(r)
                out["roi_zoom_gate"] = g_zoom

                gate = a_qc * q * g_zoom
                out["roi_effective_gate"] = gate
                # stopgrad on cnn_logits inside the delta only: the ROI branch
                # is meant to correct the existing prediction where zooming in
                # changes the classifier's evidence, not to receive gradient
                # from moving cnn_logits itself (which stays exactly as used
                # in existing_logits above, ungated).
                delta = gate.unsqueeze(-1) * roi_gamma.unsqueeze(0) * (roi_logits - cnn_logits.detach())
                out["roi_delta"] = delta
                out["logits"] = existing_logits + delta
        return out

    def load_cnn_branch(self, state_dict: dict) -> dict:
        """Initialise stem/layers/cnn_head from a trained ResNet50Classifier.

        Identical remapping to CNNGraphHybrid.load_cnn_branch: only the
        classifier's key prefix (`head.` -> `cnn_head.`) differs between the
        two state dicts; stem/layer1..4 already match by name.
        """
        remapped = {}
        for k, v in state_dict.items():
            if k.startswith("head."):
                remapped["cnn_head." + k[len("head."):]] = v
            else:
                remapped[k] = v
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        return {"missing": list(missing), "unexpected": list(unexpected),
                "transferred": len(remapped) - len(unexpected)}
