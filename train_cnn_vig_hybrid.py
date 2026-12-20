"""
Train the ResNet-50 + mask-aware ViG hybrid (models/cnn_vig_hybrid.py).

This file owns the training loop only. The backbone, the mask-aware graph
construction (graph_builder.py) and the ViG encoder (models/vig_encoder.py)
all live in models/cnn_vig_hybrid.py, so training and evaluation traverse
exactly the same forward pass; nothing here rebuilds a graph or a
message-passing layer. train_prune.py is not imported and not modified: this
is a second, independent training script for a second, independent model,
sharing only data_loader.py's dataset/dataloader plumbing.

The model is image-only from the classifier's point of view: sex is read by
the loader purely so that a checkpoint's sex_to_index is recorded, and is
never part of clinical_cols (empty, matching CNNViGHybridConfig's
clinical_dim=0). No sensitive attribute is fed to either branch.

Training runs in two phases, mirroring train_hybrid.py's repaired
warmup/joint design (see that file's module docstring for the full incident
this pattern was built to avoid: unfreezing a pretrained trunk into a
schedule that had already ramped near its peak LR). The two phases here are
narrower than train_hybrid.py's, per this model's own specification:

  Phase "vig_warmup" (--vig-warmup-epochs, default 4): stem, layer1-4,
  cnn_head and fusion_logit (alpha) are frozen. Only graph_builder's own
  parameters (node projection / mask gating -- NOT a backbone, it has none,
  see models/cnn_vig_hybrid.py) and the ViGEncoder train. alpha stays fixed
  at its initial value (sigmoid(-2.944) = 0.05) throughout this phase.

  Phase "joint": stem, layer1, layer2, layer3 and cnn_head stay frozen for
  the rest of the run -- the pretrained CNN is a performance floor, not
  something this run retrains. Only layer4, the graph/ViG branch and
  fusion_logit become trainable, each in its own fresh optimizer group at a
  conservative LR (see LR_JOINT_* below); the graph/ViG group keeps the same
  LR it had in warmup, since nothing about how it should learn changes at
  the transition. A fresh optimizer + a linear-ramp-then-cosine scheduler are
  built at the transition, exactly as in train_hybrid.py's
  build_joint_optimizer_and_scheduler, so layer4 and fusion_logit cannot
  inherit a stale near-peak rate from a phase they were not part of.

    python train_cnn_vig_hybrid.py \
        --metadata-csv data/processed/isic2019/split_v6_fov/train.csv \
        --val-csv      data/processed/isic2019/split_v6_fov/val.csv \
        --image-dir    data/raw/isic2019/train_images/ISIC_2019_Training_Input \
        --image-id-col image --label-col label --age-col age_approx \
        --mask-col mask_path --mask-mode none \
        --init-from outputs/cnn_performance/resnet50_320_seed42/best.pt \
        --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from data_loader import DataConfig, SkinLesionDataset, make_dataloader, lesion_roi_box
from evaluate_uq import (classification_metrics, build_merged_label_mapping,
                         merge_predicted_probabilities, SEVEN_CLASS_MERGE_MAP)
from graph_builder import (
    GEOMETRIC_RESIDUAL_MODES, QUALITY_WEIGHTED_RESIDUAL_MODES, RESIDUAL_MASK_MODES,
)
from models.cnn_vig_hybrid import CNNViGHybrid, CNNViGHybridConfig

# Joint-phase LRs: conservative by explicit instruction -- NOT the old
# GATv2 hybrid prototype's fusion-gate LR of 1e-3, which (see
# train_hybrid.py) was diagnosed as the mechanism behind a joint-training
# collapse. layer4 sits at the low end of the suggested 1e-6-3e-6 band;
# fusion_logit is kept below the graph/ViG branch's own LR, not above it --
# alpha moving quickly was exactly the earlier failure mode.
LR_VIG_WARMUP = 3e-4
LR_JOINT_LAYER4 = 2e-6
LR_JOINT_VIG = 1e-4
LR_JOINT_FUSION = 5e-5
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
VIG_LOSS_WEIGHT = 0.2

# How far below the pretrained checkpoint's own (pre-training) validation
# macro-F1 the CNN branch may drift before the per-epoch log calls it out.
# Diagnostic only -- this never stops training, it only makes a silent
# performance-floor breach visible in the log instead of only in hindsight
# from history.csv.
CNN_DEGRADATION_WARNING_THRESHOLD = 0.05

HISTORY_FIELDS = [
    "epoch", "phase",
    "train_total_loss", "train_fused_loss", "train_vig_loss",
    "val_accuracy", "val_balanced_accuracy", "val_fused_macro_f1",
    "val_cnn_macro_f1", "val_vig_macro_f1", "delta_f1_fused_minus_cnn",
    # Secondary 7-class view (AK+SCC -> AKIEC, SEVEN_CLASS_MERGE_MAP) of the
    # SAME predictions as the native val_* columns above -- always computed,
    # every mask_mode, never fed back into training or best.pt's own
    # (native, C-class) selection criterion. See build_merged_label_mapping.
    "val_accuracy_7class", "val_balanced_accuracy_7class",
    "val_fused_macro_f1_7class", "val_cnn_macro_f1_7class", "val_vig_macro_f1_7class",
    "alpha",
    "vig_gradient_norm", "layer4_gradient_norm",
    "lr_layer4", "lr_vig", "lr_fusion_gate",
    # mask_mode in RESIDUAL_MASK_MODES only -- NaN for none/raw/hard_qc/soft.
    # mask_beta is sigmoid(mask_fusion_logit) (starts at 0.05, like alpha);
    # norms are last-training-batch snapshots (same convention as
    # vig_gradient_norm/layer4_gradient_norm above), so a ratio close to 0
    # early on is a structural fact (zero-initialised encoder) rather than
    # something to diagnose, and is worth watching climb as the branch learns.
    "mask_beta", "mean_mask_embedding_norm", "mean_effective_mask_delta_norm",
    "mean_base_node_norm", "mask_delta_base_ratio", "loaded_mask_fraction",
    # mask_mode in QUALITY_WEIGHTED_RESIDUAL_MODES only ("soft_residual",
    # "prob_geom_quality_residual") -- NaN for every other mode, including
    # each one's unweighted sibling, which never reads mask_quality at all
    # by construction.
    "mean_mask_quality", "median_mask_quality", "mean_effective_quality_gate",
    # mask_mode in ("prob_geom_residual", "prob_geom_quality_residual") only --
    # NaN everywhere else, including raw_residual/soft_residual. Components
    # absent from --mask-geometry-components are NaN even within these modes
    # (e.g. mean_boundary_uncertainty is NaN under --mask-geometry-components
    # pd). used_binary_geometry_fallback is 1.0 when this batch ran the p/d/u
    # geometry on the binary lesion mask because no --mask-prob-col was
    # configured (see graph_builder.py's warning) -- 0.0 when a real
    # probability map was used, NaN for every other mask_mode.
    "mean_pooled_lesion_probability", "mean_abs_signed_distance",
    "mean_boundary_uncertainty", "used_binary_geometry_fallback",
    # mask_mode == "prob_geom_quality_roi_dual" only -- NaN everywhere else,
    # since this is the sole mode that runs a second (ROI) forward pass
    # through the shared ResNet50. val_existing_fused_macro_f1 is z_existing
    # (cnn + alpha*vig, WITHOUT the ROI residual); val_fused_macro_f1 above
    # is z_final (WITH it). delta_roi = val_fused_macro_f1 -
    # val_existing_fused_macro_f1 is the one number this whole experiment
    # exists to produce. mean/max_abs_roi_gamma and roi_gamma_per_class are
    # the learned per-class ROI gate (0.25*tanh(g), exactly 0 at init by
    # construction, recomputed directly from the current model parameters --
    # same convention as `alpha` above, not a batch-dependent statistic).
    # roi_gamma_per_class is a ";"-joined string (one float per class, in
    # label_to_index order) rather than one CSV column per class, since
    # num_classes is not fixed across runs.
    "val_existing_fused_macro_f1", "val_roi_macro_f1", "delta_roi",
    "roi_available_fraction", "mean_roi_gamma", "max_abs_roi_gamma",
    "roi_gamma_per_class",
    # mask_mode == "prob_geom_quality_roi_dual" only, and only over rows where
    # roi_available is True (a row with no mask contributes to neither
    # subgroup) -- EVALUATION-ONLY diagnostic (see evaluate()'s docstring):
    # splits val performance by each row's roi_crop_area_ratio -- the FINAL
    # square+roi_scale-expanded+boundary-clamped crop's area/image area, NOT
    # the lesion's raw bbox ratio, since a modest raw bbox can still expand
    # into a near-full-image crop -- (--roi-degenerate-threshold, default
    # 0.8) into "degenerate" (crop_area_ratio >= threshold, i.e. close to the
    # full image) vs "normal", so delta_roi_normal can be read separately
    # from the pooled delta_roi above, which a real-data audit showed is
    # otherwise diluted by rows that were barely zoomed in at all. Never fed
    # back into training/gradients.
    "n_roi_degenerate", "n_roi_normal",
    "fused_macro_f1_degenerate_roi", "existing_macro_f1_degenerate_roi", "delta_roi_degenerate",
    "fused_macro_f1_normal_roi", "existing_macro_f1_normal_roi", "delta_roi_normal",
    # mask_mode == "prob_geom_quality_roi_dual" only. The ROI fusion gate is
    # a_QC * q * g_zoom (see models/cnn_vig_hybrid.py::forward) -- a_QC is 1
    # only when roi_available AND the row's mask passes the project's
    # EXISTING QC verdict (mask_qc_pass, data_loader.py, reusing
    # _qc_disallows_mask -- not a new rule); g_zoom = 1-sqrt(roi_crop_area_
    # ratio) is a deterministic, non-trainable geometry signal (0 for a
    # full-image crop). roi_qc_pass_fraction/mean_g_zoom/etc. are reported
    # over ALL roi_available rows AND separately per degenerate/normal
    # subgroup (the SAME reporting-only split as above) -- this split is
    # descriptive only and never gates the model or selects checkpoints
    # (see main()'s best_f1, which keys on the overall val_fused_macro_f1).
    "roi_qc_pass_fraction", "mean_g_zoom", "median_g_zoom",
    "frac_g_zoom_zero", "frac_g_zoom_positive", "mean_effective_roi_gate",
    "mean_g_zoom_degenerate", "median_g_zoom_degenerate",
    "frac_g_zoom_zero_degenerate", "frac_g_zoom_positive_degenerate",
    "mean_effective_roi_gate_degenerate",
    "mean_g_zoom_normal", "median_g_zoom_normal",
    "frac_g_zoom_zero_normal", "frac_g_zoom_positive_normal",
    "mean_effective_roi_gate_normal",
    "epoch_seconds",
]


def set_global_seed(seed: int) -> None:
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_scheduler(optimizer, epochs: int, warmup: int) -> LambdaLR:
    def factor(epoch: int) -> float:
        if warmup and epoch < warmup:
            return (epoch + 1) / warmup
        span = max(epochs - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup + 1) / span))
    return LambdaLR(optimizer, factor)


def build_joint_scheduler(optimizer, total_epochs: int, joint_warmup: int) -> LambdaLR:
    """Linear ramp from 1/3 to full LR over joint_warmup epochs, then cosine
    decay. See train_hybrid.py's function of the same name for the full
    argument; reused unchanged here because the mechanism it fixes (a
    just-unfrozen parameter inheriting a stale, near-peak LR from a schedule
    built for a phase it was not part of) applies identically to this model's
    layer4 and fusion_logit.
    """
    def factor(step: int) -> float:
        if joint_warmup > 1 and step < joint_warmup:
            return (1.0 / 3.0) + (2.0 / 3.0) * step / (joint_warmup - 1)
        span = max(total_epochs - joint_warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * (step - joint_warmup + 1) / span))
    return LambdaLR(optimizer, factor)


def data_config(csv_path: str, args, augment: bool) -> DataConfig:
    return DataConfig(
        metadata_csv=csv_path, image_dir=args.image_dir,
        label_col=args.label_col, image_id_col=args.image_id_col,
        clinical_cols=(),            # neither branch sees clinical/demographic features
        sensitive_col=None,
        ita_col=None, age_col=args.age_col,
        sex_col=args.sex_col,        # grouping variable only, recorded not fed to the model
        mask_col=args.mask_col, mask_dir=args.mask_dir,
        mask_quality_col=args.mask_quality_col,
        ignore_mask_qc=args.ignore_mask_qc,
        # getattr, not args.mask_prob_col: a caller constructing a minimal
        # stand-in for args (e.g. scripts/test_raw_residual_pipeline.py) that
        # predates --mask-prob-col should not have to know about it -- None
        # reproduces the exact pre-existing behaviour (no probability map).
        mask_prob_col=getattr(args, "mask_prob_col", None),
        mask_prob_dir=getattr(args, "mask_prob_dir", None),
        include_roi=getattr(args, "mask_mode", None) == "prob_geom_quality_roi_dual",
        roi_scale=getattr(args, "roi_scale", 1.25),
        img_size=args.img_size, augment=augment,
        augmentation_profile="legacy", compute_ita_if_missing=False)


# ---------------------------------------------------------------------------
# Checkpoint transfer -- adapted from train_hybrid.py's load_cnn_checkpoint /
# verify_cnn_branch. Same checks (backbone, img_size, label order, class
# count, key completeness), retargeted at CNNViGHybrid's stem/layer1-4/
# cnn_head naming and its graph_builder/vig/fusion_logit graph side.
# ---------------------------------------------------------------------------

def load_cnn_checkpoint(model: CNNViGHybrid, path: str, args,
                        label_to_index: Dict[str, int]) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    src_labels = ckpt.get("label_to_index")

    if cfg.get("model") not in (None, "resnet50"):
        raise RuntimeError(f"{path} was trained with backbone {cfg.get('model')!r}, not resnet50")
    if cfg.get("img_size") not in (None, args.img_size):
        raise RuntimeError(f"{path} was trained at img_size {cfg.get('img_size')}, "
                           f"but this run uses {args.img_size}")
    if src_labels is not None and src_labels != label_to_index:
        raise RuntimeError(f"label_to_index differs between {path} and this split.\n"
                           f"  checkpoint: {src_labels}\n  here:       {label_to_index}")
    src = ckpt["model"]
    n_src_classes = src["head.1.weight"].shape[0] if "head.1.weight" in src else None
    if n_src_classes is not None and n_src_classes != len(label_to_index):
        raise RuntimeError(f"{path} has {n_src_classes} classes, this split has {len(label_to_index)}")

    remapped, consumed = {}, set()
    for k, v in src.items():
        target = ("cnn_head." + k[len("head."):]) if k.startswith("head.") else k
        remapped[target] = v
        consumed.add(k)

    target_keys = set(model.state_dict())
    expected = {k for k in target_keys
                if k.split(".")[0] in ("stem", "layer1", "layer2", "layer3", "layer4", "cnn_head")}
    loaded = set(remapped) & target_keys
    missing_expected = expected - loaded
    unexpected_source = set(remapped) - target_keys
    if missing_expected:
        raise RuntimeError(f"{len(missing_expected)} convolutional parameters were not supplied by "
                           f"{path}, e.g. {sorted(missing_expected)[:5]}")
    if unexpected_source:
        raise RuntimeError(f"{path} carries {len(unexpected_source)} tensors with no home in the "
                           f"hybrid, e.g. {sorted(unexpected_source)[:5]}")

    missing, unexpected = model.load_state_dict(remapped, strict=False)
    # roi_fusion_logit: mask_mode="prob_geom_quality_roi_dual" only -- a new,
    # zero-initialised top-level parameter (see CNNViGHybrid.__init__) that no
    # CNN-only checkpoint, and no other mask_mode's checkpoint, ever supplies.
    # Missing it here is exactly as expected as missing fusion_logit itself.
    graph_side = [k for k in missing
                 if k.split(".")[0] in ("graph_builder", "vig", "fusion_logit", "roi_fusion_logit")]
    if len(graph_side) != len(missing):
        raise RuntimeError(f"unexpected missing keys outside the graph/ViG branch: "
                           f"{sorted(set(missing) - set(graph_side))[:5]}")
    return {"path": path, "transferred": len(loaded),
            "initialised_from_scratch": len(missing), "source_tensors": len(consumed)}


@torch.no_grad()
def verify_cnn_branch(model: CNNViGHybrid, path: str, args, device) -> None:
    """The hybrid's cnn_logits must reproduce the source model's logits, and
    alpha=0 must make the fused logits equal the CNN logits exactly -- both
    checked here, at every run, not only during interactive validation.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_cnn_performance import ResNet50Classifier
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    n = len(ckpt["label_to_index"])
    src = ResNet50Classifier(n, pretrained=False)
    src.load_state_dict(ckpt["model"])
    src.to(device).eval()
    was_training = model.training
    model.eval()
    x = torch.randn(2, 3, args.img_size, args.img_size, device=device)
    src_logits = src(x)
    out = model(x)
    torch.testing.assert_close(src_logits, out["cnn_logits"], rtol=1e-5, atol=1e-6)
    print("  transfer verified: hybrid cnn_logits match the source model on identical input", flush=True)

    saved_logit = model.fusion_logit.data.clone()
    model.fusion_logit.data.fill_(-1e9)
    out0 = model(x)
    torch.testing.assert_close(out0["cnn_logits"], out0["logits"], rtol=1e-5, atol=1e-6)
    model.fusion_logit.data.copy_(saved_logit)
    print(f"  alpha=0 verified: fused logits == cnn logits exactly; "
          f"alpha restored to {model.alpha.item():.4f}", flush=True)
    del src
    if was_training:
        model.train()


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------

FROZEN_ALWAYS = ("stem", "layer1", "layer2", "layer3", "cnn_head")


def apply_phase(model: CNNViGHybrid, phase: str, freeze_layer4: bool = False) -> None:
    """Set requires_grad for the phase. The forward pass is identical in both.

    freeze_layer4=True is the layer4-frozen-for-the-entire-run control: the
    joint phase still exists (alpha and the graph/ViG branch still unfreeze /
    keep training), only layer4 itself stays exactly as FROZEN_ALWAYS left it.
    """
    for name in FROZEN_ALWAYS:
        for p in getattr(model, name).parameters():
            p.requires_grad_(False)
    joint = phase == "joint"
    for p in model.layer4.parameters():
        p.requires_grad_(joint and not freeze_layer4)
    model.fusion_logit.requires_grad_(joint)
    for p in model.graph_builder.parameters():
        p.requires_grad_(True)
    for p in model.vig.parameters():
        p.requires_grad_(True)


def assert_phase_invariants(model: CNNViGHybrid, phase: str, freeze_layer4: bool) -> None:
    """Defends the requires_grad contract apply_phase is supposed to
    establish. Run immediately after every apply_phase() call so a regression
    (e.g. layer4 silently coming back on at the warmup->joint transition)
    raises here, at the transition, rather than surfacing only as an odd
    number in a report_phase log line someone has to notice after the fact.
    """
    layer4_trainable = any(p.requires_grad for p in model.layer4.parameters())
    graph_trainable = any(p.requires_grad for p in model.graph_builder.parameters())
    vig_trainable = any(p.requires_grad for p in model.vig.parameters())
    assert graph_trainable, f"[{phase}] graph_builder has no trainable parameters"
    assert vig_trainable, f"[{phase}] vig has no trainable parameters"
    if phase == "vig_warmup":
        assert not layer4_trainable, "[vig_warmup] layer4 must be frozen"
        assert not model.fusion_logit.requires_grad, "[vig_warmup] fusion_logit must be frozen"
    elif phase == "joint":
        if freeze_layer4:
            assert not layer4_trainable, (
                "[joint] freeze_layer4=True but layer4 has a trainable parameter -- "
                "it was re-enabled at the warmup->joint transition")
        else:
            assert layer4_trainable, (
                "[joint] freeze_layer4=False but layer4 has no trainable parameter")
        assert model.fusion_logit.requires_grad, "[joint] fusion_logit must be trainable"
    else:
        raise ValueError(f"unknown phase {phase!r}")


def report_phase(model: CNNViGHybrid, phase: str, optimizer, freeze_layer4: bool = False) -> None:
    parts = {"stem": model.stem, "layer1": model.layer1, "layer2": model.layer2,
             "layer3": model.layer3, "layer4": model.layer4,
             "cnn_head": model.cnn_head, "graph_builder": model.graph_builder,
             "vig": model.vig}
    line = "  ".join(
        f"{n}:{sum(p.numel() for p in m.parameters() if p.requires_grad):,}"
        for n, m in parts.items())
    if phase == "joint":
        print(f"  [{phase}] freeze_layer4={freeze_layer4}", flush=True)
    print(f"  [{phase}] trainable  {line}  fusion_logit:{int(model.fusion_logit.requires_grad)}",
          flush=True)
    groups = ", ".join(f"{g['name']}={g['lr']:.2e}" for g in optimizer.param_groups)
    print(f"  [{phase}] optimizer groups: {groups}", flush=True)


def build_joint_optimizer_and_scheduler(model: CNNViGHybrid, args):
    """A fresh optimizer and scheduler for the joint phase -- not a
    continuation of warmup's. See train_hybrid.py's function of the same
    name for the full incident this avoids (a frozen group's LR silently
    advancing under a scheduler built for the whole run, so it lands near
    peak the moment it unfreezes). The graph/ViG group also gets a fresh
    optimizer here even though its LR is unchanged, so its Adam moment
    estimates are not shared across a phase boundary that changes which
    other parameters are being optimised jointly.
    """
    groups = []
    if not args.freeze_layer4:
        groups.append({"params": list(model.layer4.parameters()), "lr": LR_JOINT_LAYER4,
                       "name": "layer4"})
    groups.append({"params": list(model.graph_builder.parameters()) + list(model.vig.parameters()),
                   "lr": LR_JOINT_VIG, "name": "vig"})
    groups.append({"params": [model.fusion_logit], "lr": LR_JOINT_FUSION, "weight_decay": 0.0,
                   "name": "fusion_gate"})
    if model.is_roi_dual:
        # Same LR as fusion_gate (point 14 of the ROI dual-view spec) -- a
        # fresh Adam instance here too, same rationale as the vig group
        # above, even though roi_fusion_gate already had its own optimizer
        # during vig_warmup (see main()) and its LR is not changing either.
        groups.append({"params": [model.roi_fusion_logit], "lr": LR_JOINT_FUSION,
                       "weight_decay": 0.0, "name": "roi_fusion_gate"})
    # freeze_layer4=True: no layer4 group at all -- this is the literal
    # "Stage 2 trains only GraphBuilder + ViGEncoder + fusion_logit" control,
    # not layer4-with-lr-0 (which would still carry it as dead optimizer state).
    optimizer = AdamW(groups, weight_decay=WEIGHT_DECAY)
    ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)), "a parameter appears in more than one joint optimizer group"
    total_joint_epochs = max(args.epochs - args.vig_warmup_epochs, 1)
    scheduler = build_joint_scheduler(optimizer, total_joint_epochs, args.joint_warmup_epochs)
    return optimizer, scheduler


def assert_joint_optimizer_invariants(optimizer, freeze_layer4: bool,
                                      require_roi_gate: bool = False) -> None:
    """Companion to assert_phase_invariants: requires_grad can be correct
    while the optimizer still carries a stale/dead layer4 group (or is
    missing one it needs), so this checks group membership directly rather
    than inferring it from requires_grad alone. require_roi_gate is True
    only for mask_mode="prob_geom_quality_roi_dual" (model.is_roi_dual) --
    every other mode has no roi_fusion_logit parameter to check.
    """
    by_name = {g["name"]: g for g in optimizer.param_groups}
    if freeze_layer4:
        assert "layer4" not in by_name or len(by_name["layer4"]["params"]) == 0, (
            "[joint] freeze_layer4=True but the optimizer still carries a non-empty "
            "layer4 group")
    else:
        assert "layer4" in by_name and len(by_name["layer4"]["params"]) > 0, (
            "[joint] freeze_layer4=False but the optimizer has no layer4 group")
    assert "vig" in by_name and len(by_name["vig"]["params"]) > 0, (
        "[joint] the graph/ViG group is missing from the optimizer")
    assert "fusion_gate" in by_name and len(by_name["fusion_gate"]["params"]) > 0, (
        "[joint] fusion_logit's optimizer group is missing")
    if require_roi_gate:
        assert "roi_fusion_gate" in by_name and len(by_name["roi_fusion_gate"]["params"]) > 0, (
            "[joint] roi_fusion_logit's optimizer group is missing -- the ROI gate would "
            "silently stop training at the warmup->joint transition")


def assert_bn_frozen_layer4_trainable(model: CNNViGHybrid, device, img_size: int,
                                      num_classes: int) -> None:
    """One synthetic step, run once at the joint transition: layer4 must
    receive a gradient, and a BatchNorm layer inside it must not move its
    running statistics despite model.train() being active. See
    train_hybrid.py's function of the same name -- identical argument,
    retargeted at this model's single backbone and vig_logits key. The RNG is
    snapshotted and restored so this check cannot alter the real run.
    """
    rng = (torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
           np.random.get_state(), __import__("random").getstate())
    bn = next(m for m in model.layer4.modules()
              if isinstance(m, nn.modules.batchnorm._BatchNorm))
    before_mean, before_var = bn.running_mean.clone(), bn.running_var.clone()
    try:
        model.train()
        x = torch.randn(2, 3, img_size, img_size, device=device)
        y = torch.randint(0, num_classes, (2,), device=device)
        out = model(x)
        loss = (nn.functional.cross_entropy(out["logits"], y)
                + VIG_LOSS_WEIGHT * nn.functional.cross_entropy(out["vig_logits"], y))
        loss.backward()
        grads = [p.grad for p in model.layer4.parameters() if p.grad is not None]
        assert grads, "layer4 received no gradient at all in the joint phase"
        norm = sum(float(g.abs().sum()) for g in grads)
        assert norm > 0, "layer4 gradients are all zero in the joint phase"
        assert torch.equal(bn.running_mean, before_mean), \
            "a layer4 BatchNorm's running_mean moved during a training-mode forward pass"
        assert torch.equal(bn.running_var, before_var), \
            "a layer4 BatchNorm's running_var moved during a training-mode forward pass"
        print(f"  BN/gradient check: layer4 grad L1 = {norm:.4e}, "
              f"BatchNorm running stats unchanged", flush=True)
    finally:
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(rng[0])
        if rng[1] is not None:
            torch.cuda.set_rng_state_all(rng[1])
        np.random.set_state(rng[2])
        __import__("random").setstate(rng[3])


def grad_norm(params) -> float:
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return math.sqrt(total)


def roi_occupancy_diagnostic(dataset: SkinLesionDataset, image_id_col: str, roi_scale: float,
                             degenerate_threshold: float,
                             label_col: Optional[str] = None) -> Dict[str, Any]:
    """CPU-only, mask-file-only pass (no RGB images opened, no GPU) over
    `dataset`'s metadata, calling the SAME lesion_roi_box data_loader.py's
    __getitem__ calls for every row with a resolvable, non-degenerate mask --
    not a second, approximate definition of "final crop". Mirrors
    scripts/roi_occupancy_report.py's standalone version; this one runs
    inline at startup (see main()) so the numbers for THIS run's actual
    train/val split are always in the job's own log, not just a separately-
    run audit.

    roi_bbox_area_ratio: the lesion's own raw bbox area / image area.
    roi_crop_area_ratio: the FINAL (square + roi_scale-expanded + boundary-
      clamped) crop's area / image area -- what evaluate()'s degenerate/
      normal split and history.csv actually key off.
    roi_magnification = 1/sqrt(roi_crop_area_ratio).
    mask_qc_pass: the project's EXISTING mask QC verdict (reusing
      dataset._row_mask_qc/_qc_disallows_mask -- no new rule), independent of
      --ignore-mask-qc.
    g_zoom = 1 - sqrt(clamp(roi_crop_area_ratio, 0, 1)): the SAME
      deterministic, non-trainable geometry gate models/cnn_vig_hybrid.py's
      forward() computes.
    effective_gate = a_qc * q * g_zoom, where a_qc = mask_qc_pass (a valid
      box already implies roi_available=True here, since only resolvable
      rows reach this point) and q is dataset's own precomputed
      _mask_quality/_mask_quality_missing columns (identical fallback logic
      to every other quality-weighted mode) -- the exact quantity
      models/cnn_vig_hybrid.py::forward() calls roi_effective_gate.

    When label_col is given, also tallies per-class row counts within the
    degenerate (roi_crop_area_ratio >= degenerate_threshold) vs normal
    subgroup -- purely descriptive, to help read evaluate()'s subgroup
    macro-F1 when a rare class has very low subgroup support.
    """
    bbox_ratios, crop_ratios, magnifications = [], [], []
    qc_passes, g_zooms, effective_gates = [], [], []
    label_counts = {"degenerate": {}, "normal": {}} if label_col else None
    for _, row in dataset.metadata.iterrows():
        mask_path = dataset._resolve_mask_path(str(row[image_id_col]), row)
        if mask_path is None:
            continue
        try:
            with Image.open(mask_path).convert("L") as m:
                mask_arr = np.asarray(m) > 127
        except (FileNotFoundError, OSError):
            continue
        h, w = mask_arr.shape
        box = lesion_roi_box(mask_arr, roi_scale, w, h)
        if box is None:
            continue
        ys, xs = np.nonzero(mask_arr)
        bbox_w = int(xs.max()) - int(xs.min()) + 1
        bbox_h = int(ys.max()) - int(ys.min()) + 1
        image_area = float(w * h)
        bbox_ratio = (bbox_w * bbox_h) / image_area
        crop_ratio = ((box[2] - box[0]) * (box[3] - box[1])) / image_area
        magnification = 1.0 / math.sqrt(crop_ratio) if crop_ratio > 0 else float("nan")
        qc_pass = not dataset._qc_disallows_mask(dataset._row_mask_qc(row))
        g_zoom = 1.0 - math.sqrt(min(max(crop_ratio, 0.0), 1.0))
        q = float(row["_mask_quality"])
        if bool(row["_mask_quality_missing"]):
            q = 0.0
        effective_gate = (1.0 if qc_pass else 0.0) * min(max(q, 0.0), 1.0) * g_zoom
        bbox_ratios.append(bbox_ratio); crop_ratios.append(crop_ratio)
        magnifications.append(magnification)
        qc_passes.append(qc_pass); g_zooms.append(g_zoom); effective_gates.append(effective_gate)
        if label_counts is not None:
            bucket = "degenerate" if crop_ratio >= degenerate_threshold else "normal"
            label = str(row[label_col])
            label_counts[bucket][label] = label_counts[bucket].get(label, 0) + 1
    return {"bbox_ratios": np.array(bbox_ratios), "crop_ratios": np.array(crop_ratios),
           "magnifications": np.array(magnifications), "qc_passes": np.array(qc_passes),
           "g_zooms": np.array(g_zooms), "effective_gates": np.array(effective_gates),
           "label_counts": label_counts, "n_total": len(dataset.metadata)}


def print_roi_occupancy_report(name: str, stats: Dict[str, Any], degenerate_threshold: float) -> None:
    crop_ratios = stats["crop_ratios"]
    n_total = stats["n_total"]
    if crop_ratios.size == 0:
        print(f"  WARNING: no {name} row has a resolvable, non-degenerate mask to compute "
             f"ROI occupancy statistics from.", flush=True)
        return
    bbox_ratios, mag = stats["bbox_ratios"], stats["magnifications"]
    n = crop_ratios.size
    degenerate = crop_ratios >= degenerate_threshold
    print(f"  [{name}] n_total={n_total}  n_roi_available={n}  "
         f"roi_available_fraction={n / n_total:.4f}", flush=True)
    print(f"  [{name}] n_degenerate={int(degenerate.sum())} ({degenerate.mean():.1%})  "
         f"n_normal={int((~degenerate).sum())} ({(~degenerate).mean():.1%})  "
         f"(degenerate := FINAL roi_crop_area_ratio >= {degenerate_threshold}, NOT the raw bbox "
         f"ratio)", flush=True)
    print(f"  [{name}] roi_bbox_area_ratio (raw lesion bbox, descriptive only): "
         f"mean={bbox_ratios.mean():.4f}  median={np.median(bbox_ratios):.4f}", flush=True)
    print(f"  [{name}] roi_crop_area_ratio (FINAL crop actually fed to the model): "
         f"mean={crop_ratios.mean():.4f}  median={np.median(crop_ratios):.4f}  "
         f"p10={np.percentile(crop_ratios, 10):.4f}  p25={np.percentile(crop_ratios, 25):.4f}  "
         f"p50={np.percentile(crop_ratios, 50):.4f}  p75={np.percentile(crop_ratios, 75):.4f}  "
         f"p90={np.percentile(crop_ratios, 90):.4f}", flush=True)
    print(f"  [{name}] roi_magnification (= 1/sqrt(roi_crop_area_ratio)): "
         f"mean={mag.mean():.2f}x  median={np.median(mag):.2f}x  "
         f"p10={np.percentile(mag, 10):.2f}x  p25={np.percentile(mag, 25):.2f}x  "
         f"p50={np.percentile(mag, 50):.2f}x  p75={np.percentile(mag, 75):.2f}x  "
         f"p90={np.percentile(mag, 90):.2f}x", flush=True)

    qc = stats["qc_passes"]; gz = stats["g_zooms"]; eg = stats["effective_gates"]
    n_qc_pass, n_qc_fail = int(qc.sum()), int((~qc).sum())
    print(f"  [{name}] mask QC (project's EXISTING verdict, independent of --ignore-mask-qc): "
         f"n_qc_pass={n_qc_pass} ({qc.mean():.1%})  n_qc_fail={n_qc_fail} ({(~qc).mean():.1%})",
         flush=True)
    print(f"  [{name}] ROI fusion gate a_QC*q*g_zoom (models/cnn_vig_hybrid.py::forward, "
         f"REPORTING for the model's actual selective-refinement gate):", flush=True)
    print(f"  [{name}]   g_zoom = 1-sqrt(roi_crop_area_ratio): mean={gz.mean():.4f}  "
         f"median={np.median(gz):.4f}  frac_zero={(gz == 0).mean():.1%}  "
         f"frac_positive={(gz > 0).mean():.1%}", flush=True)
    print(f"  [{name}]   effective_gate = a_QC*q*g_zoom: mean={eg.mean():.5f}  "
         f"median={np.median(eg):.5f}  frac_zero={(eg == 0).mean():.1%}", flush=True)
    for bucket_name, sel in (("degenerate", degenerate), ("normal", ~degenerate)):
        if sel.sum() == 0:
            continue
        print(f"  [{name}]   [{bucket_name}] n={int(sel.sum())}  qc_pass_fraction="
             f"{qc[sel].mean():.1%}  mean_g_zoom={gz[sel].mean():.4f}  "
             f"mean_effective_gate={eg[sel].mean():.5f}", flush=True)

    if stats["label_counts"] is not None:
        for bucket in ("degenerate", "normal"):
            counts = stats["label_counts"][bucket]
            total = sum(counts.values())
            print(f"  [{name}] diagnosis support in {bucket} subgroup (n={total}):", flush=True)
            for label in sorted(counts):
                print(f"      {label:8s} {counts[label]}", flush=True)


# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(loader, model, device, num_classes: int, use_mask_prob: bool = False,
            use_roi: bool = False, roi_degenerate_threshold: float = 0.8,
            merged_index_remap: Optional[np.ndarray] = None,
            num_merged_classes: Optional[int] = None) -> Dict[str, float]:
    """Fused, CNN-branch and ViG-branch macro-F1 from one pass.

    use_mask_prob mirrors the training loop's own gate: mask_prob/
    mask_prob_available are only ever non-None when --mask-prob-col was
    actually configured for this run (see parse_args/main), so an evaluation
    of a run without one never claims a probability source that was never
    supplied -- graph_builder.py's prob_geom_* modes fall back to the binary
    mask exactly as they do in training. use_roi is the same gate for
    --mask-mode prob_geom_quality_roi_dual: "existing" here means z_existing
    (cnn+alpha*vig, i.e. the fused result WITHOUT the ROI residual) -- the
    scientific question this whole mode exists to answer is final vs existing,
    not final vs cnn alone.

    roi_degenerate_threshold gates an EVALUATION-ONLY subgroup breakdown
    (a real-data audit initially using the raw lesion bbox found >55% of
    masks already cover most of the image -- an over-segmentation artefact,
    not something this mode causes -- so a single pooled delta_roi conflates
    "zooming in doesn't help" with "most rows were never really zoomed in").
    It does not touch training/gradients at all: it only splits already-
    computed val predictions by each row's roi_crop_area_ratio
    (data_loader.py) -- the FINAL crop's area / whole-image area, i.e. the
    actual square + roi_scale-expanded + boundary-clamped box passed to
    image.crop(), NOT the lesion's own raw bbox (a modest raw bbox can still
    expand into a near-full-image crop) -- into "degenerate"
    (roi_crop_area_ratio >= threshold, close to the full image) vs "normal",
    and reports fused/existing macro-F1 and delta_roi separately for each.
    scripts/roi_occupancy_report.py uses the identical field (both call
    lesion_roi_box the same way), so there is exactly one definition of
    "degenerate ROI" in the whole codebase.

    merged_index_remap/num_merged_classes (see build_merged_label_mapping,
    SEVEN_CLASS_MERGE_MAP): when given, ALSO computes every "{key}_macro_f1"
    plus accuracy/balanced_accuracy a second time in the merged (7-class,
    AK+SCC -> AKIEC) label space -- suffixed "_7class" in the returned dict.
    The merged-space PREDICTION is computed via merge_predicted_probabilities
    (sum each sample's softmax probability mass into its merged super-class,
    THEN argmax) -- not by taking the native argmax winner and relabelling
    it, which looks equivalent but systematically undercounts a merged class
    whenever its probability mass is split across >1 native class (see that
    function's docstring for the worked example and why the bias is one-
    directional). True labels ARE remapped by simple lookup (merged_index_
    remap[y]) -- a ground-truth label is not a distribution, so there is
    nothing to sum. Purely a secondary reporting view: never affects the
    native 8-class metrics above, training, or checkpoint selection (main()'s
    best_f1 stays keyed on the native val_fused_macro_f1).
    """
    model.eval()
    preds = {"fused": [], "cnn": [], "vig": [], "existing": [], "roi": []}
    # Softmax probabilities alongside the hard argmax above -- ONLY probs is
    # used for the 7-class merged view (merge_predicted_probabilities sums
    # per-class probability mass into the merged super-class BEFORE any
    # argmax; relabelling the native argmax winner via merged_index_remap[
    # native_pred] is a different, systematically-biased computation -- see
    # that function's docstring for the worked example). preds/native metrics
    # are completely unaffected by this and unchanged.
    probs = {"fused": [], "cnn": [], "vig": [], "existing": [], "roi": []}
    trues = []
    roi_available_flags = []
    roi_crop_ratios = []
    roi_qc_pass_flags = []
    roi_zoom_gates = []
    roi_effective_gates = []
    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            lesion_mask = batch["lesion_mask"].to(device, non_blocking=True)
            mask_available = batch["mask_available"].to(device, non_blocking=True)
            mask_quality = batch["mask_quality"].to(device, non_blocking=True)
            mask_quality_missing = batch["mask_quality_missing"].to(device, non_blocking=True)
            mask_prob = batch["mask_prob"].to(device, non_blocking=True) if use_mask_prob else None
            mask_prob_available = (batch["mask_prob_available"].to(device, non_blocking=True)
                                   if use_mask_prob else None)
            roi_image = batch["roi_image"].to(device, non_blocking=True) if use_roi else None
            roi_available = batch["roi_available"].to(device, non_blocking=True) if use_roi else None
            roi_crop_area_ratio = (batch["roi_crop_area_ratio"].to(device, non_blocking=True)
                                   if use_roi else None)
            mask_qc_pass = batch["mask_qc_pass"].to(device, non_blocking=True) if use_roi else None
            out = model(image, lesion_masks=lesion_mask,
                       mask_available=mask_available, mask_quality=mask_quality,
                       mask_quality_missing=mask_quality_missing,
                       mask_prob=mask_prob, mask_prob_available=mask_prob_available,
                       roi_image=roi_image, roi_available=roi_available,
                       roi_crop_area_ratio=roi_crop_area_ratio, mask_qc_pass=mask_qc_pass)
            preds["fused"].append(out["logits"].argmax(-1).cpu())
            probs["fused"].append(torch.softmax(out["logits"], dim=-1).cpu())
            preds["cnn"].append(out["cnn_logits"].argmax(-1).cpu())
            probs["cnn"].append(torch.softmax(out["cnn_logits"], dim=-1).cpu())
            preds["vig"].append(out["vig_logits"].argmax(-1).cpu())
            probs["vig"].append(torch.softmax(out["vig_logits"], dim=-1).cpu())
            preds["existing"].append(out["existing_logits"].argmax(-1).cpu())
            probs["existing"].append(torch.softmax(out["existing_logits"], dim=-1).cpu())
            if use_roi and "roi_logits" in out:
                preds["roi"].append(out["roi_logits"].argmax(-1).cpu())
                probs["roi"].append(torch.softmax(out["roi_logits"], dim=-1).cpu())
                roi_available_flags.append(roi_available.cpu())
                roi_crop_ratios.append(batch["roi_crop_area_ratio"].cpu())
                roi_qc_pass_flags.append(out["roi_qc_pass"].cpu())
                roi_zoom_gates.append(out["roi_zoom_gate"].cpu())
                roi_effective_gates.append(out["roi_effective_gate"].cpu())
            trues.append(batch["label"])
    y = torch.cat(trues).numpy()
    labels = list(range(num_classes))
    y_merged = merged_index_remap[y] if merged_index_remap is not None else None
    merged_labels = list(range(num_merged_classes)) if num_merged_classes is not None else None
    out = {}
    for key, p in preds.items():
        if not p:
            continue
        p_np = torch.cat(p).numpy()
        m = classification_metrics(y, p_np, labels=labels)
        out[f"{key}_macro_f1"] = m["f1_macro"]
        if key == "fused":
            out["accuracy"] = m["accuracy"]
            out["balanced_accuracy"] = m["sensitivity_macro"]
        if y_merged is not None:
            probs_np = torch.cat(probs[key]).numpy()
            p_merged = merge_predicted_probabilities(probs_np, merged_index_remap, num_merged_classes)
            m7 = classification_metrics(y_merged, p_merged, labels=merged_labels)
            out[f"{key}_macro_f1_7class"] = m7["f1_macro"]
            if key == "fused":
                out["accuracy_7class"] = m7["accuracy"]
                out["balanced_accuracy_7class"] = m7["sensitivity_macro"]
    if roi_available_flags:
        avail = torch.cat(roi_available_flags)
        out["roi_available_fraction"] = float(avail.float().mean())
        crop_ratio = torch.cat(roi_crop_ratios)
        qc_pass = torch.cat(roi_qc_pass_flags).bool()
        zoom_gate = torch.cat(roi_zoom_gates)
        effective_gate = torch.cat(roi_effective_gates)
        # Restricted to avail=True throughout below (same convention as
        # scripts/roi_occupancy_report.py / roi_occupancy_diagnostic(), which
        # only ever see rows with a resolvable box in the first place): a
        # row with no usable ROI at all has an artificial g_zoom=1.0 from the
        # NaN-safety fallback in forward(), not a real "no zoom" value, and
        # would otherwise silently skew every mean/median below.
        out["roi_qc_pass_fraction"] = float(qc_pass[avail].float().mean()) if avail.any() else float("nan")
        fused_all = torch.cat(preds["fused"]).numpy()
        existing_all = torch.cat(preds["existing"]).numpy()

        def gate_stats(sel: torch.Tensor) -> Dict[str, float]:
            """mean/median g_zoom, the g_zoom==0 / >0 split, and the mean
            fully-combined effective gate (a_QC*q*g_zoom -- see
            models/cnn_vig_hybrid.py::forward) over boolean mask `sel`.
            Point 6's requested diagnostics, reusable for the overall
            population and each degenerate/normal subgroup below.
            """
            n = int(sel.sum())
            if n == 0:
                return {"n": 0, "mean_g_zoom": float("nan"), "median_g_zoom": float("nan"),
                       "frac_g_zoom_zero": float("nan"), "frac_g_zoom_positive": float("nan"),
                       "mean_effective_roi_gate": float("nan")}
            zg = zoom_gate[sel]
            return {"n": n, "mean_g_zoom": float(zg.mean()), "median_g_zoom": float(zg.median()),
                   "frac_g_zoom_zero": float((zg == 0).float().mean()),
                   "frac_g_zoom_positive": float((zg > 0).float().mean()),
                   "mean_effective_roi_gate": float(effective_gate[sel].mean())}

        for key, value in gate_stats(avail).items():
            if key != "n":
                out[key] = value

        # avail already implies a finite crop_ratio by construction
        # (data_loader.py only leaves it NaN when no box was found, which is
        # exactly when roi_available is False) -- so "normal" needs no
        # separate NaN guard. This split is REPORTING ONLY (point 6/7): it
        # does not gate the model (that is a_QC*q*g_zoom inside forward()),
        # and delta_roi_normal/delta_roi_degenerate must never be used for
        # checkpoint selection -- see main()'s best_f1 tracking, which keys
        # on val_fused_macro_f1 (the overall, non-subgroup number) only.
        degenerate = avail & (crop_ratio >= roi_degenerate_threshold)
        normal = avail & ~degenerate
        for name, sel in (("degenerate", degenerate), ("normal", normal)):
            sel_np = sel.numpy()
            n = int(sel_np.sum())
            out[f"n_roi_{name}"] = n
            for key, value in gate_stats(sel).items():
                if key != "n":
                    out[f"{key}_{name}"] = value
            if n == 0:
                out[f"fused_macro_f1_{name}_roi"] = float("nan")
                out[f"existing_macro_f1_{name}_roi"] = float("nan")
                out[f"delta_roi_{name}"] = float("nan")
                continue
            m_fused = classification_metrics(y[sel_np], fused_all[sel_np], labels=labels)
            m_existing = classification_metrics(y[sel_np], existing_all[sel_np], labels=labels)
            out[f"fused_macro_f1_{name}_roi"] = m_fused["f1_macro"]
            out[f"existing_macro_f1_{name}_roi"] = m_existing["f1_macro"]
            out[f"delta_roi_{name}"] = m_fused["f1_macro"] - m_existing["f1_macro"]
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata-csv", required=True, help="TRAIN split csv")
    ap.add_argument("--val-csv", required=True, help="VALIDATION split csv")
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--init-from", required=True, help="trained ResNet-50/320 checkpoint "
                    "(train_cnn_performance.py's best.pt)")
    ap.add_argument("--output-root", default="outputs/cnn_vig_hybrid")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--label-col", default="diagnosis")
    ap.add_argument("--image-id-col", default="image_id")
    ap.add_argument("--age-col", default="age")
    ap.add_argument("--sex-col", default="sex")
    ap.add_argument("--mask-col", default=None, help="CSV column with lesion mask paths "
                    "(e.g. mask_path, matching the mask-research ViGNN split)")
    ap.add_argument("--mask-dir", default=None)
    ap.add_argument("--mask-quality-col", default="mask_quality")
    ap.add_argument("--mask-prob-col", default=None,
                    help="CSV column with soft-segmentation probability map paths (continuous "
                         "[0, 1] PNGs, resized with bilinear interpolation and never thresholded -- "
                         "see data_loader.py's mask_prob_col). Only consulted by --mask-mode "
                         "prob_geom_residual/prob_geom_quality_residual; every other mode ignores "
                         "it. If left unset for those two modes, the geometric features run on the "
                         "existing BINARY lesion mask instead, printed as an explicit warning at "
                         "graph construction -- see graph_builder.py's mask_mode docstring for why "
                         "that is NOT the same thing as probabilistic segmentation.")
    ap.add_argument("--mask-prob-dir", default=None)
    ap.add_argument("--mask-geometry-components", default="pdu",
                    help="Which of {p, d, u} (soft lesion probability, signed distance, boundary "
                         "uncertainty) feed the geometric residual encoder for --mask-mode "
                         "prob_geom_residual/prob_geom_quality_residual, e.g. 'p', 'pd' or 'pdu' "
                         "(default). Lets an ablation isolate which geometric factor drives an "
                         "effect without a second implementation -- ignored by every other mode.")
    ap.add_argument("--roi-scale", type=float, default=1.25,
                    help="--mask-mode prob_geom_quality_roi_dual only: square expansion factor "
                         "around the lesion bounding box (1.25 = 25%% extra context), applied at "
                         "ORIGINAL image resolution before either view is resized to --img-size. "
                         "Ignored by every other mode.")
    ap.add_argument("--roi-degenerate-threshold", type=float, default=0.8,
                    help="--mask-mode prob_geom_quality_roi_dual only: reporting-only cutoff on "
                         "each row's roi_crop_area_ratio -- the FINAL square+roi_scale-expanded+"
                         "boundary-clamped crop's area / whole-image area, NOT the lesion's raw "
                         "bbox ratio -- used to break val fused/existing macro-F1 and delta_roi "
                         "into 'degenerate' (crop_area_ratio >= threshold, i.e. close to the full "
                         "image -- see scripts/roi_occupancy_report.py, which uses the identical "
                         "definition) vs 'normal' subgroups in evaluate()'s output and "
                         "history.csv. Purely diagnostic: does not affect training, gradients, "
                         "or the model in any way.")
    ap.add_argument("--mask-mode", default="none",
                    choices=["none", "raw", "hard_qc", "soft", "raw_residual", "soft_residual",
                            "prob_geom_residual", "prob_geom_quality_residual",
                            "prob_geom_quality_roi_dual"],
                    help="Forwarded to CNNViGHybridConfig.mask_mode / GraphBuildConfig.mask_mode. "
                         "'raw' and 'soft' automatically imply --ignore-mask-qc unless passed "
                         "explicitly, exactly as in train_prune.py; 'raw_residual'/'soft_residual'/"
                         "'prob_geom_residual'/'prob_geom_quality_residual' do too. The residual "
                         "modes add a learned residual on the node embedding instead of "
                         "concatenating a block into node_projector's input; raw_residual/"
                         "soft_residual do so from coverage, prob_geom_residual/"
                         "prob_geom_quality_residual from soft lesion probability, signed distance "
                         "and boundary uncertainty (see --mask-prob-col). Within each pair, only "
                         "one factor differs: the plain mode never reads mask_quality, the "
                         "'_quality' mode additionally scales the residual by it. See "
                         "graph_builder.py's mask_mode docstring.")
    ap.add_argument("--ignore-mask-qc", action="store_true")
    ap.add_argument("--img-size", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--vig-warmup-epochs", type=int, default=4,
                    help="epochs with the convolutional trunk, cnn_head and alpha frozen "
                         "(3-5 per the design spec)")
    ap.add_argument("--joint-warmup-epochs", type=int, default=3,
                    help="linear LR ramp (1/3 -> full) at the start of the joint phase's own "
                         "optimizer, before cosine decay")
    ap.add_argument("--early-stop-patience", type=int, default=10)
    ap.add_argument("--early-stop-from-epoch", type=int, default=None,
                    help="no stale count is accumulated before this epoch "
                         "(default: vig_warmup_epochs + 2, i.e. a 2-epoch grace period "
                         "after the joint transition)")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.30)
    ap.add_argument("--vig-loss-weight", type=float, default=VIG_LOSS_WEIGHT)
    ap.add_argument("--joint-loss", default="fused_plus_vig",
                    choices=["fused_plus_vig", "fused_only"],
                    help="Loss optimised during the JOINT phase only. 'fused_plus_vig' "
                         "(default, original recipe): L_fused + vig_loss_weight*L_vig. "
                         "'fused_only': L = L_fused, while still training layer4 + "
                         "graph_builder + vig + fusion_logit jointly -- both losses backprop "
                         "through the same shared layer4 (L_fused's own gradient already "
                         "includes an alpha-weighted component through the ViG pathway), so "
                         "if scripts/diagnose_layer4_gradient_conflict.py finds "
                         "grad_layer4(L_fused) and grad_layer4(L_vig) substantially "
                         "conflicting, dropping the auxiliary term from the joint-phase loss "
                         "isolates whether that conflict -- not just Adam's cold start on a "
                         "freshly-unfrozen layer4 -- is behind the erratic layer4_gradient_norm "
                         "and delta_f1 seen with the default recipe. The vig_warmup phase "
                         "ALWAYS uses fused_plus_vig regardless of this flag: the graph/ViG "
                         "branch has no other source of supervision while layer4 is frozen.")
    ap.add_argument("--lr-vig-warmup", type=float, default=LR_VIG_WARMUP)
    ap.add_argument("--lr-joint-layer4", type=float, default=LR_JOINT_LAYER4)
    ap.add_argument("--lr-joint-vig", type=float, default=LR_JOINT_VIG)
    ap.add_argument("--lr-joint-fusion", type=float, default=LR_JOINT_FUSION)
    ap.add_argument("--cnn-degradation-threshold", type=float,
                    default=CNN_DEGRADATION_WARNING_THRESHOLD)
    ap.add_argument("--freeze-layer4", action="store_true",
                    help="Control run: layer4 stays frozen for the ENTIRE run, including the "
                         "joint phase (which still exists -- alpha and graph_builder+vig still "
                         "unfreeze/train). No layer4 optimizer group is created at all. Isolates "
                         "how much of the joint-phase gain comes from layer4 fine-tuning itself "
                         "versus from the graph/ViG branch and fusion gate alone.")
    ap.add_argument("--stop-after-warmup", action="store_true",
                    help="Save <out_dir>/post_warmup.pt the moment the run reaches the joint "
                         "phase (before the joint optimizer is built or any joint-phase batch "
                         "runs) and exit immediately, without training the joint phase at all. "
                         "For scripts/diagnose_stage_transition.py, which needs the exact "
                         "post-warmup, pre-joint-update model state and would otherwise have to "
                         "reconstruct it by guesswork.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()
    if args.early_stop_from_epoch is None:
        args.early_stop_from_epoch = args.vig_warmup_epochs + 2
    # Same rule as train_prune.py: raw/soft and every residual mode need
    # the loader to actually hand them QC-failing masks; none/hard_qc don't
    # consult mask_quality at all, so leaving this off there reproduces the
    # zero-behavior-change path.
    if args.mask_mode in ("raw", "soft", "raw_residual", "soft_residual",
                          "prob_geom_residual", "prob_geom_quality_residual",
                          "prob_geom_quality_roi_dual"):
        args.ignore_mask_qc = True
    return args


def main() -> None:
    args = parse_args()
    global LR_VIG_WARMUP, LR_JOINT_LAYER4, LR_JOINT_VIG, LR_JOINT_FUSION, VIG_LOSS_WEIGHT
    LR_VIG_WARMUP = args.lr_vig_warmup
    LR_JOINT_LAYER4 = args.lr_joint_layer4
    LR_JOINT_VIG = args.lr_joint_vig
    LR_JOINT_FUSION = args.lr_joint_fusion
    VIG_LOSS_WEIGHT = args.vig_loss_weight

    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run = args.run_name or f"cnn_vig_{args.mask_mode}_seed{args.seed}"
    out_dir = Path(args.output_root) / run
    if (out_dir / "best.pt").exists():
        sys.exit(f"ERROR: {out_dir/'best.pt'} exists. Use --run-name or move it aside.")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SkinLesionDataset(data_config(args.metadata_csv, args, augment=True))
    val_ds = SkinLesionDataset(data_config(args.val_csv, args, augment=False),
                               label_to_index=train_ds.label_to_index,
                               sex_to_index=train_ds.sex_to_index)
    C = train_ds.num_classes
    print(f"classes ({C}): " + ", ".join(f"{k}={v}" for k, v in
          sorted(train_ds.label_to_index.items(), key=lambda kv: kv[1])))
    print(f"mask_mode={args.mask_mode}  ignore_mask_qc={args.ignore_mask_qc}")
    print(f"train {len(train_ds)} | val {len(val_ds)}")

    # Secondary 7-class (AK+SCC -> AKIEC) evaluation/checkpoint, alongside
    # (never instead of) the native C-class metrics above -- see
    # build_merged_label_mapping/SEVEN_CLASS_MERGE_MAP. Built once here
    # against THIS run's actual label_to_index rather than assumed, so it
    # degrades gracefully (e.g. to 7-or-fewer merged classes with a printed
    # warning) if AK or SCC happens to be absent from a given split.
    merged_index_remap, merged_label_to_index = build_merged_label_mapping(
        train_ds.label_to_index, SEVEN_CLASS_MERGE_MAP)
    num_merged_classes = len(merged_label_to_index)
    print(f"7-class merge (AK+SCC -> AKIEC) -> {num_merged_classes} merged classes: " +
          ", ".join(f"{k}={v}" for k, v in
                    sorted(merged_label_to_index.items(), key=lambda kv: kv[1])))
    if not ({"AK", "SCC"} & set(train_ds.label_to_index)):
        print("  WARNING: neither AK nor SCC is present in this split's classes -- "
             "the 7-class view is identical to the native one.", flush=True)

    if args.mask_mode in ("soft_residual", "prob_geom_quality_residual"):
        # Both quality-weighted residual modes depend scientifically on the
        # quality score (point 11) -- silently behaving like their unweighted
        # sibling because the column happened to be absent would make a "does
        # quality weighting help" experiment meaningless without anyone
        # noticing. mask_quality is a heuristic continuous geometric quality
        # score, not a calibrated probability or IoU estimate -- reported as
        # such, not implied otherwise by these summary statistics.
        if not train_ds.has_mask_quality_col:
            sys.exit(f"ERROR: --mask-mode {args.mask_mode} requires a real "
                     f"'{args.mask_quality_col}' column in {args.metadata_csv}, but it is "
                     f"absent -- refusing to silently fall back to its unweighted sibling's "
                     f"behaviour.")
        q_missing = int(train_ds.metadata["_mask_quality_missing"].sum())
        q_loaded = train_ds.metadata.loc[~train_ds.metadata["_mask_quality_missing"], "_mask_quality"]
        print(f"  mask_quality (heuristic continuous geometric score, NOT a calibrated "
             f"probability or IoU estimate): {len(train_ds) - q_missing}/{len(train_ds)} rows "
             f"have a real value, {q_missing} missing/unparseable (forced to q=0, not "
             f"silently defaulted to 1)")
        if len(q_loaded):
            print(f"    over rows with a real value: mean={q_loaded.mean():.4f} "
                 f"median={q_loaded.median():.4f} min={q_loaded.min():.4f} max={q_loaded.max():.4f}")

    if args.mask_mode in ("prob_geom_residual", "prob_geom_quality_residual"):
        if args.mask_prob_col:
            resolved = sum(train_ds._resolve_mask_prob_path(row) is not None
                          for _, row in train_ds.metadata.iterrows())
            print(f"  mask_prob_col={args.mask_prob_col!r}: {resolved}/{len(train_ds)} rows resolve "
                 f"to a real probability map file; any remainder falls back to that sample's "
                 f"binary lesion mask only (same per-sample fallback as a --mask-prob-col=None run).")
        else:
            print(f"  WARNING: --mask-prob-col was not set for mask_mode={args.mask_mode!r}: every "
                 f"sample will run the p/d/u geometry on the BINARY lesion mask, not a real "
                 f"probability map (graph_builder.py repeats this warning at the first forward "
                 f"pass). This exercises the signed-distance/entropy plumbing only -- do not "
                 f"report this run's boundary uncertainty as segmentation uncertainty.")

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = make_dataloader(train_ds, args.batch_size, args.num_workers,
                                   sampling_mode="class_balanced", shuffle=True,
                                   generator=generator)
    val_loader = make_dataloader(val_ds, args.batch_size, args.num_workers,
                                 sampling_mode="natural", shuffle=False)

    cfg = CNNViGHybridConfig(num_classes=C, img_size=args.img_size, dropout=args.dropout,
                             mask_mode=args.mask_mode,
                             mask_geometry_components=args.mask_geometry_components,
                             roi_scale=args.roi_scale)
    model = CNNViGHybrid(cfg, pretrained=False).to(device)
    print(f"graph_builder: grid_size={cfg.grid_size}  visual_dim={model.graph_builder.visual_dim}  "
          f"num_nodes={model.graph_builder.num_nodes}  use_identity_tokens="
          f"{model.graph_builder.use_identity_tokens}  backbone={model.graph_builder.backbone}")

    transfer = load_cnn_checkpoint(model, args.init_from, args, train_ds.label_to_index)
    print(f"  transferred {transfer['transferred']} convolutional tensors from "
          f"{args.init_from}; {transfer['initialised_from_scratch']} graph/ViG tensors are new")
    verify_cnn_branch(model, args.init_from, args, device)
    print(f"  alpha at init: {model.alpha.item():.4f}")
    if model.is_roi_dual:
        roi_resolved = int(train_ds.metadata.apply(
            lambda r: train_ds._resolve_mask_path(str(r[args.image_id_col]), r) is not None, axis=1).sum())
        print(f"  ROI dual-view: roi_scale={args.roi_scale}  "
             f"roi_gate_bound={cfg.roi_gate_bound}  "
             f"{roi_resolved}/{len(train_ds)} train rows have a real mask to crop an ROI from "
             f"(rows without one use the full image as an inert placeholder, gated to exactly "
             f"zero contribution via roi_available=False)")
        print(f"  roi_gamma at init: {model.roi_fusion_logit.detach().cpu().tolist()} "
             f"(all exactly 0.0 -- gamma=0.25*tanh(0)=0, so logits == existing_logits exactly)")

        # Lesion occupancy / crop area ratio / effective magnification,
        # computed once at startup from the on-disk, ORIGINAL-resolution mask
        # files via the exact same lesion_roi_box call data_loader.py's
        # __getitem__ uses -- not an approximation -- for both the train and
        # val splits (val is what evaluate()'s degenerate/normal subgroup
        # split and history.csv's per-epoch numbers actually describe).
        print(f"  ROI occupancy diagnostic (degenerate threshold = "
             f"{args.roi_degenerate_threshold}, i.e. FINAL roi_crop_area_ratio >= threshold):")
        train_roi_stats = roi_occupancy_diagnostic(
            train_ds, args.image_id_col, args.roi_scale, args.roi_degenerate_threshold,
            label_col=args.label_col)
        print_roi_occupancy_report("train", train_roi_stats, args.roi_degenerate_threshold)
        val_roi_stats = roi_occupancy_diagnostic(
            val_ds, args.image_id_col, args.roi_scale, args.roi_degenerate_threshold,
            label_col=args.label_col)
        print_roi_occupancy_report("val", val_roi_stats, args.roi_degenerate_threshold)

    use_mask_prob = bool(args.mask_prob_col)
    use_roi = model.is_roi_dual
    initial = evaluate(val_loader, model, device, C, use_mask_prob=use_mask_prob, use_roi=use_roi,
                    roi_degenerate_threshold=args.roi_degenerate_threshold,
                    merged_index_remap=merged_index_remap, num_merged_classes=num_merged_classes)
    if use_roi:
        print(f"  pre-training: existing_fused_macro_f1={initial['existing_macro_f1']:.4f}  "
             f"final_fused_macro_f1={initial['fused_macro_f1']:.4f}  "
             f"(must be equal at init -- gamma=0)  roi_available_fraction="
             f"{initial.get('roi_available_fraction', float('nan')):.4f}")
        if abs(initial['existing_macro_f1'] - initial['fused_macro_f1']) > 1e-9:
            sys.exit("ERROR: final and existing fused macro-F1 differ at initialisation -- "
                    "the zero-init ROI gate invariant is broken, refusing to train on top of it.")
    print(f"  pre-training val macro-F1: cnn={initial['cnn_macro_f1']:.4f}  "
          f"fused={initial['fused_macro_f1']:.4f}  vig={initial['vig_macro_f1']:.4f} "
          f"(vig untrained, expected near chance)")
    print(f"  pre-training 7-class (AK+SCC->AKIEC) val macro-F1: "
          f"cnn={initial['cnn_macro_f1_7class']:.4f}  fused={initial['fused_macro_f1_7class']:.4f}  "
          f"vig={initial['vig_macro_f1_7class']:.4f}")
    initial_cnn_macro_f1 = initial["cnn_macro_f1"]

    warmup_groups = [
        {"params": list(model.graph_builder.parameters()) + list(model.vig.parameters()),
         "lr": LR_VIG_WARMUP, "name": "vig"},
    ]
    if model.is_roi_dual:
        # Unlike fusion_logit (frozen until "joint" -- it needs a trained
        # graph/ViG branch behind it before alpha can mean anything), the ROI
        # gate has no such dependency: it multiplies a completely separate
        # second-view correction, gated to exactly 0 whenever roi_available
        # is 0, so per the spec it trains from epoch 0 regardless of phase.
        # Same LR as build_joint_optimizer_and_scheduler's roi_fusion_gate
        # group -- one LR for this parameter for the whole run, not a
        # phase-dependent schedule.
        warmup_groups.append({"params": [model.roi_fusion_logit], "lr": LR_JOINT_FUSION,
                              "weight_decay": 0.0, "name": "roi_fusion_gate"})
    optimizer = AdamW(warmup_groups, weight_decay=WEIGHT_DECAY)
    if model.is_roi_dual:
        by_name = {g["name"]: g for g in optimizer.param_groups}
        assert "roi_fusion_gate" in by_name and len(by_name["roi_fusion_gate"]["params"]) > 0, (
            "roi_fusion_logit must have its own optimizer group from epoch 0 (vig_warmup "
            "included), not just from the joint phase onward")
    scheduler = build_scheduler(optimizer, args.epochs, args.vig_warmup_epochs)
    use_amp = torch.cuda.is_available() and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    config = {"model_config": asdict(cfg), "train_config": vars(args),
              "vig_loss_weight": VIG_LOSS_WEIGHT, "amp": use_amp,
              "lrs": {"warmup": {"vig": LR_VIG_WARMUP},
                      "joint": {"layer4": LR_JOINT_LAYER4, "vig": LR_JOINT_VIG,
                                "fusion_gate": LR_JOINT_FUSION}},
              "selection_metric": "val_fused_macro_f1", "transfer": transfer,
              "initial_cnn_val_macro_f1": initial_cnn_macro_f1}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

    hist = out_dir / "history.csv"
    with hist.open("w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=HISTORY_FIELDS).writeheader()

    best_f1, best_epoch, stale, phase = -1.0, -1, 0, None
    # Secondary, INDEPENDENT tracker for the 7-class (AK+SCC->AKIEC) view --
    # its own best_7class.pt, saved alongside (never instead of) best.pt.
    # Does not participate in early stopping/patience at all (that stays
    # governed solely by the native best_f1/stale above): this is a passive
    # "also save whenever the merged metric improves" tracker, not a second
    # training objective.
    best_f1_7class, best_epoch_7class = -1.0, -1
    for epoch in range(args.epochs):
        want = "vig_warmup" if epoch < args.vig_warmup_epochs else "joint"
        if want != phase:
            phase = want
            apply_phase(model, phase, freeze_layer4=args.freeze_layer4)
            assert_phase_invariants(model, phase, args.freeze_layer4)
            if phase == "joint":
                # Saved BEFORE the joint optimizer exists and BEFORE any
                # joint-phase batch has run: the exact post-warmup,
                # pre-joint-update state scripts/diagnose_stage_transition.py
                # needs, rather than something reconstructed by guesswork
                # (last.pt/best.pt reflect whichever epoch is current/best by
                # the time a run finishes, not this specific transition
                # instant). Written on every run, not only --stop-after-warmup
                # ones, so this is available "for free" going forward.
                torch.save({"format_version": 1, "epoch": epoch, "model": model.state_dict(),
                           "model_config": asdict(cfg), "train_config": vars(args),
                           "label_to_index": train_ds.label_to_index,
                           "sex_to_index": train_ds.sex_to_index},
                          out_dir / "post_warmup.pt")
                print(f"  wrote {out_dir}/post_warmup.pt (post-warmup, pre-joint-update state)",
                      flush=True)
                if args.stop_after_warmup:
                    print("  --stop-after-warmup: exiting before building the joint optimizer "
                         "or running any joint-phase batch.", flush=True)
                    return
                optimizer, scheduler = build_joint_optimizer_and_scheduler(model, args)
                assert_joint_optimizer_invariants(optimizer, args.freeze_layer4,
                                                  require_roi_gate=model.is_roi_dual)
                if not args.freeze_layer4:
                    assert_bn_frozen_layer4_trainable(model, device, args.img_size, C)
            report_phase(model, phase, optimizer, freeze_layer4=args.freeze_layer4)

        epoch_start = time.perf_counter()
        model.train()
        run_tot = run_fused = run_vig = 0.0
        seen = 0
        vnorm = cnorm = 0.0
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            lesion_mask = batch["lesion_mask"].to(device, non_blocking=True)
            mask_available = batch["mask_available"].to(device, non_blocking=True)
            mask_quality = batch["mask_quality"].to(device, non_blocking=True)
            mask_quality_missing = batch["mask_quality_missing"].to(device, non_blocking=True)
            mask_prob = batch["mask_prob"].to(device, non_blocking=True) if use_mask_prob else None
            mask_prob_available = (batch["mask_prob_available"].to(device, non_blocking=True)
                                   if use_mask_prob else None)
            roi_image = batch["roi_image"].to(device, non_blocking=True) if use_roi else None
            roi_available = batch["roi_available"].to(device, non_blocking=True) if use_roi else None
            roi_crop_area_ratio = (batch["roi_crop_area_ratio"].to(device, non_blocking=True)
                                   if use_roi else None)
            mask_qc_pass = batch["mask_qc_pass"].to(device, non_blocking=True) if use_roi else None
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(image, lesion_masks=lesion_mask,
                           mask_available=mask_available, mask_quality=mask_quality,
                           mask_quality_missing=mask_quality_missing,
                           mask_prob=mask_prob, mask_prob_available=mask_prob_available,
                           roi_image=roi_image, roi_available=roi_available,
                           roi_crop_area_ratio=roi_crop_area_ratio, mask_qc_pass=mask_qc_pass)
                # out["logits"] already includes the ROI residual when
                # is_roi_dual (see models/cnn_vig_hybrid.py::forward) -- no
                # separate ROI loss term, per spec: the ROI gate trains only
                # through this same fused loss, exactly like fusion_logit/
                # alpha already does.
                fused_loss = criterion(out["logits"], labels)
                vig_loss = criterion(out["vig_logits"], labels)
                # vig_loss is always COMPUTED (train_vig_loss/val_vig_macro_f1 stay
                # meaningful either way); whether it's part of the optimised loss
                # depends on phase and --joint-loss. vig_warmup always includes it --
                # the graph/ViG branch has no other supervision while layer4 is frozen.
                if phase == "vig_warmup" or args.joint_loss == "fused_plus_vig":
                    loss = fused_loss + VIG_LOSS_WEIGHT * vig_loss
                else:
                    loss = fused_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            vnorm = grad_norm(list(model.graph_builder.parameters()) + list(model.vig.parameters()))
            cnorm = grad_norm(model.layer4.parameters())
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], GRAD_CLIP)
            scaler.step(optimizer); scaler.update()
            bs = labels.size(0)
            run_tot += loss.item() * bs; run_fused += fused_loss.item() * bs
            run_vig += vig_loss.item() * bs; seen += bs

        va = evaluate(val_loader, model, device, C, use_mask_prob=use_mask_prob, use_roi=use_roi,
                    roi_degenerate_threshold=args.roi_degenerate_threshold,
                    merged_index_remap=merged_index_remap, num_merged_classes=num_merged_classes)
        lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
        alpha = model.alpha.item()
        delta_f1 = va["fused_macro_f1"] - va["cnn_macro_f1"]

        gb = model.graph_builder
        is_residual_mode = args.mask_mode in RESIDUAL_MASK_MODES
        is_geometric_mode = args.mask_mode in GEOMETRIC_RESIDUAL_MODES
        if is_residual_mode:
            mask_beta = gb.last_mask_beta
            mean_mask_embedding_norm = gb.last_mean_mask_embedding_norm
            mean_effective_mask_delta_norm = gb.last_mean_effective_mask_delta_norm
            mean_base_node_norm = gb.last_mean_base_node_norm
            mask_delta_base_ratio = (mean_effective_mask_delta_norm / mean_base_node_norm
                                     if mean_base_node_norm else float("nan"))
            loaded_mask_fraction = gb.last_loaded_mask_fraction
        else:
            mask_beta = mean_mask_embedding_norm = mean_effective_mask_delta_norm = float("nan")
            mean_base_node_norm = mask_delta_base_ratio = loaded_mask_fraction = float("nan")
        if args.mask_mode in QUALITY_WEIGHTED_RESIDUAL_MODES:
            mean_mask_quality = gb.last_mean_mask_quality
            median_mask_quality = gb.last_median_mask_quality
            mean_effective_quality_gate = gb.last_mean_effective_quality_gate
        else:
            mean_mask_quality = median_mask_quality = mean_effective_quality_gate = float("nan")
        if is_geometric_mode:
            mean_pooled_lesion_probability = gb.last_mean_pooled_probability
            mean_abs_signed_distance = gb.last_mean_abs_signed_distance
            mean_boundary_uncertainty = gb.last_mean_boundary_uncertainty
            used_binary_geometry_fallback = gb.last_used_binary_geometry_fallback
            # None (component absent from --mask-geometry-components, or no mask
            # loaded for any sample this batch) -> NaN in the CSV, not a crash.
            mean_pooled_lesion_probability = (float("nan") if mean_pooled_lesion_probability is None
                                              else mean_pooled_lesion_probability)
            mean_abs_signed_distance = (float("nan") if mean_abs_signed_distance is None
                                        else mean_abs_signed_distance)
            mean_boundary_uncertainty = (float("nan") if mean_boundary_uncertainty is None
                                         else mean_boundary_uncertainty)
            used_binary_geometry_fallback = (float("nan") if used_binary_geometry_fallback is None
                                             else float(used_binary_geometry_fallback))
        else:
            mean_pooled_lesion_probability = mean_abs_signed_distance = float("nan")
            mean_boundary_uncertainty = used_binary_geometry_fallback = float("nan")

        is_roi_dual_mode = args.mask_mode == "prob_geom_quality_roi_dual"
        if is_roi_dual_mode:
            val_existing_fused_macro_f1 = va["existing_macro_f1"]
            val_roi_macro_f1 = va.get("roi_macro_f1", float("nan"))
            delta_roi = va["fused_macro_f1"] - val_existing_fused_macro_f1
            roi_available_fraction = va.get("roi_available_fraction", float("nan"))
            # Pure function of the current parameters, not a batch statistic --
            # same convention as `alpha = model.alpha.item()` above.
            roi_gamma_vec = (model.roi_gate_bound_value
                             * torch.tanh(model.roi_fusion_logit.detach())).cpu()
            mean_roi_gamma = roi_gamma_vec.mean().item()
            max_abs_roi_gamma = roi_gamma_vec.abs().max().item()
            roi_gamma_per_class = ";".join(f"{v:.6f}" for v in roi_gamma_vec.tolist())
            n_roi_degenerate = va.get("n_roi_degenerate", 0)
            n_roi_normal = va.get("n_roi_normal", 0)
            fused_macro_f1_degenerate_roi = va.get("fused_macro_f1_degenerate_roi", float("nan"))
            existing_macro_f1_degenerate_roi = va.get("existing_macro_f1_degenerate_roi", float("nan"))
            delta_roi_degenerate = va.get("delta_roi_degenerate", float("nan"))
            fused_macro_f1_normal_roi = va.get("fused_macro_f1_normal_roi", float("nan"))
            existing_macro_f1_normal_roi = va.get("existing_macro_f1_normal_roi", float("nan"))
            delta_roi_normal = va.get("delta_roi_normal", float("nan"))
            # a_QC*q*g_zoom fusion-gate diagnostics (point 6): overall and
            # per reporting-only degenerate/normal subgroup -- see
            # evaluate()'s gate_stats() helper for exactly what these mean.
            roi_qc_pass_fraction = va.get("roi_qc_pass_fraction", float("nan"))
            mean_g_zoom = va.get("mean_g_zoom", float("nan"))
            median_g_zoom = va.get("median_g_zoom", float("nan"))
            frac_g_zoom_zero = va.get("frac_g_zoom_zero", float("nan"))
            frac_g_zoom_positive = va.get("frac_g_zoom_positive", float("nan"))
            mean_effective_roi_gate = va.get("mean_effective_roi_gate", float("nan"))
            mean_g_zoom_degenerate = va.get("mean_g_zoom_degenerate", float("nan"))
            median_g_zoom_degenerate = va.get("median_g_zoom_degenerate", float("nan"))
            frac_g_zoom_zero_degenerate = va.get("frac_g_zoom_zero_degenerate", float("nan"))
            frac_g_zoom_positive_degenerate = va.get("frac_g_zoom_positive_degenerate", float("nan"))
            mean_effective_roi_gate_degenerate = va.get("mean_effective_roi_gate_degenerate", float("nan"))
            mean_g_zoom_normal = va.get("mean_g_zoom_normal", float("nan"))
            median_g_zoom_normal = va.get("median_g_zoom_normal", float("nan"))
            frac_g_zoom_zero_normal = va.get("frac_g_zoom_zero_normal", float("nan"))
            frac_g_zoom_positive_normal = va.get("frac_g_zoom_positive_normal", float("nan"))
            mean_effective_roi_gate_normal = va.get("mean_effective_roi_gate_normal", float("nan"))
        else:
            val_existing_fused_macro_f1 = val_roi_macro_f1 = delta_roi = float("nan")
            roi_available_fraction = mean_roi_gamma = max_abs_roi_gamma = float("nan")
            roi_gamma_per_class = ""
            n_roi_degenerate = n_roi_normal = 0
            fused_macro_f1_degenerate_roi = existing_macro_f1_degenerate_roi = float("nan")
            delta_roi_degenerate = float("nan")
            fused_macro_f1_normal_roi = existing_macro_f1_normal_roi = float("nan")
            delta_roi_normal = float("nan")
            roi_qc_pass_fraction = mean_g_zoom = median_g_zoom = float("nan")
            frac_g_zoom_zero = frac_g_zoom_positive = mean_effective_roi_gate = float("nan")
            mean_g_zoom_degenerate = median_g_zoom_degenerate = float("nan")
            frac_g_zoom_zero_degenerate = frac_g_zoom_positive_degenerate = float("nan")
            mean_effective_roi_gate_degenerate = float("nan")
            mean_g_zoom_normal = median_g_zoom_normal = float("nan")
            frac_g_zoom_zero_normal = frac_g_zoom_positive_normal = float("nan")
            mean_effective_roi_gate_normal = float("nan")

        row = {"epoch": epoch, "phase": phase,
               "train_total_loss": run_tot / max(seen, 1),
               "train_fused_loss": run_fused / max(seen, 1),
               "train_vig_loss": run_vig / max(seen, 1),
               "val_accuracy": va["accuracy"],
               "val_balanced_accuracy": va["balanced_accuracy"],
               "val_fused_macro_f1": va["fused_macro_f1"],
               "val_cnn_macro_f1": va["cnn_macro_f1"],
               "val_vig_macro_f1": va["vig_macro_f1"],
               "delta_f1_fused_minus_cnn": delta_f1,
               "val_accuracy_7class": va["accuracy_7class"],
               "val_balanced_accuracy_7class": va["balanced_accuracy_7class"],
               "val_fused_macro_f1_7class": va["fused_macro_f1_7class"],
               "val_cnn_macro_f1_7class": va["cnn_macro_f1_7class"],
               "val_vig_macro_f1_7class": va["vig_macro_f1_7class"],
               "alpha": alpha,
               "vig_gradient_norm": vnorm, "layer4_gradient_norm": cnorm,
               "lr_layer4": lrs.get("layer4", 0.0), "lr_vig": lrs.get("vig", 0.0),
               "lr_fusion_gate": lrs.get("fusion_gate", 0.0),
               "mask_beta": mask_beta, "mean_mask_embedding_norm": mean_mask_embedding_norm,
               "mean_effective_mask_delta_norm": mean_effective_mask_delta_norm,
               "mean_base_node_norm": mean_base_node_norm,
               "mask_delta_base_ratio": mask_delta_base_ratio,
               "loaded_mask_fraction": loaded_mask_fraction,
               "mean_mask_quality": mean_mask_quality, "median_mask_quality": median_mask_quality,
               "mean_effective_quality_gate": mean_effective_quality_gate,
               "mean_pooled_lesion_probability": mean_pooled_lesion_probability,
               "mean_abs_signed_distance": mean_abs_signed_distance,
               "mean_boundary_uncertainty": mean_boundary_uncertainty,
               "used_binary_geometry_fallback": used_binary_geometry_fallback,
               "val_existing_fused_macro_f1": val_existing_fused_macro_f1,
               "val_roi_macro_f1": val_roi_macro_f1, "delta_roi": delta_roi,
               "roi_available_fraction": roi_available_fraction,
               "mean_roi_gamma": mean_roi_gamma, "max_abs_roi_gamma": max_abs_roi_gamma,
               "roi_gamma_per_class": roi_gamma_per_class,
               "n_roi_degenerate": n_roi_degenerate, "n_roi_normal": n_roi_normal,
               "fused_macro_f1_degenerate_roi": fused_macro_f1_degenerate_roi,
               "existing_macro_f1_degenerate_roi": existing_macro_f1_degenerate_roi,
               "delta_roi_degenerate": delta_roi_degenerate,
               "fused_macro_f1_normal_roi": fused_macro_f1_normal_roi,
               "existing_macro_f1_normal_roi": existing_macro_f1_normal_roi,
               "delta_roi_normal": delta_roi_normal,
               "roi_qc_pass_fraction": roi_qc_pass_fraction,
               "mean_g_zoom": mean_g_zoom, "median_g_zoom": median_g_zoom,
               "frac_g_zoom_zero": frac_g_zoom_zero, "frac_g_zoom_positive": frac_g_zoom_positive,
               "mean_effective_roi_gate": mean_effective_roi_gate,
               "mean_g_zoom_degenerate": mean_g_zoom_degenerate,
               "median_g_zoom_degenerate": median_g_zoom_degenerate,
               "frac_g_zoom_zero_degenerate": frac_g_zoom_zero_degenerate,
               "frac_g_zoom_positive_degenerate": frac_g_zoom_positive_degenerate,
               "mean_effective_roi_gate_degenerate": mean_effective_roi_gate_degenerate,
               "mean_g_zoom_normal": mean_g_zoom_normal, "median_g_zoom_normal": median_g_zoom_normal,
               "frac_g_zoom_zero_normal": frac_g_zoom_zero_normal,
               "frac_g_zoom_positive_normal": frac_g_zoom_positive_normal,
               "mean_effective_roi_gate_normal": mean_effective_roi_gate_normal,
               "epoch_seconds": round(time.perf_counter() - epoch_start, 1)}
        with hist.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=HISTORY_FIELDS).writerow(row)
        print(f"epoch {epoch:3d} [{phase:<10}] loss {row['train_total_loss']:.4f} "
              f"(fused {row['train_fused_loss']:.4f} vig {row['train_vig_loss']:.4f})  "
              f"val F1 fused {row['val_fused_macro_f1']:.4f} "
              f"(cnn {row['val_cnn_macro_f1']:.4f} vig {row['val_vig_macro_f1']:.4f} "
              f"deltaF1 {delta_f1:+.4f})  acc {row['val_accuracy']:.4f}  "
              f"alpha {alpha:.4f}  |vig| {vnorm:.3f} |layer4| {cnorm:.3f}  "
              f"{row['epoch_seconds']:.0f}s "
              f"(x{args.epochs} = {row['epoch_seconds'] * args.epochs / 3600:.1f}h)", flush=True)
        print(f"  7-class (AK+SCC->AKIEC) val F1 fused {row['val_fused_macro_f1_7class']:.4f} "
              f"(cnn {row['val_cnn_macro_f1_7class']:.4f} vig {row['val_vig_macro_f1_7class']:.4f})  "
              f"acc {row['val_accuracy_7class']:.4f}", flush=True)
        if is_residual_mode:
            print(f"  mask_beta {mask_beta:.4f}  |mask_embedding| {mean_mask_embedding_norm:.4f}  "
                 f"|effective_delta| {mean_effective_mask_delta_norm:.4f}  "
                 f"|base_node| {mean_base_node_norm:.4f}  ratio {mask_delta_base_ratio:.4f}  "
                 f"loaded_mask_fraction {loaded_mask_fraction:.4f}", flush=True)
            if args.mask_mode in QUALITY_WEIGHTED_RESIDUAL_MODES:
                print(f"  mean_mask_quality {mean_mask_quality:.4f}  "
                     f"median_mask_quality {median_mask_quality:.4f}  "
                     f"mean_effective_quality_gate {mean_effective_quality_gate:.4f}", flush=True)
            if is_geometric_mode:
                print(f"  mean_p {mean_pooled_lesion_probability:.4f}  "
                     f"mean|d| {mean_abs_signed_distance:.4f}  "
                     f"mean_u {mean_boundary_uncertainty:.4f}  "
                     f"binary_geometry_fallback {used_binary_geometry_fallback:.0f}", flush=True)
        if is_roi_dual_mode:
            print(f"  val F1 final {row['val_fused_macro_f1']:.4f}  "
                 f"existing {val_existing_fused_macro_f1:.4f}  "
                 f"cnn {row['val_cnn_macro_f1']:.4f}  roi_only {val_roi_macro_f1:.4f}  "
                 f"vig {row['val_vig_macro_f1']:.4f}  delta_roi {delta_roi:+.4f}  "
                 f"roi_available_fraction {roi_available_fraction:.4f}", flush=True)
            print(f"  mean_roi_gamma {mean_roi_gamma:.5f}  max_abs_roi_gamma {max_abs_roi_gamma:.5f}  "
                 f"roi_gamma_per_class [{roi_gamma_per_class}]", flush=True)
            # Evaluation-only subgroup breakdown (see evaluate()'s docstring):
            # does not feed back into training. n=0 for a subgroup prints as
            # NaN deltas rather than crashing (see the n==0 guard in evaluate()).
            print(f"  roi subgroup (FINAL crop_area_ratio >= {args.roi_degenerate_threshold} = "
                 f"'degenerate', i.e. the actual square+scale+clamp crop is close to the full "
                 f"image -- NOT the raw lesion bbox ratio):", flush=True)
            print(f"    degenerate n={n_roi_degenerate:5d}  fused {fused_macro_f1_degenerate_roi:.4f}  "
                 f"existing {existing_macro_f1_degenerate_roi:.4f}  "
                 f"delta_roi {delta_roi_degenerate:+.4f}", flush=True)
            print(f"    normal     n={n_roi_normal:5d}  fused {fused_macro_f1_normal_roi:.4f}  "
                 f"existing {existing_macro_f1_normal_roi:.4f}  "
                 f"delta_roi {delta_roi_normal:+.4f}", flush=True)
            # a_QC*q*g_zoom fusion-gate diagnostics (point 6) -- descriptive,
            # never fed back into training; DOES explain why delta_roi can be
            # ~0 even with roi_available high, if QC-fail/full-image crops
            # dominate (see roi_qc_pass_fraction / frac_g_zoom_zero below).
            print(f"  roi_qc_pass_fraction {roi_qc_pass_fraction:.4f}  "
                 f"mean_g_zoom {mean_g_zoom:.4f}  median_g_zoom {median_g_zoom:.4f}  "
                 f"frac_g_zoom_zero {frac_g_zoom_zero:.4f}  "
                 f"frac_g_zoom_positive {frac_g_zoom_positive:.4f}  "
                 f"mean_effective_roi_gate {mean_effective_roi_gate:.5f}", flush=True)
            print(f"    degenerate: mean_g_zoom {mean_g_zoom_degenerate:.4f}  "
                 f"frac_g_zoom_zero {frac_g_zoom_zero_degenerate:.4f}  "
                 f"mean_effective_roi_gate {mean_effective_roi_gate_degenerate:.5f}", flush=True)
            print(f"    normal:     mean_g_zoom {mean_g_zoom_normal:.4f}  "
                 f"frac_g_zoom_zero {frac_g_zoom_zero_normal:.4f}  "
                 f"mean_effective_roi_gate {mean_effective_roi_gate_normal:.5f}", flush=True)

        if initial_cnn_macro_f1 - va["cnn_macro_f1"] > args.cnn_degradation_threshold:
            print(f"  WARNING: CNN-only branch macro-F1 ({va['cnn_macro_f1']:.4f}) has fallen "
                  f">{args.cnn_degradation_threshold:.2f} below its pretrained, pre-training "
                  f"value ({initial_cnn_macro_f1:.4f}). Joint fine-tuning may be damaging the "
                  f"pretrained CNN representation.", flush=True)

        scheduler.step()

        state = {"format_version": 1, "epoch": epoch, "model": model.state_dict(),
                 "model_config": asdict(cfg), "train_config": vars(args),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "label_to_index": train_ds.label_to_index,
                 "sex_to_index": train_ds.sex_to_index,
                 "selection_metric": "val_fused_macro_f1", "metrics": row,
                 "initial_cnn_checkpoint": args.init_from,
                 "initial_cnn_val_macro_f1": initial_cnn_macro_f1,
                 # Provenance for best_7class.pt (and every other checkpoint,
                 # for reproducibility) -- how to reconstruct the SAME
                 # merged label space this run's val_*_7class columns used.
                 "seven_class_merge_map": SEVEN_CLASS_MERGE_MAP,
                 "merged_label_to_index": merged_label_to_index}
        torch.save({**state, "best_val_macro_f1": best_f1}, out_dir / "last.pt")

        if va["fused_macro_f1"] > best_f1:
            best_f1, best_epoch, stale = va["fused_macro_f1"], epoch, 0
            torch.save({**state, "best_val_macro_f1": best_f1}, out_dir / "best.pt")
            print(f"  new best val fused macro-F1 {best_f1:.4f} -> best.pt", flush=True)
        elif epoch < args.early_stop_from_epoch:
            stale = 0
        else:
            stale += 1
            if stale >= args.early_stop_patience:
                print(f"early stopping: {stale} epochs without improvement", flush=True)
                break

        # Independent of the native tracker/early-stopping above -- see the
        # best_f1_7class comment where it's initialised.
        if va["fused_macro_f1_7class"] > best_f1_7class:
            best_f1_7class, best_epoch_7class = va["fused_macro_f1_7class"], epoch
            torch.save({**state, "best_val_macro_f1": best_f1,
                       "best_val_macro_f1_7class": best_f1_7class,
                       "selection_metric": "val_fused_macro_f1_7class"},
                      out_dir / "best_7class.pt")
            print(f"  new best 7-class (AK+SCC->AKIEC) val fused macro-F1 {best_f1_7class:.4f} "
                 f"-> best_7class.pt", flush=True)

    print(f"\nbest val fused macro-F1 {best_f1:.4f} at epoch {best_epoch}")
    print(f"best 7-class (AK+SCC->AKIEC) val fused macro-F1 {best_f1_7class:.4f} "
         f"at epoch {best_epoch_7class}")
    print(f"wrote {out_dir}/best.pt, best_7class.pt, last.pt, config.json, history.csv")
    print("\nTest has not been touched.")


if __name__ == "__main__":
    main()
