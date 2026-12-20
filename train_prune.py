from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from data_loader import DataConfig, SkinLesionDataset, make_dataloader
from evaluate_uq import fairness_summary
from graph_builder import GraphBuildConfig, GraphBuilder
from models.patch_align import MGOTAligner
from models.vig_encoder import ViGConfig, ViGEncoder


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 20
    batch_size: int = 16
    lr: float = 2e-4
    weight_decay: float = 1e-4
    align_weight: float = 0.1
    prune_rate: float = 0.0
    prune_every: int = 1
    snnl_temperature: float = 10.0
    min_accuracy: float = 0.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    moved: Dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def graph_from_batch(graph_builder: GraphBuilder, batch: Dict[str, torch.Tensor]):
    return graph_builder(
        batch["image"],
        batch["clinical"],
        batch["label"],
        batch["sensitive"],
        lesion_masks=batch.get("lesion_mask"),
        mask_available=batch.get("mask_available"),
        mask_quality=batch.get("mask_quality"),
    )


def restore_training_mode(
    graph_builder: GraphBuilder,
    model: ViGEncoder,
    aligner: Optional[MGOTAligner] = None,
) -> None:
    graph_builder.train()
    model.train()
    if graph_builder.config.freeze_backbone:
        graph_builder.backbone.eval()
    if aligner is not None:
        aligner.train()


def soft_nearest_neighbor_loss_1d(values: torch.Tensor, sensitive: torch.Tensor, temperature: float) -> torch.Tensor:
    diff = values[:, None] - values[None, :]
    distances = diff.pow(2)
    eye = torch.eye(values.size(0), dtype=torch.bool, device=values.device)
    same = sensitive[:, None].eq(sensitive[None, :]) & ~eye
    valid = ~eye

    weights = torch.exp(-distances / temperature) * valid.float()
    same_weights = weights * same.float()
    ratio = same_weights.sum(dim=1) / (weights.sum(dim=1) + 1e-8)
    return -torch.log(ratio + 1e-8).mean()


# Maps a pruning-attribute name to the key it's carried under in the batch dict.
PRUNE_ATTRIBUTE_BATCH_KEYS: Dict[str, str] = {
    "skin_tone": "sensitive",
    "age_group": "age_group",
    "sex": "sex_attr",
}


def median_pairwise_sq_distance(features: torch.Tensor, max_samples: int = 300) -> float:
    """Median of (z_id - z_jd)^2 over sampled pairs and channels -- the natural
    scale for SNNL's exp(-d^2/T) kernel.

    Subsamples rows first: at the real validation-set size (~3800) and D=256 the
    full (N, N, D) tensor is ~3.7e9 elements, which overflows the INT_MAX limit
    on boolean indexing. A few hundred points estimate a median perfectly well.
    """
    if features.size(0) > max_samples:
        index = torch.randperm(features.size(0), device=features.device)[:max_samples]
        features = features[index]
    squared = (features[:, None, :] - features[None, :, :]).pow(2)
    positive = squared[squared > 0]
    if positive.numel() == 0:
        return 1.0
    return float(positive.median())


def resolve_snnl_temperature(features: torch.Tensor, temperature) -> float:
    """Turn a temperature spec into a float. "auto" matches the kernel to the
    data's own scale via median_pairwise_sq_distance.

    Measured on this project's trained checkpoints, the median squared distance
    between graph-embedding values is 0.13-0.20, so the previous fixed T=10 sat
    50-75x above the scale it was meant to operate on: exp(-0.15/10) = 0.985,
    leaving the kernel nearly constant across near and far pairs and compressing
    the spread of per-channel scores by 2.2-6.4x. Channel *rankings* survived
    that compression better than one might expect (Kendall tau ~0.66 against the
    scale-matched ranking, 71% overlap in the bottom-51 channels, versus 20%
    expected by chance), so T=10 was degrading resolution rather than destroying
    signal -- but the compressed range makes small between-subset differences,
    which is exactly what the mask-bias diagnostic compares, needlessly hard to
    resolve.
    """
    if isinstance(temperature, str):
        if temperature.strip().lower() == "auto":
            return max(median_pairwise_sq_distance(features), 1e-6)
        try:
            # argparse hands through a string, so "--snnl-temperature 10" must
            # still resolve to the float 10.0 rather than being rejected.
            return float(temperature)
        except ValueError as exc:
            raise ValueError(f"temperature must be a number or 'auto', got {temperature!r}") from exc
    return float(temperature)


def channel_snnl_scores(
    features: torch.Tensor,
    attributes: Dict[str, torch.Tensor],
    weights: Dict[str, float],
    temperature=  "auto",
) -> torch.Tensor:
    """Lower score means stronger clustering by the (weighted) attributes.

    Combines one SNNL score per attribute via a weighted *average*, not a
    weighted sum: with the default single-attribute call (skin_tone weight
    1.0), this reduces to exactly the old single-attribute score, so it's a
    safe drop-in replacement rather than a behavior change.

    `temperature` defaults to "auto" (scale-matched to the data, see
    resolve_snnl_temperature); pass a float to fix it, e.g. temperature=10.0 to
    reproduce the original behaviour for a sensitivity analysis.
    """
    if features.dim() > 2:
        features = features.flatten(2).mean(dim=-1)

    temperature = resolve_snnl_temperature(features, temperature)
    weight_total = sum(weights.get(name, 0.0) for name in attributes) or 1.0
    combined = features.new_zeros(features.size(1))
    for name, sensitive in attributes.items():
        weight = weights.get(name, 0.0)
        if weight == 0.0:
            continue
        per_channel = torch.stack(
            [
                soft_nearest_neighbor_loss_1d(features[:, channel], sensitive, temperature)
                for channel in range(features.size(1))
            ]
        )
        combined = combined + weight * per_channel
    return combined / weight_total


def collect_feature_bank(
    loader,
    graph_builder: GraphBuilder,
    model: ViGEncoder,
    device: torch.device,
    attribute_names: Sequence[str] = ("skin_tone",),
    max_batches: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    graph_builder.eval()
    model.eval()
    features: List[torch.Tensor] = []
    attribute_values: Dict[str, List[torch.Tensor]] = {name: [] for name in attribute_names}

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            batch = move_batch(batch, device)
            graph = graph_from_batch(graph_builder, batch)
            output = model(graph)
            # channel_embedding is hidden_dim wide, matching channel_mask; the
            # 2*hidden_dim classifier_embedding must never be scored here or a
            # hidden_dim mask would be applied to twice its width.
            features.append(output["channel_embedding"].detach().cpu())
            for name in attribute_names:
                batch_key = PRUNE_ATTRIBUTE_BATCH_KEYS[name]
                attribute_values[name].append(batch[batch_key].detach().cpu())
            if max_batches is not None and batch_idx + 1 >= max_batches:
                break

    attributes = {name: torch.cat(values, dim=0) for name, values in attribute_values.items()}
    return torch.cat(features, dim=0), attributes


def prune_sensitive_channels(
    model: ViGEncoder,
    scores: torch.Tensor,
    prune_rate: float,
) -> torch.Tensor:
    hidden_dim = scores.numel()
    count = max(1, int(round(hidden_dim * prune_rate)))
    already_pruned = model.channel_mask.detach().cpu() <= 0
    candidate_scores = scores.detach().cpu().clone()
    candidate_scores[already_pruned] = float("inf")
    channels = torch.topk(candidate_scores, k=count, largest=False).indices
    model.set_pruned_channels(channels.to(model.channel_mask.device))
    return channels


def train_one_epoch(
    loader,
    graph_builder: GraphBuilder,
    model: ViGEncoder,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_classes: int,
    aligner: Optional[MGOTAligner] = None,
    text_embeddings: Optional[torch.Tensor] = None,
    align_weight: float = 0.1,
) -> Dict[str, float]:
    restore_training_mode(graph_builder, model, aligner)

    total_loss = 0.0
    total_cls = 0.0
    total_align = 0.0
    total = 0
    targets: List[torch.Tensor] = []
    predictions: List[torch.Tensor] = []

    for batch in loader:
        batch = move_batch(batch, device)
        graph = graph_from_batch(graph_builder, batch)
        output = model(graph)
        logits = output["logits"]
        cls_loss = F.cross_entropy(logits, batch["label"])

        align_loss = logits.new_tensor(0.0)
        if aligner is not None and text_embeddings is not None:
            align_loss, _ = aligner(
                output["node_embeddings"],
                text_embeddings.to(device),
                labels=batch["label"],
                batch=output["batch"],
            )

        loss = cls_loss + align_weight * align_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.detach()) * batch["label"].size(0)
        total_cls += float(cls_loss.detach()) * batch["label"].size(0)
        total_align += float(align_loss.detach()) * batch["label"].size(0)
        total += batch["label"].size(0)
        targets.append(batch["label"].detach().cpu())
        predictions.append(logits.argmax(dim=-1).detach().cpu())

    all_targets = torch.cat(targets) if targets else torch.empty(0, dtype=torch.long)
    all_predictions = torch.cat(predictions) if predictions else torch.empty(0, dtype=torch.long)
    metrics = classification_metrics(all_targets, all_predictions, num_classes)

    return {
        "loss": total_loss / max(total, 1),
        "cls_loss": total_cls / max(total, 1),
        "align_loss": total_align / max(total, 1),
        **metrics,
    }


def classification_metrics(
    targets: torch.Tensor,
    predictions: torch.Tensor,
    num_classes: int,
) -> Dict[str, float]:
    """Compute accuracy, balanced accuracy and macro-F1 without extra dependencies."""
    if targets.numel() == 0:
        return {"accuracy": 0.0, "balanced_accuracy": 0.0, "macro_f1": 0.0}

    flat_indices = targets.long() * num_classes + predictions.long()
    confusion = torch.bincount(flat_indices, minlength=num_classes * num_classes)
    confusion = confusion.reshape(num_classes, num_classes).float()
    true_support = confusion.sum(dim=1)
    predicted_support = confusion.sum(dim=0)
    true_positives = confusion.diag()

    present_true = true_support > 0
    recall = true_positives / true_support.clamp_min(1.0)
    balanced_accuracy = recall[present_true].mean() if present_true.any() else confusion.new_tensor(0.0)

    precision = true_positives / predicted_support.clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-8)
    present_for_f1 = (true_support + predicted_support) > 0
    macro_f1 = f1[present_for_f1].mean() if present_for_f1.any() else confusion.new_tensor(0.0)

    return {
        "accuracy": float(true_positives.sum() / targets.numel()),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_f1": float(macro_f1),
    }


def validate_one_epoch(
    loader,
    graph_builder: GraphBuilder,
    model: ViGEncoder,
    device: torch.device,
    num_classes: int,
    aligner: Optional[MGOTAligner] = None,
    text_embeddings: Optional[torch.Tensor] = None,
    align_weight: float = 0.1,
    unknown_group_indices: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    graph_builder.eval()
    model.eval()
    if aligner is not None:
        aligner.eval()

    total_loss = 0.0
    total_cls = 0.0
    total_align = 0.0
    total = 0
    targets: List[torch.Tensor] = []
    predictions: List[torch.Tensor] = []
    attribute_values: Dict[str, List[torch.Tensor]] = {name: [] for name in PRUNE_ATTRIBUTE_BATCH_KEYS}

    try:
        with torch.no_grad():
            for batch in loader:
                batch = move_batch(batch, device)
                graph = graph_from_batch(graph_builder, batch)
                output = model(graph)
                logits = output["logits"]
                cls_loss = F.cross_entropy(logits, batch["label"])

                align_loss = logits.new_tensor(0.0)
                if aligner is not None and text_embeddings is not None:
                    align_loss, _ = aligner(
                        output["node_embeddings"],
                        text_embeddings.to(device),
                        labels=batch["label"],
                        batch=output["batch"],
                    )

                loss = cls_loss + align_weight * align_loss
                batch_size = batch["label"].size(0)
                total_loss += float(loss) * batch_size
                total_cls += float(cls_loss) * batch_size
                total_align += float(align_loss) * batch_size
                total += batch_size
                targets.append(batch["label"].detach().cpu())
                predictions.append(logits.argmax(dim=-1).detach().cpu())
                for name, batch_key in PRUNE_ATTRIBUTE_BATCH_KEYS.items():
                    attribute_values[name].append(batch[batch_key].detach().cpu())
    finally:
        restore_training_mode(graph_builder, model, aligner)

    all_targets = torch.cat(targets) if targets else torch.empty(0, dtype=torch.long)
    all_predictions = torch.cat(predictions) if predictions else torch.empty(0, dtype=torch.long)
    metrics = classification_metrics(all_targets, all_predictions, num_classes)
    for name, values in attribute_values.items():
        all_attribute = torch.cat(values) if values else torch.empty(0, dtype=torch.long)
        # "unknown" marks a failed measurement, not a demographic group; letting
        # it into a between-group statistic is meaningless. This matters once
        # photometric tone inference starts rejecting a non-trivial share of
        # images (see compute_ita's b* guard in preprocess.py).
        unknown_index = (unknown_group_indices or {}).get(name)
        attribute_fairness = fairness_summary(
            all_targets.numpy(),
            all_predictions.numpy(),
            all_attribute.numpy(),
            num_classes,
            exclude_groups=[unknown_index] if unknown_index is not None else None,
        )
        metrics.update({f"{name}_{key}": value for key, value in attribute_fairness.items()})
    return {
        "loss": total_loss / max(total, 1),
        "cls_loss": total_cls / max(total, 1),
        "align_loss": total_align / max(total, 1),
        **metrics,
    }


def report_trainable_parameters(graph_builder, model, optimizer, param_groups) -> None:
    """Print exactly what is being optimised, and at what rate.

    Silent disagreement between the intended and the actual trainable set is
    the failure mode this guards against: a backbone that was meant to be
    fine-tuned but is still frozen produces a plausible training curve and a
    quietly wrong ablation.
    """
    backbone = graph_builder.backbone
    bb_train = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    bb_total = sum(p.numel() for p in backbone.parameters())
    rest = [p for m in (graph_builder, model) for p in m.parameters() if p.requires_grad]
    bb_ids = {id(p) for p in backbone.parameters()}
    rest_train = sum(p.numel() for p in rest if id(p) not in bb_ids)
    print("--- trainable parameters ---", flush=True)
    print(f"  backbone      {bb_train:>12,} / {bb_total:,} "
          f"({'frozen' if bb_train == 0 else f'{bb_train / max(bb_total, 1):.1%} trainable'})",
          flush=True)
    print(f"  graph + head  {rest_train:>12,}", flush=True)
    for i, group in enumerate(optimizer.param_groups):
        n = sum(p.numel() for p in group["params"])
        name = "backbone" if i == 1 and len(optimizer.param_groups) > 1 else "graph+head"
        print(f"  optimiser group {i} ({name}): lr={group['lr']:g}  {n:,} params", flush=True)
    if bb_train:
        named = [n for n, p in backbone.named_parameters() if p.requires_grad]
        frozen = [n for n, p in backbone.named_parameters() if not p.requires_grad]
        print(f"  trainable backbone tensors start with: {named[:3]}", flush=True)
        print(f"  frozen backbone tensors start with:    {frozen[:3]}", flush=True)
    print("----------------------------", flush=True)


def assert_backbone_gradients(graph_builder, model, device, num_classes: int) -> None:
    """One forward/backward on noise, to prove the intended blocks get gradient.

    Checks two things that are easy to get wrong and impossible to notice from
    a loss curve: that unfrozen backbone tensors actually receive a non-zero
    gradient, and that frozen ones receive none at all.
    """
    backbone = graph_builder.backbone
    trainable = [(n, p) for n, p in backbone.named_parameters() if p.requires_grad]
    if not trainable:
        print("[grad check] backbone fully frozen, nothing to verify", flush=True)
        return

    # The check draws random inputs and runs dropout, both of which advance the
    # global RNG. Left unguarded it would shift every subsequent augmentation,
    # sampler draw and dropout mask, so a run with the check would follow a
    # different trajectory from one without it at the same seed -- and the
    # ablations here are built on seeds being comparable. Snapshot and restore
    # every generator the check could touch, including the ones it does not use
    # today, so a later edit cannot silently reintroduce the drift.
    rng_cpu = torch.random.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    rng_numpy = np.random.get_state()
    rng_python = random.getstate()
    was_training = graph_builder.training
    try:
        graph_builder.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        images = torch.randn(2, 3, graph_builder.config.input_size,
                             graph_builder.config.input_size, device=device)
        clinical = (torch.zeros(2, graph_builder.config.clinical_dim, device=device)
                    if graph_builder.config.clinical_dim > 0 else None)
        graph_builder.train(); model.train()
        out = model(graph_builder(images, clinical))
        loss = F.cross_entropy(out["logits"], torch.zeros(2, dtype=torch.long, device=device))
        loss.backward()
        with_grad = [n for n, p in trainable if p.grad is not None and p.grad.abs().sum() > 0]
        frozen_with_grad = [n for n, p in backbone.named_parameters()
                            if not p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0]
    finally:
        # Gradients from the probe must not survive into the first optimiser
        # step either, so they are cleared on every path out.
        graph_builder.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        graph_builder.train(was_training)
        torch.random.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)
        np.random.set_state(rng_numpy)
        random.setstate(rng_python)

    print(f"[grad check] {len(with_grad)}/{len(trainable)} unfrozen backbone tensors "
          f"received non-zero gradient", flush=True)
    if len(with_grad) != len(trainable):
        missing = [n for n, _ in trainable if n not in with_grad]
        print(f"[grad check] WARNING: no gradient reached {missing[:5]}", flush=True)
    if frozen_with_grad:
        print(f"[grad check] WARNING: frozen tensors received gradient: {frozen_with_grad[:5]}",
              flush=True)
    else:
        print("[grad check] frozen backbone tensors received no gradient, as intended", flush=True)
    print("[grad check] RNG state restored; the check does not perturb the run", flush=True)


def build_scheduler(optimizer, args):
    """Cosine decay, optionally preceded by a linear warmup.

    Both are per-parameter-group by construction: LambdaLR multiplies each
    group's own initial_lr by the same factor, so the backbone keeps its lower
    rate throughout instead of being pulled towards the head's.
    """
    warmup = max(int(getattr(args, "warmup_epochs", 0) or 0), 0)
    if args.lr_schedule != "cosine" and warmup == 0:
        return None
    total = max(args.epochs, 1)

    def factor(epoch: int) -> float:
        if warmup and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        if args.lr_schedule != "cosine":
            return 1.0
        progress = (epoch - warmup) / max(total - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    if warmup:
        print(f"LR schedule: {warmup}-epoch linear warmup then "
              f"{'cosine decay' if args.lr_schedule == 'cosine' else 'constant'}", flush=True)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def warn_stale_checkpoint_dir(checkpoint_dir, args) -> None:
    """Warn when a directory already holds a checkpoint trained under a
    different configuration, or when its name disagrees with the settings.

    Reusing a directory across configurations is how a results table silently
    ends up mixing two architectures, so this is loud rather than fatal: the
    run still proceeds, but the mismatch is on the record in the log.
    """
    from dataclasses import asdict as _asdict  # local: keeps module imports unchanged

    tracked = {
        "seed": args.seed,
        "grid_size": args.grid_size,
        "mask_mode": args.mask_mode,
        "sampling_mode": resolve_sampling_mode(args),
        "backbone_trainable_blocks": args.backbone_trainable_blocks,
        "knn_feature_source": args.knn_feature_source,
        "knn_direction": args.knn_direction,
        "visual_token_mode": args.visual_token_mode,
        "feature_stage": args.feature_stage,
        "augmentation_profile": args.augmentation_profile,
        "vig_depth": args.vig_depth,
        "edge_gate": args.edge_gate,
    }
    name = checkpoint_dir.name
    for key, value in (("mask_mode", args.mask_mode), ("seed", args.seed)):
        token = f"{value}" if key == "mask_mode" else f"seed{value}"
        if token not in name:
            print(f"[config] NOTE: checkpoint dir '{name}' does not mention {key}={value}",
                  flush=True)
    existing = checkpoint_dir / "best.pt"
    if existing.exists():
        try:
            old = torch.load(existing, map_location="cpu", weights_only=False)
        except Exception:
            return
        old_train = old.get("train_config", {})
        old_graph = old.get("graph_config", {})
        diffs = []
        for key, value in tracked.items():
            prev = old_train.get(key, old_graph.get(key, "<absent>"))
            if prev != "<absent>" and prev != value:
                diffs.append(f"{key}: existing={prev!r} -> new={value!r}")
        if diffs:
            print(f"[config] WARNING: {existing} was trained under a different configuration:",
                  flush=True)
            for d in diffs:
                print(f"[config]   {d}", flush=True)
            print("[config] It will be overwritten. Use a different --checkpoint-dir if you "
                  "meant to keep it.", flush=True)


def resolve_sampling_mode(args: argparse.Namespace) -> str:
    """Reconcile --sampling-mode with the deprecated --no-fair-sampling flag."""
    mode = getattr(args, "sampling_mode", "class_balanced")
    if getattr(args, "no_fair_sampling", False) and mode == "class_balanced":
        print("[sampling] --no-fair-sampling is deprecated; using --sampling-mode natural",
              flush=True)
        return "natural"
    return mode


def build_training_objects(args: argparse.Namespace):
    data_cfg = DataConfig(
        metadata_csv=args.metadata_csv,
        image_dir=args.image_dir,
        label_col=args.label_col,
        image_id_col=args.image_id_col,
        clinical_cols=tuple(args.clinical_cols),
        sensitive_col=args.sensitive_col,
        ita_col=args.ita_col,
        age_col=args.age_col,
        sex_col=args.sex_col,
        mask_col=args.mask_col,
        mask_dir=args.mask_dir,
        ignore_mask_qc=args.ignore_mask_qc,
        img_size=args.img_size,
        augment=True,
        augmentation_profile=args.augmentation_profile,
    )
    dataset = SkinLesionDataset(data_cfg)
    dataset.mask_qc_summary()
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    loader = make_dataloader(
        dataset,
        args.batch_size,
        args.num_workers,
        sampling_mode=resolve_sampling_mode(args),
        generator=train_generator,
    )

    graph_cfg = GraphBuildConfig(
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        freeze_backbone=args.backbone_trainable_blocks == 0,
        backbone_trainable_blocks=args.backbone_trainable_blocks,
        feature_stage=args.feature_stage,
        input_size=args.img_size,
        visual_token_mode=args.visual_token_mode,
        knn_feature_source=args.knn_feature_source,
        knn_direction=args.knn_direction,
        grid_size=args.grid_size,
        knn_k=args.knn_k,
        node_dim=args.node_dim,
        clinical_dim=dataset.clinical_dim,
        node_mode=args.node_mode,
        edge_mode=args.edge_mode,
        spatial_connectivity=args.spatial_connectivity,
        include_node_position=not args.no_node_position,
        include_region_type=not args.no_region_type,
        core_threshold=args.core_threshold,
        surrounding_threshold=args.surrounding_threshold,
        superpixel_segments=args.superpixel_segments,
        superpixel_compactness=args.superpixel_compactness,
        mask_mode=args.mask_mode,
        region_mode=args.region_mode,
        region_softness=args.region_softness,
    )
    graph_builder = GraphBuilder(graph_cfg)
    model = ViGEncoder(
        ViGConfig(
            in_dim=args.node_dim,
            hidden_dim=args.hidden_dim,
            num_classes=dataset.num_classes,
            depth=args.vig_depth,
            use_graph_conv=not args.no_graph_conv,
            edge_gate=args.edge_gate,
        )
    )
    return dataset, loader, graph_builder, model


def build_validation_objects(
    args: argparse.Namespace,
    train_dataset: SkinLesionDataset,
    csv_path: Optional[str],
) -> Tuple[Optional[SkinLesionDataset], Optional[Any]]:
    """Build a held-out (val or test) dataset/loader from csv_path, reusing every
    mapping fitted on train_dataset so labels/groups line up. Returns (None, None)
    when csv_path is None, so callers can use this for optional --val-csv/--test-csv."""
    if csv_path is None:
        return None, None

    data_cfg = DataConfig(
        metadata_csv=csv_path,
        image_dir=args.image_dir,
        label_col=args.label_col,
        image_id_col=args.image_id_col,
        clinical_cols=tuple(args.clinical_cols),
        sensitive_col=args.sensitive_col,
        ita_col=args.ita_col,
        age_col=args.age_col,
        sex_col=args.sex_col,
        mask_col=args.mask_col,
        mask_dir=args.mask_dir,
        ignore_mask_qc=args.ignore_mask_qc,
        img_size=args.img_size,
        augment=False,
        augmentation_profile=args.augmentation_profile,
    )
    dataset = SkinLesionDataset(
        data_cfg,
        label_to_index=train_dataset.label_to_index,
        sensitive_to_index=train_dataset.sensitive_to_index,
        age_group_to_index=train_dataset.age_group_to_index,
        sex_to_index=train_dataset.sex_to_index,
        clinical_encoder=train_dataset.clinical_encoder,
    )
    dataset.mask_qc_summary()
    if len(dataset) == 0:
        raise ValueError(f"{csv_path} contains no samples.")
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = make_dataloader(
        dataset,
        args.batch_size,
        args.num_workers,
        sampling_mode="natural",
        shuffle=False,
        generator=generator,
    )
    return dataset, loader


def build_checkpoint(
    epoch: int,
    args: argparse.Namespace,
    dataset: SkinLesionDataset,
    graph_builder: GraphBuilder,
    model: ViGEncoder,
    optimizer: torch.optim.Optimizer,
    aligner: Optional[MGOTAligner],
    metrics: Dict[str, float],
    best_val_macro_f1: Optional[float],
) -> Dict[str, Any]:
    clinical_encoder = dataset.clinical_encoder
    return {
        "format_version": 2,
        "epoch": epoch,
        "seed": args.seed,
        "graph_builder": graph_builder.state_dict(),
        "model": model.state_dict(),
        "aligner": aligner.state_dict() if aligner is not None else None,
        "optimizer": optimizer.state_dict(),
        "label_to_index": dict(dataset.label_to_index),
        "sensitive_to_index": dict(dataset.sensitive_to_index),
        "graph_config": asdict(graph_builder.config),
        "model_config": asdict(model.config),
        "data_config": asdict(dataset.config),
        # vars(args) plus the resolved values, so a checkpoint records what was
        # actually run rather than what was requested.
        "train_config": {**dict(vars(args)), "sampling_mode": resolve_sampling_mode(args)},
        "clinical_encoder": {
            "columns": list(clinical_encoder.columns),
            "numeric_stats": dict(clinical_encoder.numeric_stats),
            "category_maps": dict(clinical_encoder.category_maps),
            "output_dim": clinical_encoder.output_dim,
        },
        "metrics": dict(metrics),
        "best_val_macro_f1": best_val_macro_f1,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ViG with MGOT alignment and SNNL fairness pruning.")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--val-csv", default=None, help="Optional validation metadata CSV.")
    parser.add_argument(
        "--test-csv",
        default=None,
        help="Optional held-out test metadata CSV. Evaluated exactly once, after training/early-stopping "
        "finishes, using the checkpoint selected on val_macro_f1 -- never used for any training-time decision.",
    )
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--label-col", default="diagnosis")
    parser.add_argument("--image-id-col", default="image_id")
    parser.add_argument("--clinical-cols", nargs="*", default=["age", "sex", "anatom_site_general"])
    parser.add_argument("--sensitive-col", default=None)
    parser.add_argument("--ita-col", default="ita")
    parser.add_argument(
        "--age-col",
        default="age",
        help="Raw metadata column holding numeric age, used for the age_group fairness attribute "
        "(e.g. ISIC2019's column is 'age_approx', not 'age' -- set this to match your CSV).",
    )
    parser.add_argument(
        "--sex-col",
        default="sex",
        help="Raw metadata column holding sex, used for the sex fairness attribute.",
    )
    parser.add_argument("--mask-col", default=None, help="Optional CSV column containing lesion mask paths.")
    parser.add_argument("--mask-dir", default=None, help="Optional directory containing lesion masks.")
    parser.add_argument(
        "--mask-mode",
        default="hard_qc",
        choices=["none", "raw", "hard_qc", "soft"],
        help="How region features consult mask_available/mask_quality (see GraphBuildConfig.mask_mode "
        "in graph_builder.py). 'hard_qc' (default) reproduces pre-existing behavior exactly. 'raw' and "
        "'soft' automatically imply --ignore-mask-qc unless it's passed explicitly, so QC-failing masks "
        "aren't hidden from them. For a clean mask-mode ablation, also pass --align-weight 0 and leave "
        "--prune-rate at its default 0, so SNNL pruning/alignment don't confound the comparison.",
    )
    parser.add_argument(
        "--region-mode",
        default="hard",
        choices=["hard", "soft"],
        help="'hard' (default): threshold + one-hot core/boundary/surrounding, as before. "
        "'soft': continuous per-node region scores (see --region-softness).",
    )
    parser.add_argument(
        "--region-softness",
        type=float,
        default=0.05,
        help="Sharpness of --region-mode soft's sigmoids; smaller values approach 'hard' thresholding.",
    )
    parser.add_argument(
        "--ignore-mask-qc",
        action="store_true",
        help="Load the real lesion mask even when the QC mask_available column says False, instead of "
        "zeroing it out. Forwarded to DataConfig.ignore_mask_qc. Implied automatically by "
        "--mask-mode raw/soft; pass this explicitly to force it under --mask-mode none/hard_qc too.",
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible training.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet50", "efficientnet_b0"])
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--grid-size", type=int, default=4)
    parser.add_argument("--knn-k", type=int, default=4)
    parser.add_argument("--node-dim", type=int, default=256)
    parser.add_argument("--node-mode", default="grid", choices=["grid", "superpixel"])
    parser.add_argument("--edge-mode", default="spatial_knn", choices=["knn", "spatial", "spatial_knn"])
    parser.add_argument("--spatial-connectivity", type=int, default=4, choices=[4, 8])
    parser.add_argument("--no-node-position", action="store_true")
    parser.add_argument("--no-region-type", action="store_true")
    parser.add_argument("--core-threshold", type=float, default=0.67)
    parser.add_argument("--surrounding-threshold", type=float, default=0.05)
    parser.add_argument("--superpixel-segments", type=int, default=32)
    parser.add_argument("--superpixel-compactness", type=float, default=10.0)
    parser.add_argument(
        "--unknown-sensitive-value",
        default="unknown",
        help="Label used for samples whose sensitive attribute could not be measured. Samples in this "
        "bucket are excluded from group-fairness metrics, since it denotes a failed measurement "
        "rather than a demographic group.",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument(
        "--backbone-trainable-blocks",
        type=int,
        default=0,
        help="How many trailing backbone modules receive gradient. 0 (default) keeps the backbone "
        "fully frozen, reproducing prior behaviour. 1 unfreezes ResNet's layer4 (8.4M of 11.2M "
        "backbone parameters); 2 adds layer3; -1 unfreezes everything. Batch-norm running "
        "statistics stay frozen in all cases.",
    )
    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=None,
        help="Separate learning rate for unfrozen backbone parameters (default: --lr / 10). "
        "Fine-tuning pretrained features at the head's learning rate typically destroys them.",
    )
    parser.add_argument(
        "--lr-schedule",
        default="constant",
        choices=["constant", "cosine"],
        help="'cosine' anneals the learning rate to zero over --epochs. 'constant' (default) "
        "reproduces prior behaviour.",
    )
    parser.add_argument(
        "--knn-feature-source",
        default="visual",
        choices=["visual", "full"],
        help="Representation the cosine-KNN graph is built from. 'visual' (default) uses the "
        "CNN-derived tokens only, so edges mean visual similarity and switching mask_mode cannot "
        "change the topology. 'full' uses the projected node state including clinical, position "
        "and mask-region blocks, which is the pre-refactor behaviour and is retained only for "
        "legacy reproduction.",
    )
    parser.add_argument(
        "--knn-direction",
        default="neighbour_to_query",
        choices=["neighbour_to_query", "query_to_neighbour"],
        help="Orientation of KNN edges. 'neighbour_to_query' (default) is correct for PyTorch "
        "Geometric's source_to_target flow: node i aggregates over its k nearest neighbours. "
        "'query_to_neighbour' reproduces the pre-fix behaviour, under which each node aggregated "
        "over its reverse-KNN set instead.",
    )
    parser.add_argument(
        "--visual-token-mode",
        default="auto",
        choices=["auto", "avg_max"],
        help="How the feature map becomes visual tokens. 'auto' (default) concatenates average- "
        "and max-pooled maps only when the node grid is coarser than the source map; when they "
        "are the same size both pools are the identity and concatenating gives [f || f]. "
        "'avg_max' always concatenates, reproducing the pre-refactor behaviour.",
    )
    parser.add_argument(
        "--feature-stage",
        default="layer4",
        choices=["layer4", "layer3"],
        help="Residual stage supplying visual tokens. 'layer3' gives a 14x14 source map at "
        "224x224 input, so a 7x7 node grid is a genuine pooling rather than a copy.",
    )
    parser.add_argument(
        "--edge-gate",
        default="residual",
        choices=["residual", "sigmoid"],
        help="Edge-family gate on the relative neighbour feature. 'residual' is 1+tanh(w) with w "
        "initialised to zero, so the gate is exactly 1 at step 0 and the block starts as an "
        "ungated max-relative convolution. 'sigmoid' is the pre-refactor version, which starts "
        "near 0.5 and randomly per channel.",
    )
    parser.add_argument(
        "--vig-depth",
        type=int,
        default=4,
        help="Number of ViG residual blocks. Default 4, unchanged from previous runs.",
    )
    parser.add_argument(
        "--augmentation-profile",
        default="legacy",
        choices=["legacy", "conservative"],
        help="'legacy' reproduces the original augmentation exactly. 'conservative' keeps the "
        "crop near the full frame, drops the perspective warp and softens the rotation, on the "
        "grounds that both can remove or deform the lesion border the diagnosis depends on.",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=0,
        help="Linearly ramp every optimiser group from zero to its target learning rate over this "
        "many epochs before the main schedule takes over. 0 (default) disables warmup.",
    )
    parser.add_argument(
        "--sampling-mode",
        default="class_balanced",
        choices=["natural", "class_balanced", "class_balanced_sqrt", "diagnosis_tone_balanced"],
        help="How training batches are drawn. 'class_balanced' (default) equalises the diagnosis "
        "marginal and leaves tone composition at its natural proportions -- the right default for "
        "a classification model on a corpus this skewed. 'diagnosis_tone_balanced' additionally "
        "equalises every diagnosis x tone cell; that is a fairness intervention rather than a "
        "neutral preprocessing step, since a 40-image cell then receives the same expected draws "
        "as a 1,500-image one, and it belongs in an ablation rather than in the default. "
        "'natural' leaves the empirical distribution alone. Images whose tone could not be "
        "measured are never dropped, but are kept out of the group-balancing structure.",
    )
    parser.add_argument(
        "--no-fair-sampling",
        action="store_true",
        help="Deprecated alias for --sampling-mode natural. Retained so older job scripts keep "
        "working; --sampling-mode takes precedence when both are given.",
    )
    parser.add_argument(
        "--no-graph-conv",
        action="store_true",
        help="Drop the graph convolution from every ViG block, so nodes are processed independently "
        "by the feed-forward branch and never exchange information. Depth, normalisation, pooling and "
        "head are unchanged, so this isolates the contribution of message passing itself -- the "
        "non-relational control for 'does the graph structure do anything'. See also --edge-mode "
        "spatial, which keeps message passing but restricts it to grid adjacency.",
    )
    parser.add_argument("--align-weight", type=float, default=0.0)
    parser.add_argument("--text-embeddings", default=None, help="Path to cached label text embeddings tensor.")
    parser.add_argument(
        "--prune-rate",
        type=float,
        default=0.0,
        help="Fraction of sensitive channels to prune when explicitly enabled (default: disabled).",
    )
    parser.add_argument("--prune-every", type=int, default=1)
    parser.add_argument(
        "--snnl-temperature",
        default="auto",
        help="Temperature T in SNNL's exp(-d^2/T) kernel. 'auto' (default) matches T to the data's own "
        "median squared distance between graph-embedding values; a float fixes it. The previously "
        "hard-coded T=10 sits 50-75x above that scale on this project's checkpoints, flattening the "
        "kernel and compressing per-channel score spread by 2.2-6.4x -- pass --snnl-temperature 10 to "
        "reproduce it for a sensitivity analysis.",
    )
    parser.add_argument(
        "--prune-attributes",
        nargs="+",
        default=["skin_tone"],
        choices=["skin_tone", "age_group", "sex"],
        help="Attributes whose SNNL score feeds channel pruning (default: skin_tone only).",
    )
    parser.add_argument(
        "--prune-attribute-weights",
        nargs="+",
        type=float,
        default=[1.0],
        help="Weight per --prune-attributes entry (same order, same length); combined via weighted average.",
    )
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="Stop if val_macro_f1 does not improve for this many consecutive epochs "
        "(0 disables early stopping). Ignored when --val-csv is not provided.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.prune_attributes) != len(args.prune_attribute_weights):
        raise ValueError(
            "--prune-attributes and --prune-attribute-weights must have the same length "
            f"(got {len(args.prune_attributes)} attributes and {len(args.prune_attribute_weights)} weights)."
        )
    prune_attribute_weights = dict(zip(args.prune_attributes, args.prune_attribute_weights))

    # --mask-mode raw/soft need the loader to actually hand them QC-failing masks
    # (see data_loader.py's ignore_mask_qc); --mask-mode none/hard_qc don't consult
    # mask_quality/raw masks at all, so leaving this off there reproduces the
    # original zero-behavior-change path exactly.
    if args.mask_mode in ("raw", "soft"):
        args.ignore_mask_qc = True

    set_global_seed(args.seed)
    print(f"Random seed: {args.seed}", flush=True)
    print(f"Sampling mode: {resolve_sampling_mode(args)}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset, loader, graph_builder, model = build_training_objects(args)
    # Index of the "unknown" bucket for each fairness attribute, so it can be
    # excluded from group comparisons rather than treated as a seventh group.
    unknown_group_indices = {
        name: mapping.get(args.unknown_sensitive_value)
        for name, mapping in (
            ("skin_tone", dataset.sensitive_to_index),
            ("age_group", dataset.age_group_to_index),
            ("sex", dataset.sex_to_index),
        )
        if mapping.get(args.unknown_sensitive_value) is not None
    }
    if unknown_group_indices:
        print(f"Excluding unmeasured groups from fairness metrics: "
              f"{ {k: v for k, v in unknown_group_indices.items()} }", flush=True)
    _, val_loader = build_validation_objects(args, dataset, args.val_csv)
    _, test_loader = build_validation_objects(args, dataset, args.test_csv)
    graph_builder.to(device)
    model.to(device)

    text_embeddings = torch.load(args.text_embeddings, map_location="cpu") if args.text_embeddings else None
    aligner = None
    params: Iterable[nn.Parameter] = list(graph_builder.parameters()) + list(model.parameters())
    if text_embeddings is not None:
        eudermic_index = text_embeddings.size(0) - 1
        aligner = MGOTAligner(args.hidden_dim, text_embeddings.size(1), eudermic_index=eudermic_index).to(device)
        params = list(params) + list(aligner.parameters())

    # Unfrozen backbone parameters get their own, lower learning rate: pretrained
    # features are already close to a good solution and the head is not, so a
    # single rate either destroys the former or starves the latter.
    backbone_params = [p for p in graph_builder.backbone.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone_params}
    other_params = [p for p in params if id(p) not in backbone_ids]
    if backbone_params:
        backbone_lr = args.backbone_lr if args.backbone_lr is not None else args.lr / 10.0
        param_groups = [{"params": other_params, "lr": args.lr},
                        {"params": backbone_params, "lr": backbone_lr}]
        print(f"Fine-tuning {len(backbone_params)} backbone tensors "
              f"({sum(p.numel() for p in backbone_params) / 1e6:.2f}M params) at lr={backbone_lr:g}", flush=True)
    else:
        param_groups = [{"params": other_params, "lr": args.lr}]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    report_trainable_parameters(graph_builder, model, optimizer, param_groups)
    scheduler = build_scheduler(optimizer, args)
    assert_backbone_gradients(graph_builder, model, device, dataset.num_classes)

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    warn_stale_checkpoint_dir(checkpoint_dir, args)
    best_val_macro_f1: Optional[float] = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            loader,
            graph_builder,
            model,
            optimizer,
            device,
            dataset.num_classes,
            aligner,
            text_embeddings,
            args.align_weight,
        )
        epoch_metrics = {
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_cls_loss": train_metrics["cls_loss"],
            "train_align_loss": train_metrics["align_loss"],
        }

        if args.prune_rate > 0 and args.prune_every > 0 and epoch % args.prune_every == 0:
            features, attributes = collect_feature_bank(
                loader, graph_builder, model, device, attribute_names=args.prune_attributes
            )
            scores = channel_snnl_scores(
                features, attributes, prune_attribute_weights, temperature=args.snnl_temperature
            )
            channels = prune_sensitive_channels(model, scores, args.prune_rate)
            epoch_metrics["pruned_channels"] = float(channels.numel())

        val_improved = False
        if val_loader is not None:
            val_metrics = validate_one_epoch(
                val_loader,
                graph_builder,
                model,
                device,
                dataset.num_classes,
                aligner,
                text_embeddings,
                args.align_weight,
                unknown_group_indices,
            )
            epoch_metrics.update(
                {
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_cls_loss": val_metrics["cls_loss"],
                    "val_align_loss": val_metrics["align_loss"],
                }
            )
            for attr_name in PRUNE_ATTRIBUTE_BATCH_KEYS:
                for fairness_key in ("EOpp", "EOdd", "PQD", "worst_group_acc"):
                    metric_key = f"{attr_name}_{fairness_key}"
                    epoch_metrics[f"val_{metric_key}"] = val_metrics[metric_key]
            val_improved = best_val_macro_f1 is None or val_metrics["macro_f1"] > best_val_macro_f1
            if val_improved:
                best_val_macro_f1 = val_metrics["macro_f1"]
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        else:
            restore_training_mode(graph_builder, model, aligner)

        if scheduler is not None:
            scheduler.step()
            for gi, group in enumerate(optimizer.param_groups):
                epoch_metrics[f"lr_group{gi}"] = group["lr"]
            epoch_metrics["lr"] = optimizer.param_groups[0]["lr"]

        display_metrics = {key: round(value, 4) for key, value in epoch_metrics.items()}
        print({"epoch": epoch, **display_metrics}, flush=True)

        checkpoint = build_checkpoint(
            epoch,
            args,
            dataset,
            graph_builder,
            model,
            optimizer,
            aligner,
            epoch_metrics,
            best_val_macro_f1,
        )
        torch.save(checkpoint, checkpoint_dir / f"epoch_{epoch:03d}.pt")
        torch.save(checkpoint, checkpoint_dir / "last.pt")
        if val_improved:
            torch.save(checkpoint, checkpoint_dir / "best.pt")

        if (
            val_loader is not None
            and args.early_stop_patience > 0
            and epochs_without_improvement >= args.early_stop_patience
        ):
            print(
                f"Early stopping at epoch {epoch}: val_macro_f1 did not improve for "
                f"{epochs_without_improvement} epochs (best={best_val_macro_f1:.4f}).",
                flush=True,
            )
            break

    if test_loader is not None:
        best_checkpoint_path = checkpoint_dir / "best.pt"
        if val_loader is not None and best_checkpoint_path.exists():
            best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
            graph_builder.load_state_dict(best_checkpoint["graph_builder"])
            model.load_state_dict(best_checkpoint["model"])
            if aligner is not None and best_checkpoint.get("aligner") is not None:
                aligner.load_state_dict(best_checkpoint["aligner"])
            evaluated_epoch = best_checkpoint["epoch"]
        else:
            # No val set (so no best.pt was ever selected): evaluate whatever weights
            # training ended with.
            evaluated_epoch = epoch

        test_metrics = validate_one_epoch(
            test_loader,
            graph_builder,
            model,
            device,
            dataset.num_classes,
            aligner,
            text_embeddings,
            args.align_weight,
            unknown_group_indices,
        )
        test_display = {key: round(value, 4) for key, value in test_metrics.items()}
        print({"final_test": True, "evaluated_checkpoint_epoch": evaluated_epoch, **test_display}, flush=True)
        with open(checkpoint_dir / "test_results.json", "w") as handle:
            json.dump({"evaluated_checkpoint_epoch": evaluated_epoch, **test_metrics}, handle, indent=2)


if __name__ == "__main__":
    main()
