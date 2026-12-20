"""
Standalone performance-oriented CNN. ResNet-50 at 320px, image only.

This file exists to answer one question -- how well can a straightforward
convolutional classifier do on this split -- and deliberately shares nothing
with the graph experiments beyond the dataset utilities. It builds no graph,
reads no mask, uses no clinical metadata, and computes no fairness metric. It
writes to its own output directory and overwrites nothing.

Protocol commitments, enforced in code rather than by convention:

  * The test CSV is never opened. This script has no --test-csv argument and no
    code path that could load one. Test evaluation is a separate command,
    evaluate_cnn_performance.py, run once after training has finished.
  * The checkpoint is selected on validation macro-F1 and nothing else.
  * BatchNorm layers stay in eval mode for the whole of training, including
    inside model.train(), so the ImageNet running statistics are not overwritten
    by batches drawn from a class-balanced sampler. The convolutional weights in
    layer3 and layer4 still receive gradients; a startup assertion checks both
    halves of that claim.

Fixed recipe, no search. Usage:

    python train_cnn_performance.py \
        --metadata-csv data/processed/isic2019/split_v6_fov/train.csv \
        --val-csv      data/processed/isic2019/split_v6_fov/val.csv \
        --image-dir    data/raw/isic2019/train_images/ISIC_2019_Training_Input \
        --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torchvision.models import resnet50, ResNet50_Weights

from data_loader import DataConfig, SkinLesionDataset, make_dataloader
from evaluate_uq import (classification_metrics, build_merged_label_mapping,
                         merge_predicted_probabilities, SEVEN_CLASS_MERGE_MAP)


def set_global_seed(seed: int) -> None:
    """Identical to train_prune.set_global_seed, restated rather than imported.

    train_prune pulls in graph_builder and torch_geometric; this file builds no
    graph, and an image-only classifier should not fail to start because a
    graph library is missing or mismatched in the environment.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Trained at three different rates: the head is new, layer4 is the most
# task-specific pretrained stage, layer3 the least.
LR_LAYER3, LR_LAYER4, LR_HEAD = 1e-5, 3e-5, 3e-4
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS, MAX_EPOCHS, PATIENCE = 5, 50, 10
GRAD_CLIP = 1.0
DROPOUT = 0.30
IMG_SIZE = 320
POOLED_DIM = 2048


class ResNet50Classifier(nn.Module):
    """ResNet-50 trunk with the torchvision FC replaced by dropout + linear."""

    def __init__(self, num_classes: int, pretrained: bool = True,
                 dropout: float = DROPOUT):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        net = resnet50(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4
        # torchvision's own avgpool is already adaptive; naming it here keeps
        # the pooled width explicit at the point the head is built.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(POOLED_DIM, num_classes))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.stem(image)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        return self.head(torch.flatten(self.pool(x), 1))

    def freeze_schedule(self) -> None:
        """conv1/bn1/layer1/layer2 frozen; layer3, layer4 and head trainable."""
        for p in self.parameters():
            p.requires_grad_(True)
        for module in (self.stem, self.layer1, self.layer2):
            for p in module.parameters():
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        """Override so BatchNorm never re-enters training mode.

        nn.Module.train() walks the whole tree, so a plain model.train() would
        put every BatchNorm back into training mode each epoch and let the
        running statistics drift -- including in the frozen stem, whose
        parameters have requires_grad=False but whose buffers are not
        parameters and are updated regardless. With a class-balanced sampler the
        batch statistics are not those of the corpus, so that drift is a silent
        distribution shift. Overriding here means no call site can undo it.
        """
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self


def report_trainable(model: ResNet50Classifier) -> Dict[str, Dict[str, int]]:
    stages = {"stem": model.stem, "layer1": model.layer1, "layer2": model.layer2,
              "layer3": model.layer3, "layer4": model.layer4, "head": model.head}
    report = {}
    print("\ntrainable parameters by stage:")
    for name, mod in stages.items():
        total = sum(p.numel() for p in mod.parameters())
        train = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        report[name] = {"total": total, "trainable": train}
        print(f"  {name:<8} {train:>12,} / {total:>12,} trainable")
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  {'TOTAL':<8} {train:>12,} / {total:>12,} trainable\n")

    # The freeze schedule is the experiment; assert it rather than trust it.
    for name in ("stem", "layer1", "layer2"):
        assert report[name]["trainable"] == 0, f"{name} should be frozen, has trainable parameters"
    for name in ("layer3", "layer4", "head"):
        assert report[name]["trainable"] == report[name]["total"], \
            f"{name} should be fully trainable, only {report[name]['trainable']} of {report[name]['total']} are"
    return report


def assert_gradients_reach_backbone(model, device, num_classes: int) -> None:
    """One synthetic step: layer3 and layer4 must receive non-zero gradients.

    Run before training and discarded afterwards. The RNG is snapshotted and
    restored so this check cannot alter the trajectory of the real run.
    """
    rng = (torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
           np.random.get_state(), __import__("random").getstate())
    try:
        model.train()
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, device=device)
        y = torch.randint(0, num_classes, (2,), device=device)
        nn.functional.cross_entropy(model(x), y).backward()
        for name in ("layer3", "layer4"):
            grads = [p.grad for p in getattr(model, name).parameters() if p.grad is not None]
            assert grads, f"{name} received no gradient at all"
            norm = sum(float(g.abs().sum()) for g in grads)
            assert norm > 0, f"{name} gradients are all zero"
            print(f"  gradient check: {name} grad L1 = {norm:.4e}")
        for name in ("stem", "layer1", "layer2"):
            for p in getattr(model, name).parameters():
                assert p.grad is None or float(p.grad.abs().sum()) == 0, \
                    f"{name} is frozen but received a gradient"
        print("  gradient check: frozen stages received none\n")
    finally:
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(rng[0])
        if rng[1] is not None:
            torch.cuda.set_rng_state_all(rng[1])
        np.random.set_state(rng[2])
        __import__("random").setstate(rng[3])


def build_scheduler(optimizer, epochs: int, warmup: int) -> LambdaLR:
    def factor(epoch: int) -> float:
        if warmup and epoch < warmup:
            return (epoch + 1) / warmup
        # (epoch - warmup + 1) rather than (epoch - warmup): warmup already
        # reaches factor 1.0 at its last epoch, so starting the cosine at 1.0
        # would hold the peak rate for two epochs instead of one.
        span = max(epochs - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup + 1) / span))
    return LambdaLR(optimizer, factor)


def data_config(csv_path: str, args, augment: bool) -> DataConfig:
    """Image-only: no mask, no sensitive attribute, no clinical columns.

    clinical_cols is empty and mask_col unset, so the dataset yields an empty
    clinical block and an all-zero mask that this model never reads.
    """
    return DataConfig(
        metadata_csv=csv_path,
        image_dir=args.image_dir,
        label_col=args.label_col,
        image_id_col=args.image_id_col,
        clinical_cols=(),
        sensitive_col=None,
        ita_col=None,
        age_col=None,
        sex_col=None,
        mask_col=None,
        img_size=IMG_SIZE,
        augment=augment,
        augmentation_profile="conservative",
        compute_ita_if_missing=False,
    )


@torch.no_grad()
def evaluate(loader, model, device, num_classes: int,
            merged_index_remap: Optional[np.ndarray] = None,
            num_merged_classes: Optional[int] = None) -> Dict[str, float]:
    """merged_index_remap/num_merged_classes (see build_merged_label_mapping,
    SEVEN_CLASS_MERGE_MAP in evaluate_uq.py): when given, ALSO computes
    accuracy/balanced_accuracy/macro_f1 a second time in the merged (7-class,
    AK+SCC -> AKIEC) label space -- returned under "_7class"-suffixed keys.
    The merged-space PREDICTION is computed via merge_predicted_probabilities
    (sum each sample's softmax probability mass into its merged super-class,
    THEN argmax) -- not by relabelling the native argmax winner, which looks
    equivalent but systematically undercounts a merged class whenever its
    probability mass is split across >1 native class (see that function's
    docstring). True labels ARE remapped by simple lookup (merged_index_remap
    [y_true]) -- a ground-truth label is not a distribution. Purely a
    secondary reporting view: never affects the native metrics above,
    training, or best.pt's own selection criterion (still "the checkpoint is
    selected on validation macro-F1 and nothing else", in the NATIVE space --
    see this file's own docstring).
    """
    model.eval()
    preds, probs, trues = [], [], []
    for batch in loader:
        logits = model(batch["image"].to(device, non_blocking=True))
        preds.append(logits.argmax(dim=-1).cpu())
        probs.append(torch.softmax(logits, dim=-1).cpu())
        trues.append(batch["label"])
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(trues).numpy()
    m = classification_metrics(y_true, y_pred, labels=list(range(num_classes)))
    # classification_metrics names these f1_macro and sensitivity_macro; the
    # latter is the mean of the per-class recalls, which is balanced accuracy.
    out = {"accuracy": m["accuracy"], "balanced_accuracy": m["sensitivity_macro"],
          "macro_f1": m["f1_macro"]}
    if merged_index_remap is not None:
        y_pred_probs = torch.cat(probs).numpy()
        y_pred_merged = merge_predicted_probabilities(y_pred_probs, merged_index_remap,
                                                       num_merged_classes)
        m7 = classification_metrics(merged_index_remap[y_true], y_pred_merged,
                                    labels=list(range(num_merged_classes)))
        out.update({"accuracy_7class": m7["accuracy"],
                   "balanced_accuracy_7class": m7["sensitivity_macro"],
                   "macro_f1_7class": m7["f1_macro"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata-csv", required=True, help="TRAIN split csv")
    ap.add_argument("--val-csv", required=True, help="VALIDATION split csv")
    ap.add_argument("--image-dir", required=True)
    # There is deliberately no --test-csv. Test is a separate script.
    ap.add_argument("--output-root", default="outputs/cnn_performance")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--image-id-col", default="image")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    # Regularisation. The defaults reproduce the first run exactly; the training
    # history of that run shows train loss falling to 0.022 while validation
    # macro-F1 stops improving after epoch 9, so these are the knobs a second
    # recipe should move.
    ap.add_argument("--dropout", type=float, default=DROPOUT)
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    args = ap.parse_args()

    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run = args.run_name or f"resnet50_320_seed{args.seed}"
    out_dir = Path(args.output_root) / run
    # Never overwrite a finished run: a silently clobbered checkpoint is the
    # one failure that cannot be detected from the logs afterwards.
    if (out_dir / "best.pt").exists():
        sys.exit(f"ERROR: {out_dir/'best.pt'} already exists. "
                 f"Pass --run-name to use a different directory, or move the old one aside.")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SkinLesionDataset(data_config(args.metadata_csv, args, augment=True))
    val_ds = SkinLesionDataset(
        data_config(args.val_csv, args, augment=False),
        label_to_index=train_ds.label_to_index,
    )
    num_classes = train_ds.num_classes
    if num_classes != len(train_ds.label_to_index):
        sys.exit(f"ERROR: num_classes={num_classes} disagrees with label map of "
                 f"size {len(train_ds.label_to_index)}")
    print(f"classes ({num_classes}): "
          + ", ".join(f"{k}={v}" for k, v in sorted(train_ds.label_to_index.items(),
                                                    key=lambda kv: kv[1])))
    print(f"train {len(train_ds)} images | val {len(val_ds)} images")

    # Secondary 7-class (AK+SCC -> AKIEC) evaluation/checkpoint, alongside
    # (never instead of) the native num_classes-class metrics above -- see
    # evaluate_uq.py's build_merged_label_mapping/SEVEN_CLASS_MERGE_MAP.
    merged_index_remap, merged_label_to_index = build_merged_label_mapping(
        train_ds.label_to_index, SEVEN_CLASS_MERGE_MAP)
    num_merged_classes = len(merged_label_to_index)
    print(f"7-class merge (AK+SCC -> AKIEC) -> {num_merged_classes} merged classes: " +
          ", ".join(f"{k}={v}" for k, v in
                    sorted(merged_label_to_index.items(), key=lambda kv: kv[1])))
    if not ({"AK", "SCC"} & set(train_ds.label_to_index)):
        print("  WARNING: neither AK nor SCC is present in this split's classes -- "
             "the 7-class view is identical to the native one.", flush=True)

    generator = torch.Generator().manual_seed(args.seed)
    # make_dataloader sets shuffle=False whenever a sampler is present, so the
    # class-balanced sampler and shuffle cannot both be active.
    train_loader = make_dataloader(train_ds, args.batch_size, args.num_workers,
                                   sampling_mode="class_balanced", shuffle=True,
                                   generator=generator)
    val_loader = make_dataloader(val_ds, args.batch_size, args.num_workers,
                                 sampling_mode="natural", shuffle=False)

    model = ResNet50Classifier(num_classes, pretrained=not args.no_pretrained,
                               dropout=args.dropout).to(device)
    model.freeze_schedule()
    param_report = report_trainable(model)
    assert_gradients_reach_backbone(model, device, num_classes)

    optimizer = AdamW([
        {"params": model.layer3.parameters(), "lr": LR_LAYER3, "name": "layer3"},
        {"params": model.layer4.parameters(), "lr": LR_LAYER4, "name": "layer4"},
        {"params": model.head.parameters(), "lr": LR_HEAD, "name": "head"},
    ], weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, MAX_EPOCHS, WARMUP_EPOCHS)
    use_amp = torch.cuda.is_available() and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    config = {"model": "resnet50", "img_size": IMG_SIZE, "pooled_dim": POOLED_DIM,
              "dropout": args.dropout, "lr_layer3": LR_LAYER3, "lr_layer4": LR_LAYER4,
              "lr_head": LR_HEAD, "weight_decay": args.weight_decay,
              "label_smoothing": args.label_smoothing,
              "warmup_epochs": WARMUP_EPOCHS, "max_epochs": MAX_EPOCHS,
              "early_stop_patience": PATIENCE, "grad_clip": GRAD_CLIP,
              "sampling_mode": "class_balanced", "augmentation_profile": "conservative",
              "batchnorm": "frozen (eval) throughout training",
              "uses_mask": False, "uses_clinical": False, "uses_sensitive_attributes": False,
              "selection_metric": "val_macro_f1", "amp": use_amp,
              "trainable_parameters": param_report, "args": vars(args),
              # Provenance for best_7class.pt (and every other checkpoint) --
              # how to reconstruct the SAME merged label space this run's
              # val_*_7class columns used.
              "seven_class_merge_map": SEVEN_CLASS_MERGE_MAP,
              "merged_label_to_index": merged_label_to_index}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    history_path = out_dir / "history.csv"
    fields = ["epoch", "train_loss", "val_accuracy", "val_balanced_accuracy",
              "val_macro_f1",
              # Secondary 7-class view (AK+SCC -> AKIEC) of the SAME
              # predictions as the native val_* columns above -- never fed
              # back into training or best.pt's own (native) selection.
              "val_accuracy_7class", "val_balanced_accuracy_7class", "val_macro_f1_7class",
              "lr_layer3", "lr_layer4", "lr_head"]
    with history_path.open("w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=fields).writeheader()

    best_f1, best_epoch, stale = -1.0, -1, 0
    # Independent of the native tracker/early-stopping above -- own
    # best_7class.pt, saved alongside (never instead of) best.pt. Does not
    # participate in early stopping/patience at all (that stays governed
    # solely by the native best_f1/stale): a passive "also save whenever the
    # merged metric improves" tracker, not a second training objective.
    best_f1_7class, best_epoch_7class = -1.0, -1
    for epoch in range(MAX_EPOCHS):
        model.train()
        running, seen = 0.0, 0
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss) * labels.size(0)
            seen += labels.size(0)
        train_loss = running / max(seen, 1)

        va = evaluate(val_loader, model, device, num_classes,
                     merged_index_remap=merged_index_remap, num_merged_classes=num_merged_classes)
        lrs = {g.get("name", str(i)): g["lr"] for i, g in enumerate(optimizer.param_groups)}
        print(f"epoch {epoch:3d}  train_loss {train_loss:.4f}  "
              f"val_acc {va['accuracy']:.4f}  val_bacc {va['balanced_accuracy']:.4f}  "
              f"val_macroF1 {va['macro_f1']:.4f}  "
              f"lr[l3/l4/head] {lrs['layer3']:.2e}/{lrs['layer4']:.2e}/{lrs['head']:.2e}",
              flush=True)
        print(f"  7-class (AK+SCC->AKIEC) val_acc {va['accuracy_7class']:.4f}  "
              f"val_bacc {va['balanced_accuracy_7class']:.4f}  "
              f"val_macroF1 {va['macro_f1_7class']:.4f}", flush=True)
        with history_path.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=fields).writerow({
                "epoch": epoch, "train_loss": train_loss,
                "val_accuracy": va["accuracy"],
                "val_balanced_accuracy": va["balanced_accuracy"],
                "val_macro_f1": va["macro_f1"],
                "val_accuracy_7class": va["accuracy_7class"],
                "val_balanced_accuracy_7class": va["balanced_accuracy_7class"],
                "val_macro_f1_7class": va["macro_f1_7class"],
                "lr_layer3": lrs["layer3"], "lr_layer4": lrs["layer4"], "lr_head": lrs["head"]})

        scheduler.step()
        torch.save({"epoch": epoch, "model": model.state_dict(), "config": config,
                    "label_to_index": train_ds.label_to_index,
                    "val_macro_f1": va["macro_f1"]}, out_dir / "last.pt")

        # Selection is on macro-F1 alone. Accuracy is logged, never compared.
        if va["macro_f1"] > best_f1:
            best_f1, best_epoch, stale = va["macro_f1"], epoch, 0
            torch.save({"epoch": epoch, "model": model.state_dict(), "config": config,
                        "label_to_index": train_ds.label_to_index,
                        "val_macro_f1": best_f1}, out_dir / "best.pt")
            print(f"  new best val macro-F1 {best_f1:.4f} -> best.pt", flush=True)
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"early stopping: {stale} epochs without val macro-F1 improvement",
                      flush=True)
                break

        # Independent of the native tracker/early-stopping above -- see
        # best_f1_7class's own comment where it's initialised.
        if va["macro_f1_7class"] > best_f1_7class:
            best_f1_7class, best_epoch_7class = va["macro_f1_7class"], epoch
            torch.save({"epoch": epoch, "model": model.state_dict(), "config": config,
                        "label_to_index": train_ds.label_to_index,
                        "merged_label_to_index": merged_label_to_index,
                        "seven_class_merge_map": SEVEN_CLASS_MERGE_MAP,
                        "val_macro_f1": va["macro_f1"],
                        "val_macro_f1_7class": best_f1_7class,
                        "selection_metric": "val_macro_f1_7class"}, out_dir / "best_7class.pt")
            print(f"  new best 7-class (AK+SCC->AKIEC) val macro-F1 {best_f1_7class:.4f} "
                 f"-> best_7class.pt", flush=True)

    print(f"\nbest val macro-F1 {best_f1:.4f} at epoch {best_epoch}")
    print(f"best 7-class (AK+SCC->AKIEC) val macro-F1 {best_f1_7class:.4f} at epoch {best_epoch_7class}")
    print(f"wrote {out_dir}/best.pt, best_7class.pt, last.pt, config.json, history.csv")
    print("\nTest has not been touched. Evaluate it once with:")
    print(f"  python evaluate_cnn_performance.py --checkpoint {out_dir}/best.pt \\")
    print(f"      --test-csv <split>/test.csv --image-dir {args.image_dir}")


if __name__ == "__main__":
    main()
