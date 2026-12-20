"""Macro-F1 and balanced accuracy restricted to a chosen SUBSET of classes
(e.g. SCC/AK/NV), computed from a trained CNNViGHybrid checkpoint's fused
(z_final) predictions on a real val/test split.

This is macro-averaging over a SUBSET of the model's native classes, not a
filtered dataset and not a class merge: every sample in the csv is still run
through the real 8-class (or however many classes the checkpoint has) model,
and the reported macro-F1/balanced accuracy average only the chosen classes'
own one-vs-rest recall/F1 (each computed against the WHOLE prediction set,
same definition classification_metrics() already uses for the full macro
average -- this just passes a shorter `labels` list). Compare against
scripts/roi_occupancy_report.py-style analyses, which instead restrict WHICH
ROWS are analysed; this script restricts WHICH CLASSES are averaged over,
using every row.

Reuses the checkpoint's OWN stored train_config (train_cnn_vig_hybrid.py's
vars(args) at training time) to rebuild the exact same data pipeline
(mask_col, mask_mode, ignore_mask_qc, img_size, ...) the model was
trained/validated with -- only --val-csv and --image-dir must be passed
explicitly, everything else comes from the checkpoint for consistency.

    python scripts/eval_class_subset_metrics.py \\
        --checkpoint outputs/cnn_vig_hybrid/cnn_vig_raw_residual_seed42/best.pt \\
        --val-csv data/processed/isic2019/split_v6_fov/val.csv \\
        --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input \\
        --classes SCC,AK,NV

Never pass a test csv here without deciding that on purpose -- this project's
standing rule is the classification test split is touched only by the
dedicated, one-time evaluate_*.py scripts, not ad hoc diagnostics.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_loader import SkinLesionDataset, make_dataloader  # noqa: E402
from evaluate_uq import (classification_metrics, build_merged_label_mapping,  # noqa: E402
                         merge_predicted_probabilities, SEVEN_CLASS_MERGE_MAP)
from models.cnn_vig_hybrid import CNNViGHybrid, CNNViGHybridConfig  # noqa: E402
from train_cnn_vig_hybrid import data_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="a CNNViGHybrid best.pt/last.pt")
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--classes", required=True,
                    help="comma-separated native class names to restrict the macro-average "
                         "to, e.g. SCC,AK,NV -- must match the checkpoint's own label_to_index")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    label_to_index = ckpt["label_to_index"]
    target_names = [c.strip() for c in args.classes.split(",") if c.strip()]
    missing = [c for c in target_names if c not in label_to_index]
    if missing:
        sys.exit(f"ERROR: class(es) {missing} not in this checkpoint's label_to_index: "
                 f"{sorted(label_to_index)}")
    target_indices = [label_to_index[c] for c in target_names]

    cfg = CNNViGHybridConfig(**ckpt["model_config"])
    model = CNNViGHybrid(cfg, pretrained=False).to(device)
    missing_keys, unexpected_keys = model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    print(f"loaded {args.checkpoint}")
    print(f"  mask_mode={cfg.mask_mode}  num_classes={cfg.num_classes}  "
         f"epoch={ckpt.get('epoch')}  best_val_macro_f1={ckpt.get('best_val_macro_f1')}")

    # Reuse the checkpoint's OWN train_config for every data-pipeline setting
    # (mask_col, ignore_mask_qc, img_size, mask_mode, roi_scale, ...) other
    # than the two paths explicitly given on this command line -- the exact
    # same pipeline train_cnn_vig_hybrid.py's data_config() would build for
    # this run, not a re-guessed approximation.
    train_config = dict(ckpt.get("train_config", {}))
    train_config["image_dir"] = args.image_dir
    data_args = SimpleNamespace(**train_config)

    val_ds = SkinLesionDataset(data_config(args.val_csv, data_args, augment=False),
                               label_to_index=label_to_index)
    val_loader = make_dataloader(val_ds, args.batch_size, args.num_workers,
                                 sampling_mode="natural", shuffle=False)
    print(f"val rows: {len(val_ds)}")

    preds, probs, trues = [], [], []
    with torch.no_grad():
        for batch in val_loader:
            image = batch["image"].to(device, non_blocking=True)
            lesion_mask = batch["lesion_mask"].to(device, non_blocking=True)
            mask_available = batch["mask_available"].to(device, non_blocking=True)
            mask_quality = batch["mask_quality"].to(device, non_blocking=True)
            mask_quality_missing = batch["mask_quality_missing"].to(device, non_blocking=True)
            out = model(image, lesion_masks=lesion_mask, mask_available=mask_available,
                       mask_quality=mask_quality, mask_quality_missing=mask_quality_missing)
            preds.append(out["logits"].argmax(-1).cpu())
            probs.append(torch.softmax(out["logits"], dim=-1).cpu())
            trues.append(batch["label"])
    y_pred = torch.cat(preds).numpy()
    y_pred_probs = torch.cat(probs).numpy()
    y_true = torch.cat(trues).numpy()

    all_labels = list(range(cfg.num_classes))
    m_all = classification_metrics(y_true, y_pred, labels=all_labels)
    print()
    print(f"overall ({cfg.num_classes}-class, fused/z_final) macro_f1={m_all['f1_macro']:.4f}  "
         f"balanced_accuracy={m_all['sensitivity_macro']:.4f}  accuracy={m_all['accuracy']:.4f}")

    print()
    print(f"per-class breakdown for {target_names} (each computed one-vs-rest over the FULL "
         f"{len(y_true)}-row prediction set, same definition as the macro average below):")
    index_to_label = {v: k for k, v in label_to_index.items()}
    for idx in target_indices:
        support = int((y_true == idx).sum())
        m_one = classification_metrics(y_true, y_pred, labels=[idx])
        print(f"  {index_to_label[idx]:8s} support={support:5d}  "
             f"f1={m_one['f1_macro']:.4f}  recall={m_one['sensitivity_macro']:.4f}  "
             f"specificity={m_one['specificity_macro']:.4f}")

    m_subset = classification_metrics(y_true, y_pred, labels=target_indices)
    print()
    print(f"restricted to {target_names} only:")
    print(f"  macro_f1           = {m_subset['f1_macro']:.4f}")
    print(f"  balanced_accuracy  = {m_subset['sensitivity_macro']:.4f}  (mean recall over "
         f"just these classes)")

    # Correctly-computed 7-class (AK+SCC -> AKIEC) view, for free, from the
    # SAME predictions already loaded above -- sums softmax probability mass
    # into AKIEC BEFORE argmax (merge_predicted_probabilities), NOT by
    # relabelling the native argmax winner, which undercounts AKIEC whenever
    # AK+SCC's combined mass beats the true native winner without either
    # doing so alone. If this checkpoint's own history.csv/best_7class.pt
    # was produced before this fix, THIS number is the trustworthy one for
    # that exact epoch's weights, even though it cannot tell you whether a
    # DIFFERENT epoch would have scored higher (history.csv's own per-epoch
    # _7class column was computed with the old, biased method throughout).
    if {"AK", "SCC"} & set(label_to_index):
        merged_index_remap, merged_label_to_index = build_merged_label_mapping(
            label_to_index, SEVEN_CLASS_MERGE_MAP)
        y_pred_merged = merge_predicted_probabilities(y_pred_probs, merged_index_remap,
                                                       len(merged_label_to_index))
        m7 = classification_metrics(merged_index_remap[y_true], y_pred_merged,
                                    labels=list(range(len(merged_label_to_index))))
        print()
        print(f"7-class (AK+SCC->AKIEC), CORRECTLY computed (probability-sum-then-argmax, "
             f"see evaluate_uq.py::merge_predicted_probabilities):")
        print(f"  macro_f1           = {m7['f1_macro']:.4f}")
        print(f"  balanced_accuracy  = {m7['sensitivity_macro']:.4f}")
        print(f"  accuracy           = {m7['accuracy']:.4f}")


if __name__ == "__main__":
    main()
