"""Re-evaluate an EXISTING train_cnn_performance.py checkpoint (no retraining)
on val.csv, computing both native and 7-class (AK+SCC -> AKIEC) macro-F1 /
balanced accuracy / accuracy. Inference-only -- for checkpoints trained
before the 7-class merge existed, so their native best.pt/history.csv never
had it. Never touches the test split.

    python scripts/eval_cnn_performance_7class.py \\
        --checkpoint outputs/cnn_performance/resnet50_320_seed42/best.pt \\
        --val-csv data/processed/isic2019/split_v6_fov/val.csv \\
        --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_loader import DataConfig, SkinLesionDataset, make_dataloader  # noqa: E402
from evaluate_uq import (build_merged_label_mapping, classification_metrics,  # noqa: E402
                         merge_predicted_probabilities, SEVEN_CLASS_MERGE_MAP)
from train_cnn_performance import IMG_SIZE, ResNet50Classifier  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    label_to_index = ckpt["label_to_index"]
    num_classes = len(label_to_index)
    train_args = (ckpt.get("config") or {}).get("args", {})
    label_col = train_args.get("label_col", "label")
    image_id_col = train_args.get("image_id_col", "image")

    model = ResNet50Classifier(num_classes, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {args.checkpoint}")
    print(f"  epoch={ckpt.get('epoch')}  val_macro_f1(native, at save time)={ckpt.get('val_macro_f1')}")
    print(f"  classes ({num_classes}): " +
         ", ".join(f"{k}={v}" for k, v in sorted(label_to_index.items(), key=lambda kv: kv[1])))

    merged_index_remap, merged_label_to_index = build_merged_label_mapping(
        label_to_index, SEVEN_CLASS_MERGE_MAP)
    print(f"  7-class merge (AK+SCC -> AKIEC) -> {len(merged_label_to_index)} merged classes: " +
         ", ".join(f"{k}={v}" for k, v in sorted(merged_label_to_index.items(), key=lambda kv: kv[1])))

    val_ds = SkinLesionDataset(
        DataConfig(metadata_csv=args.val_csv, image_dir=args.image_dir,
                  label_col=label_col, image_id_col=image_id_col,
                  clinical_cols=(), sensitive_col=None, ita_col=None,
                  age_col=None, sex_col=None, mask_col=None,
                  img_size=IMG_SIZE, augment=False,
                  augmentation_profile="conservative", compute_ita_if_missing=False),
        label_to_index=label_to_index)
    val_loader = make_dataloader(val_ds, args.batch_size, args.num_workers,
                                 sampling_mode="natural", shuffle=False)
    print(f"  val rows: {len(val_ds)}")

    preds, probs, trues = [], [], []
    with torch.no_grad():
        for batch in val_loader:
            logits = model(batch["image"].to(device, non_blocking=True))
            preds.append(logits.argmax(dim=-1).cpu())
            probs.append(torch.softmax(logits, dim=-1).cpu())
            trues.append(batch["label"])
    y_pred = torch.cat(preds).numpy()
    y_pred_probs = torch.cat(probs).numpy()
    y_true = torch.cat(trues).numpy()

    m_native = classification_metrics(y_true, y_pred, labels=list(range(num_classes)))
    # Merged-space prediction: sum per-class probability mass into the merged
    # super-class BEFORE argmax -- NOT merged_index_remap[y_pred] (relabelling
    # the native argmax winner), which looks equivalent but systematically
    # undercounts AKIEC whenever AK+SCC's combined mass beats the true native
    # winner without either individually doing so. See
    # evaluate_uq.py::merge_predicted_probabilities's docstring.
    y_pred_merged = merge_predicted_probabilities(y_pred_probs, merged_index_remap,
                                                  len(merged_label_to_index))
    m_merged = classification_metrics(merged_index_remap[y_true], y_pred_merged,
                                      labels=list(range(len(merged_label_to_index))))

    print()
    print(f"NATIVE ({num_classes}-class): macro_f1={m_native['f1_macro']:.4f}  "
         f"balanced_accuracy={m_native['sensitivity_macro']:.4f}  "
         f"accuracy={m_native['accuracy']:.4f}")
    print(f"7-CLASS (AK+SCC->AKIEC):     macro_f1={m_merged['f1_macro']:.4f}  "
         f"balanced_accuracy={m_merged['sensitivity_macro']:.4f}  "
         f"accuracy={m_merged['accuracy']:.4f}")


if __name__ == "__main__":
    main()
