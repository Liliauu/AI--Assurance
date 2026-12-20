"""ONE-TIME, LOCKED test-set evaluation for a models/cnn_vig_hybrid.py
checkpoint (none / raw_residual / soft_residual / prob_geom_* / ROI dual).

This is the final evaluation this project's methods chapter commits to: run
once, after every model variant and checkpoint-selection rule has been fixed
on validation data, and never rerun to "check" a different choice afterwards.
Two things enforce that discipline in code rather than leaving it to
discipline alone:

1.  ``assert_test_split_unseen`` (from evaluate_uq.py, model-
    agnostic) refuses a --test-csv that matches the checkpoint's own recorded
    train_csv or val_csv -- the mistake that would otherwise look like an
    unusually good result rather than like a mistake.
2.  This script refuses to overwrite an existing --output-json. A second run
    against the same output path is treated the same as training's own
    refusal to overwrite best.pt: move the old file aside if a rerun is truly
    intended, rather than silently replacing the one locked result.

Reporting follows Chapter 3 exactly:

- The PRIMARY predictive metric is seven-class (AK+SCC -> AKIEC) macro-F1,
  computed correctly: per-sample softmax probabilities are summed into their
  seven-class aggregate BEFORE arg-max (evaluate_uq.py::
  merge_predicted_probabilities), not by relabelling the eight-class arg-max
  winner -- the same bug this project found and fixed in the training
  scripts' own validation-time evaluation. Native eight-class metrics are
  reported alongside, separately, never mixed into the same average.
- AUROC is macro one-versus-rest, computed from the aggregated seven-class
  probabilities directly (never from hard predictions, never as a sum of
  per-class AUCs). A class with no positive or no negative examples leaves
  its own AUC undefined and is excluded from that macro average, which is
  reported as not estimable if too few classes remain -- this is a DIFFERENT
  convention from macro-F1's own (precision/recall/F1 clamp a zero
  denominator to 0 rather than leaving it undefined; see branch_metrics /
  evaluate_uq.py::macro_from_table).
- Sex fairness (EOpp1, EOpp0, EOdd -- the signed-sum convention, literature
  definitions) is computed on the SAME seven-class predictions as the
  predictive analysis, for female vs male; rows with unrecorded sex are
  retained in every predictive metric and excluded only from this
  comparison.
- Reuses model/config loading and the ROI-aware / mask-prob-aware forward
  pass from scripts/eval_cnn_vig_hybrid_sex_fairness.py rather than a second
  implementation: everything about how the checkpoint was trained (mask_mode,
  mask_col, ignore_mask_qc, column names, whether a second ROI view is
  needed) is read from the checkpoint's own stored train_config, never
  re-guessed or defaulted.

    python evaluate_cnn_vig_hybrid_test.py \\
        --checkpoint outputs/cnn_vig_hybrid/cnn_vig_raw_residual_seed42/best.pt \\
        --test-csv data/processed/isic2019/split_v6_fov/test.csv \\
        --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input \\
        --output-json outputs/cnn_vig_hybrid/cnn_vig_raw_residual_seed42/test_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_cnn_vig_hybrid_sex_fairness import collect, rebuild_model  # noqa: E402
from evaluate_uq import assert_test_split_unseen, resolve_sex_indices  # noqa: E402
from evaluate_uq import (  # noqa: E402
    SEVEN_CLASS_MERGE_MAP, average_across_sex_groups, binary_group_fairness,
    branch_metrics, build_merged_label_mapping, macro_auroc, merged_branch_metrics,
)
from data_loader import DataConfig, SkinLesionDataset, make_dataloader  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--female-name", default="female")
    ap.add_argument("--male-name", default="male")
    ap.add_argument("--unknown-name", default="unknown")
    ap.add_argument("--allow-rerun", action="store_true",
                    help="Permit overwriting an existing --output-json. Off by default: a "
                         "second run against the same path is far more likely to be a mistake "
                         "(or an attempt to 'check' a changed decision) than an intended rerun.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output_json)
    if out_path.exists() and not args.allow_rerun:
        sys.exit(f"ERROR: {out_path} already exists. This script evaluates the test split "
                 f"exactly once per checkpoint; move the existing file aside (or pass "
                 f"--allow-rerun if this is a deliberate, documented exception) rather than "
                 f"silently replacing a locked result.")
    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    assert_test_split_unseen(ckpt, args.test_csv)
    model = rebuild_model(ckpt, device)
    cfg = model.config
    num_classes = cfg.num_classes
    train_cfg = ckpt.get("train_config", {})

    label_to_index = ckpt["label_to_index"]
    sex_to_index = ckpt["sex_to_index"]
    index_to_label = {v: k for k, v in label_to_index.items()}
    index_to_sex = {v: k for k, v in sex_to_index.items()}
    codes = resolve_sex_indices(sex_to_index, args.female_name, args.male_name, args.unknown_name)

    merged_index_remap, merged_label_to_index = build_merged_label_mapping(
        label_to_index, SEVEN_CLASS_MERGE_MAP)
    num_merged = len(merged_label_to_index)

    print(f"checkpoint    {args.checkpoint}")
    print(f"  epoch={ckpt.get('epoch')}  selection={ckpt.get('selection_metric')}  "
         f"mask_mode={cfg.mask_mode}  alpha={model.alpha.item():.4f}")
    print(f"  native classes ({num_classes}): " +
         ", ".join(f"{k}={v}" for k, v in sorted(label_to_index.items(), key=lambda kv: kv[1])))
    print(f"  merged classes ({num_merged}): " +
         ", ".join(f"{k}={v}" for k, v in sorted(merged_label_to_index.items(), key=lambda kv: kv[1])))

    use_mask_prob = bool(train_cfg.get("mask_prob_col"))
    use_roi = cfg.mask_mode == "prob_geom_quality_roi_dual"
    dataset = SkinLesionDataset(
        DataConfig(metadata_csv=args.test_csv, image_dir=args.image_dir,
                  label_col=train_cfg.get("label_col", "label"),
                  image_id_col=train_cfg.get("image_id_col", "image"),
                  clinical_cols=(), sensitive_col=None, ita_col=None,
                  age_col=train_cfg.get("age_col", "age"), sex_col=train_cfg.get("sex_col", "sex"),
                  mask_col=train_cfg.get("mask_col"), mask_dir=train_cfg.get("mask_dir"),
                  mask_quality_col=train_cfg.get("mask_quality_col", "mask_quality"),
                  ignore_mask_qc=train_cfg.get("ignore_mask_qc", False),
                  mask_prob_col=train_cfg.get("mask_prob_col"), mask_prob_dir=train_cfg.get("mask_prob_dir"),
                  include_roi=use_roi,
                  img_size=cfg.img_size, augment=False, compute_ita_if_missing=False),
        label_to_index=label_to_index, sex_to_index=sex_to_index)
    print(f"  use_mask_prob={use_mask_prob}  use_roi={use_roi}  test rows={len(dataset)}")

    unseen = sorted(set(dataset.metadata["_sex_value"]) - set(sex_to_index))
    if unseen:
        sys.exit(f"ERROR: test csv contains sex values absent from the checkpoint mapping: "
                 f"{unseen}. They would be silently coded as {index_to_sex.get(0)!r}.")

    loader = make_dataloader(dataset, args.batch_size, args.num_workers,
                             sampling_mode="natural", shuffle=False)
    data = collect(model, loader, device, use_mask_prob=use_mask_prob, use_roi=use_roi)
    y_true, sex = data["y_true"], data["sex"]
    branches = ("fused", "cnn", "vig")

    # --- Native (eight-class) view ------------------------------------------------
    native_preds = {name: data[f"{name}_logits"].argmax(axis=1) for name in branches}
    native = {}
    for name in branches:
        m = branch_metrics(y_true, native_preds[name], num_classes)
        probs = F.softmax(torch.from_numpy(data[f"{name}_logits"]), dim=-1).numpy()
        m["macro_auroc"] = macro_auroc(y_true, probs, num_classes)
        native[name] = m
    print(f"\nNative ({num_classes}-class), n={len(y_true)}:")
    for name, m in native.items():
        print(f"  {name:<6} acc={m['accuracy']:.4f}  bAcc={m['balanced_accuracy']:.4f}  "
             f"macroF1={m['macro_f1']:.4f}  macroAUROC={m['macro_auroc']:.4f}")

    # --- Seven-class (AK+SCC -> AKIEC) view, PRIMARY ------------------------------
    merged = {}
    merged_preds = {}
    for name in branches:
        m, y_pred_merged, y_true_merged = merged_branch_metrics(
            y_true, data[f"{name}_logits"], merged_index_remap, num_merged)
        merged[name] = m
        merged_preds[name] = y_pred_merged
    print(f"\nSeven-class (AK+SCC->AKIEC), PRIMARY, n={len(y_true)}:")
    for name, m in merged.items():
        print(f"  {name:<6} acc={m['accuracy']:.4f}  bAcc={m['balanced_accuracy']:.4f}  "
             f"macroF1={m['macro_f1']:.4f}  macroAUROC={m['macro_auroc']:.4f}")

    # --- Seven-class by sex (fused branch = the model's actual output) -----------
    y_true_merged_all = merged_index_remap[y_true]
    per_sex_merged: Dict[str, Dict[str, float]] = {}
    for name, code in (("female", codes["female"]), ("male", codes["male"])):
        gmask = sex == code
        per_sex_merged[name] = branch_metrics(y_true_merged_all[gmask],
                                              merged_preds["fused"][gmask], num_merged)
    n_unknown = int((sex == codes["unknown"]).sum()) if codes["unknown"] is not None else 0
    sex_avg_merged = average_across_sex_groups(per_sex_merged)
    print(f"\nSeven-class by sex, fused (unknown sex n={n_unknown}, excluded below):")
    for name, m in per_sex_merged.items():
        print(f"  {name:<6} n={m['n']:<5} macroF1={m['macro_f1']:.4f}")
    print(f"  sex-avg macroF1={sex_avg_merged['macro_f1']:.4f}")

    keep = (sex == codes["female"]) | (sex == codes["male"])
    fairness_merged = {}
    for name in branches:
        fairness_merged[name] = binary_group_fairness(
            y_true=y_true_merged_all[keep], y_pred=merged_preds[name][keep], sensitive=sex[keep],
            num_classes=num_merged, group_a=codes["female"], group_b=codes["male"], min_support=1)
    print(f"\nSeven-class sex fairness, female vs male (n={int(keep.sum())}), "
         f"EOdd = signed-sum convention:")
    for name, f in fairness_merged.items():
        print(f"  {name:<6} EOpp1={f['EOpp1']:.4f}  EOpp0={f['EOpp0']:.4f}  EOdd={f['EOdd']:.4f}  "
             f"(classes used {f['classes_used']}/{f['classes_total']})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "test_csv": str(Path(args.test_csv).resolve()),
        "mask_mode": cfg.mask_mode, "epoch": ckpt.get("epoch"),
        "selection_metric": ckpt.get("selection_metric"),
        "alpha": data["alpha"], "n_test": len(y_true), "n_unknown_sex": n_unknown,
        "native_label_to_index": label_to_index,
        "merged_label_to_index": merged_label_to_index,
        "seven_class_merge_map": SEVEN_CLASS_MERGE_MAP,
        "native": native,
        "seven_class": merged,
        "seven_class_by_sex": {"female": per_sex_merged["female"], "male": per_sex_merged["male"],
                              "sex_avg": sex_avg_merged},
        "seven_class_fairness": fairness_merged,
    }, indent=2, default=str))
    print(f"\nwrote {out_path}")
    print("\nThis was the locked, one-time test evaluation for this checkpoint. "
         "Do not rerun against a changed model/protocol and call it the same result.")


if __name__ == "__main__":
    main()
