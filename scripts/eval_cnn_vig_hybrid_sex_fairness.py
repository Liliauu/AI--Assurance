"""Sex EOpp1/EOpp0/EOdd (literature definitions) for any
models/cnn_vig_hybrid.py::CNNViGHybrid checkpoint, on a CSV you choose --
val.csv during an ablation (this file does NOT assert the split is
untouched), or test.csv for a one-time final check.

Reuses evaluate_uq.py::binary_group_fairness and
evaluate_uq.py::resolve_sex_indices directly, rather than a second
implementation of either. Everything about how the checkpoint was trained
(mask_mode, mask_col, ignore_mask_qc, label/image-id/age/sex column names,
img_size) is read from the checkpoint's own stored train_config, not
re-guessed or defaulted -- an eval run under the wrong mask_mode would
silently score a different model than the one the checkpoint actually is.

    python scripts/eval_cnn_vig_hybrid_sex_fairness.py \
        --checkpoint outputs/cnn_vig_hybrid/cnn_vig_raw_residual_seed42/best.pt \
        --csv data/processed/isic2019/split_v6_fov/val.csv \
        --image-dir data/raw/isic2019/train_images/ISIC_2019_Training_Input
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_loader import DataConfig, SkinLesionDataset, make_dataloader  # noqa: E402
from evaluate_uq import resolve_sex_indices  # noqa: E402
from evaluate_uq import (  # noqa: E402
    SEVEN_CLASS_MERGE_MAP, average_across_sex_groups, binary_group_fairness,
    branch_metrics, build_merged_label_mapping, merged_branch_metrics,
)
from models.cnn_vig_hybrid import CNNViGHybrid, CNNViGHybridConfig  # noqa: E402


# Fields added to CNNViGHybridConfig after some checkpoints were already
# written, where the addition is purely a traceability/version tag that
# GraphBuilder never reads except to print it -- absence cannot mean "trained
# under a different architecture" for these specifically, unlike grid_size,
# node_dim, vig_depth etc., which stay fatal-if-absent below. Extend this set
# only for fields with the same property (inert for every mask_mode that
# predates them), never to silence a real architecture mismatch.
SAFE_TO_DEFAULT_IF_ABSENT = {"mask_residual_version"}


def rebuild_model(ckpt: dict, device) -> CNNViGHybrid:
    if "model_config" not in ckpt:
        raise KeyError("checkpoint has no 'model_config'; it was not written by train_cnn_vig_hybrid.py")
    stored = dict(ckpt["model_config"])
    known = {f.name for f in dataclass_fields(CNNViGHybridConfig)}
    unknown = sorted(set(stored) - known)
    absent = sorted(known - set(stored))
    if unknown:
        raise ValueError(f"checkpoint model_config has fields CNNViGHybridConfig does not define: "
                         f"{unknown}. The model definition changed after this checkpoint was written.")
    hard_absent = [f for f in absent if f not in SAFE_TO_DEFAULT_IF_ABSENT]
    if hard_absent:
        raise ValueError(f"checkpoint model_config is missing fields CNNViGHybridConfig now defines: "
                         f"{hard_absent}. Defaulting them would evaluate a different architecture "
                         f"than was trained.")
    soft_absent = [f for f in absent if f in SAFE_TO_DEFAULT_IF_ABSENT]
    if soft_absent:
        defaults = {f.name: f.default for f in dataclass_fields(CNNViGHybridConfig)
                   if f.name in soft_absent}
        print(f"  NOTE: checkpoint predates field(s) {soft_absent} -- defaulting to "
             f"{defaults} (inert for this checkpoint's own mask_mode, safe to default)")
    model = CNNViGHybrid(CNNViGHybridConfig(**stored), pretrained=False)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def collect(model: CNNViGHybrid, loader, device,
           use_mask_prob: bool = False, use_roi: bool = False) -> Dict[str, np.ndarray]:
    """use_mask_prob/use_roi gate mask_prob*/roi_* exactly as
    train_cnn_vig_hybrid.py's own evaluate() does: passing a real tensor for
    a run that never configured it (or omitting it for one that did) would
    silently score a different pipeline than the checkpoint was trained
    under, most consequentially for prob_geom_quality_roi_dual (whose ROI
    residual is entirely un-exercised, i.e. z_final == z_existing, unless
    roi_image/roi_available/roi_crop_area_ratio/mask_qc_pass are actually
    supplied here).
    """
    fused, cnn, vig = [], [], []
    y_true, sex = [], []
    image_ids: List[str] = []
    alphas: List[float] = []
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
        out = model(image, lesion_masks=lesion_mask, mask_available=mask_available,
                   mask_quality=mask_quality, mask_quality_missing=mask_quality_missing,
                   mask_prob=mask_prob, mask_prob_available=mask_prob_available,
                   roi_image=roi_image, roi_available=roi_available,
                   roi_crop_area_ratio=roi_crop_area_ratio, mask_qc_pass=mask_qc_pass)
        fused.append(out["logits"].float().cpu())
        cnn.append(out["cnn_logits"].float().cpu())
        vig.append(out["vig_logits"].float().cpu())
        alphas.append(float(out["alpha"]))
        y_true.append(batch["label"])
        sex.append(batch["sex_attr"])
        image_ids.extend(batch["image_id"])
    if alphas and max(alphas) - min(alphas) > 1e-6:
        raise RuntimeError(f"fusion alpha varied across batches: {min(alphas)} .. {max(alphas)}")
    return {"fused_logits": torch.cat(fused).numpy(), "cnn_logits": torch.cat(cnn).numpy(),
           "vig_logits": torch.cat(vig).numpy(), "y_true": torch.cat(y_true).numpy(),
           "sex": torch.cat(sex).numpy(), "image_id": np.array(image_ids, dtype=object),
           "alpha": float(alphas[0]) if alphas else float("nan")}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--csv", required=True, help="val.csv during an ablation, or test.csv "
                    "for a one-time final check -- this script does not distinguish the two "
                    "or guard against reuse, unlike evaluate_cnn_vig_hybrid_test.py's test-only design")
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output-json", default=None)
    ap.add_argument("--dump-csv", default=None,
                    help="Write one row per sample -- image_id, label_name, y_true, sex_name, "
                         "and prob_0..prob_{C-1} (native, e.g. 8-class) softmax probabilities "
                         "of the FUSED branch -- to this CSV path. Column format matches "
                         "evaluate_uq.py::load_prediction_csv's prob_<i> convention. Intended "
                         "for a post-hoc, correctly-normalised class merge (sum the AK/SCC "
                         "probability columns yourself, THEN argmax) rather than the argmax-"
                         "then-remap 7-class view train_cnn_vig_hybrid.py's own history.csv "
                         "computes, which are not the same prediction in general.")
    ap.add_argument("--female-name", default="female")
    ap.add_argument("--male-name", default="male")
    ap.add_argument("--unknown-name", default="unknown")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = rebuild_model(ckpt, device)
    cfg = model.config
    num_classes = cfg.num_classes
    train_cfg = ckpt.get("train_config", {})

    label_to_index = ckpt["label_to_index"]
    sex_to_index = ckpt["sex_to_index"]
    index_to_sex = {v: k for k, v in sex_to_index.items()}
    codes = resolve_sex_indices(sex_to_index, args.female_name, args.male_name, args.unknown_name)

    print(f"checkpoint    {args.checkpoint}")
    print(f"  epoch={ckpt.get('epoch')}  selection={ckpt.get('selection_metric')}  "
         f"mask_mode={cfg.mask_mode}  alpha={model.alpha.item():.4f}")
    print(f"  label_to_index (from checkpoint) {label_to_index}")
    print(f"  sex_to_index   (from checkpoint) {sex_to_index}")

    # Column names, mask_col, ignore_mask_qc, mask_prob_col/_dir and whether a
    # second ROI view is needed all come from the checkpoint's OWN
    # train_config/model_config -- an eval run under different settings than
    # training would silently score a differently-configured pipeline (e.g.
    # no mask attached at all for a mask_mode="raw_residual" checkpoint, or a
    # prob_geom_quality_residual checkpoint silently re-scored in its binary-
    # mask fallback because --mask-prob-col was never reconstructed here).
    # use_mask_prob mirrors train_cnn_vig_hybrid.py's own gate: mask_prob is
    # only ever real when the ORIGINAL run actually had --mask-prob-col set;
    # use_roi is exactly is_roi_dual's own condition on the model itself.
    use_mask_prob = bool(train_cfg.get("mask_prob_col"))
    use_roi = cfg.mask_mode == "prob_geom_quality_roi_dual"
    dataset = SkinLesionDataset(
        DataConfig(metadata_csv=args.csv, image_dir=args.image_dir,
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
    print(f"  use_mask_prob={use_mask_prob}  use_roi={use_roi}")

    unseen = sorted(set(dataset.metadata["_sex_value"]) - set(sex_to_index))
    if unseen:
        raise ValueError(f"csv contains sex values absent from the checkpoint mapping: {unseen}. "
                         f"They would be silently coded as {index_to_sex.get(0)!r}.")

    loader = make_dataloader(dataset, args.batch_size, args.num_workers,
                             sampling_mode="natural", shuffle=False)
    data = collect(model, loader, device, use_mask_prob=use_mask_prob, use_roi=use_roi)
    y_true, sex = data["y_true"], data["sex"]
    preds = {name: data[f"{name}_logits"].argmax(axis=1) for name in ("fused", "cnn", "vig")}

    overall = {name: branch_metrics(y_true, preds[name], num_classes) for name in ("fused", "cnn", "vig")}
    print(f"\nOverall (n={len(y_true)}, unknown sex retained):")
    for name, m in overall.items():
        # microF1 == accuracy exactly for single-label multiclass (pooling
        # TP/FP/FN across classes gives micro-precision == micro-recall ==
        # accuracy here) -- printed explicitly anyway rather than left
        # implicit, since a reader asking for "micro-F1" by name should see
        # it by that name, not have to infer it equals a differently-named
        # column.
        print(f"  {name:<6} acc={m['accuracy']:.4f}  bAcc={m['balanced_accuracy']:.4f}  "
             f"macroF1={m['macro_f1']:.4f}  microF1={m['micro_f1']:.4f}")

    per_sex: Dict[str, Dict[str, float]] = {}
    for name, code in (("female", codes["female"]), ("male", codes["male"])):
        mask = sex == code
        per_sex[name] = branch_metrics(y_true[mask], preds["fused"][mask], num_classes)
    n_unknown = int((sex == codes["unknown"]).sum()) if codes["unknown"] is not None else 0
    print(f"\nBy sex, fused (unknown sex n={n_unknown}, excluded below):")
    for name, m in per_sex.items():
        print(f"  {name:<6} n={m['n']:<5} acc={m['accuracy']:.4f}  bAcc={m['balanced_accuracy']:.4f}  "
             f"macroF1={m['macro_f1']:.4f}")
    sex_avg = average_across_sex_groups(per_sex)
    print(f"  sex-avg macroF1={sex_avg['macro_f1']:.4f}  (unweighted mean of female's and male's "
         f"own macroF1, not the pooled population's)")

    keep = (sex == codes["female"]) | (sex == codes["male"])
    fairness = {}
    for name in ("fused", "cnn", "vig"):
        fairness[name] = binary_group_fairness(
            y_true=y_true[keep], y_pred=preds[name][keep], sensitive=sex[keep],
            num_classes=num_classes, group_a=codes["female"], group_b=codes["male"], min_support=1)
    print(f"\nSex fairness, female vs male (n={int(keep.sum())}), literature definitions "
         f"(EOpp1=mean_c|dTPR|, EOpp0=mean_c|dTNR|, EOdd=mean_c|dTPR+dFPR| -- signed sum "
         f"inside the absolute value, NOT sum of absolutes):")
    for name, f in fairness.items():
        print(f"  {name:<6} EOpp1={f['EOpp1']:.4f}  EOpp0={f['EOpp0']:.4f}  EOdd={f['EOdd']:.4f}  "
             f"(classes used {f['classes_used']}/{f['classes_total']})")

    # Seven-class merged view (AK+SCC -> AKIEC), computed the CORRECT way:
    # softmax then sum probability mass into AKIEC then argmax
    # (merge_predicted_probabilities, via merged_branch_metrics), never by
    # relabelling the native argmax winner -- see evaluate_uq.py's docstrings
    # for the worked example proving the two disagree and why the naive
    # version is a one-directional bias against AKIEC. Skipped gracefully if
    # this checkpoint's label set has neither AK nor SCC (e.g. an ablation
    # trained on a class subset that already excludes them).
    merge_classes_present = set(SEVEN_CLASS_MERGE_MAP) & set(label_to_index)
    merged_overall = merged_per_sex = merged_sex_avg = merged_fairness = None
    if merge_classes_present:
        index_remap, merged_label_to_index = build_merged_label_mapping(label_to_index, SEVEN_CLASS_MERGE_MAP)
        num_merged = len(merged_label_to_index)
        merged_overall = {}
        merged_preds: Dict[str, np.ndarray] = {}
        merged_y_true = None
        for name in ("fused", "cnn", "vig"):
            m, y_pred_merged, y_true_merged = merged_branch_metrics(
                y_true, data[f"{name}_logits"], index_remap, num_merged)
            merged_overall[name] = m
            merged_preds[name] = y_pred_merged
            merged_y_true = y_true_merged
        print(f"\nSeven-class merged (AK+SCC=AKIEC) overall (n={len(merged_y_true)}, "
             f"classes={sorted(merged_label_to_index)}):")
        for name, m in merged_overall.items():
            print(f"  {name:<6} acc={m['accuracy']:.4f}  bAcc={m['balanced_accuracy']:.4f}  "
                 f"macroF1={m['macro_f1']:.4f}  microF1={m['micro_f1']:.4f}  "
                 f"macroAUROC={m['macro_auroc']:.4f}")

        merged_per_sex = {}
        for name, code in (("female", codes["female"]), ("male", codes["male"])):
            mask = sex == code
            merged_per_sex[name] = branch_metrics(merged_y_true[mask], merged_preds["fused"][mask], num_merged)
        print(f"\nSeven-class merged, by sex, fused (unknown sex n={n_unknown}, excluded below):")
        for name, m in merged_per_sex.items():
            print(f"  {name:<6} n={m['n']:<5} acc={m['accuracy']:.4f}  bAcc={m['balanced_accuracy']:.4f}  "
                 f"macroF1={m['macro_f1']:.4f}")
        merged_sex_avg = average_across_sex_groups(merged_per_sex)
        print(f"  sex-avg macroF1={merged_sex_avg['macro_f1']:.4f}  (unweighted mean of female's and "
             f"male's own macroF1, not the pooled population's)")

        merged_fairness = {}
        for name in ("fused", "cnn", "vig"):
            merged_fairness[name] = binary_group_fairness(
                y_true=merged_y_true[keep], y_pred=merged_preds[name][keep], sensitive=sex[keep],
                num_classes=num_merged, group_a=codes["female"], group_b=codes["male"], min_support=1)
        print(f"\nSeven-class merged, sex fairness, female vs male (n={int(keep.sum())}):")
        for name, f in merged_fairness.items():
            print(f"  {name:<6} EOpp1={f['EOpp1']:.4f}  EOpp0={f['EOpp0']:.4f}  EOdd={f['EOdd']:.4f}  "
                 f"(classes used {f['classes_used']}/{f['classes_total']})")
    else:
        print(f"\nSeven-class merge skipped: label_to_index {sorted(label_to_index)} has neither "
             f"AK nor SCC.")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "checkpoint": str(Path(args.checkpoint).resolve()), "csv": str(Path(args.csv).resolve()),
            "mask_mode": cfg.mask_mode, "alpha": data["alpha"],
            "overall": overall, "female": per_sex["female"], "male": per_sex["male"],
            "sex_avg": sex_avg, "n_unknown_sex": n_unknown, "fairness": fairness,
            "seven_class_merge_map": SEVEN_CLASS_MERGE_MAP,
            "seven_class": (None if merged_overall is None else {
                "overall": merged_overall, "female": merged_per_sex["female"],
                "male": merged_per_sex["male"], "sex_avg": merged_sex_avg,
                "fairness": merged_fairness,
            }),
        }, indent=2))
        print(f"\nwrote {out_path}")

    if args.dump_csv:
        # Native-space (e.g. 8-class) softmax probabilities of the FUSED
        # branch only -- cnn_logits/vig_logits are already in `data` if a
        # future caller needs those branches too, just not written here.
        # Deliberately NOT doing any AK/SCC-style merge in this file: the
        # whole point is to hand back the untouched per-class probabilities
        # so a correct merge (sum the relevant columns, THEN argmax) can be
        # done downstream, instead of repeating train_cnn_vig_hybrid.py's
        # argmax-then-remap shortcut here too.
        index_to_label = {v: k for k, v in label_to_index.items()}
        probs = F.softmax(torch.from_numpy(data["fused_logits"]), dim=-1).numpy()
        frame = pd.DataFrame({
            "image_id": data["image_id"],
            "y_true": y_true,
            "label_name": [index_to_label[int(i)] for i in y_true],
            "sex": sex,
            "sex_name": [index_to_sex.get(int(i), "unknown") for i in sex],
        })
        for c in range(num_classes):
            frame[f"prob_{c}"] = probs[:, c]
        out_path = Path(args.dump_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out_path, index=False)
        print(f"\nwrote {out_path} ({len(frame)} rows, {num_classes} classes)")
        class_order = ", ".join(f"{i}={index_to_label[i]}" for i in sorted(index_to_label))
        print(f"  class order (prob_<i> -> label): {class_order}")


if __name__ == "__main__":
    main()
