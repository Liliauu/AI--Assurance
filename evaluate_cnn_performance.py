"""
Evaluate one train_cnn_performance.py checkpoint on the test split, once.

Separate from training on purpose. The training script has no --test-csv and no
code path that can reach a test file, so the only way test is touched is by
running this, after the best validation checkpoint has been fixed. Nothing here
feeds back into training.

    python evaluate_cnn_performance.py \
        --checkpoint outputs/cnn_performance/resnet50_320_seed42/best.pt \
        --test-csv   data/processed/isic2019/split_v6_fov/test.csv \
        --image-dir  data/raw/isic2019/train_images/ISIC_2019_Training_Input
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_loader import DataConfig, SkinLesionDataset, make_dataloader
from evaluate_uq import (classification_metrics, confusion_counts, macro_auroc,
                         fairness_summary, binary_group_fairness,
                         macro_from_table, per_class_table)
from train_cnn_performance import ResNet50Classifier, IMG_SIZE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--output", default=None,
                    help="defaults to test_results.json beside the checkpoint")
    # The model is image-only and never sees these columns; they are read at
    # evaluation time solely as grouping variables, so the trained network is
    # unaffected. Set --no-fairness to skip them entirely.
    ap.add_argument("--sex-col", default="sex")
    ap.add_argument("--age-col", default="age_approx")
    ap.add_argument("--sensitive-col", default="skin_tone")
    ap.add_argument("--no-fairness", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    label_to_index = ckpt["label_to_index"]
    cfg = ckpt["config"]
    num_classes = len(label_to_index)
    print(f"checkpoint from epoch {ckpt['epoch']}, val macro-F1 {ckpt['val_macro_f1']:.4f}")

    # Same preprocessing as validation: deterministic resize, no augmentation.
    a = cfg["args"]
    fair = not args.no_fairness
    test_ds = SkinLesionDataset(
        DataConfig(metadata_csv=args.test_csv, image_dir=args.image_dir,
                   label_col=a["label_col"], image_id_col=a["image_id_col"],
                   clinical_cols=(),
                   # compute_ita_if_missing stays False: a precomputed skin_tone
                   # column is read directly, and ITA is never recomputed here.
                   sensitive_col=args.sensitive_col if fair else None,
                   ita_col=None,
                   age_col=args.age_col if fair else None,
                   sex_col=args.sex_col if fair else None,
                   mask_col=None,
                   img_size=IMG_SIZE, augment=False,
                   augmentation_profile="conservative", compute_ita_if_missing=False),
        label_to_index=label_to_index)
    loader = make_dataloader(test_ds, args.batch_size, args.num_workers,
                             sampling_mode="natural", shuffle=False)

    model = ResNet50Classifier(num_classes, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ATTRS = {"skin_tone": "sensitive", "age_group": "age_group", "sex": "sex_attr"}
    probs, trues = [], []
    attrs = {k: [] for k in ATTRS} if fair else {}
    with torch.inference_mode():
        for batch in loader:
            logits = model(batch["image"].to(device, non_blocking=True))
            probs.append(torch.softmax(logits, dim=-1).cpu())
            trues.append(batch["label"])
            for name, key in (ATTRS.items() if fair else ()):
                attrs[name].append(batch[key])
    P = torch.cat(probs).numpy()
    y_true = torch.cat(trues).numpy()
    y_pred = P.argmax(axis=1)
    attrs = {k: torch.cat(v).numpy() for k, v in attrs.items()}

    raw = classification_metrics(y_true, y_pred, labels=list(range(num_classes)))
    m = {"accuracy": raw["accuracy"], "balanced_accuracy": raw["sensitivity_macro"],
         "macro_f1": raw["f1_macro"]}
    auroc = macro_auroc(y_true, P, num_classes)
    names = [k for k, _ in sorted(label_to_index.items(), key=lambda kv: kv[1])]

    print("\n" + "=" * 62)
    print("TEST -- evaluated once, after checkpoint selection on validation")
    print("=" * 62)
    print(f"  accuracy           {m['accuracy']:.4f}")
    print(f"  balanced accuracy  {m['balanced_accuracy']:.4f}")
    print(f"  macro-F1           {m['macro_f1']:.4f}")
    print(f"  macro-AUROC        {auroc:.4f}")

    print("\nper class:")
    print(f"  {'class':<8}{'support':>9}{'precision':>11}{'recall':>9}{'F1':>9}")
    per_class = []
    for c in range(num_classes):
        k = confusion_counts(y_true, y_pred, c)
        tp, fp, fn = k["tp"], k["fp"], k["fn"]
        # Undefined, not zero: the model never predicted this class.
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = (2 * prec * rec / (prec + rec)
              if tp + fp and tp + fn and (prec + rec) > 0 else float("nan"))
        support = int((y_true == c).sum())
        per_class.append({"class": names[c], "support": support,
                          "precision": prec, "recall": rec, "f1": f1})
        fmt = lambda v: "     --" if np.isnan(v) else f"{v:7.4f}"
        print(f"  {names[c]:<8}{support:>9}   {fmt(prec)}  {fmt(rec)}  {fmt(f1)}")

    print("\nconfusion matrix (rows = true, columns = predicted):")
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    print("        " + "".join(f"{n:>7}" for n in names))
    for i, n in enumerate(names):
        print(f"  {n:<6}" + "".join(f"{v:>7}" for v in cm[i]))

    fairness = {}
    if fair:
        maps = {"skin_tone": test_ds.sensitive_to_index,
                "age_group": test_ds.age_group_to_index,
                "sex": test_ds.sex_to_index}
        print("\n" + "=" * 62)
        print("FAIRNESS -- grouping variables only; the model never saw them")
        print("=" * 62)
        for name, values in attrs.items():
            unknown = maps[name].get("unknown")
            # "unknown" is a failed measurement, not a group.
            f = fairness_summary(y_true, y_pred, values, num_classes,
                                 exclude_groups=[unknown] if unknown is not None else None)
            fairness.update({f"{name}_{k}": v for k, v in f.items()})
            groups = sorted(k for k in maps[name] if k != "unknown")
            print(f"  {name} ({len(groups)} groups: {', '.join(groups)})")
            print(f"    EOpp {f['EOpp']:.4f}   EOdd {f['EOdd']:.4f}   "
                  f"PQD {f['PQD']:.4f}   worst-group {f['worst_group_acc']:.4f}")
            if name == "sex":
                # Literature convention, computed between the two named groups
                # explicitly rather than as a max-min over whatever codes are
                # present: EOdd here is |dTPR + dFPR| averaged over classes,
                # which is what the FairPrune line of work reports.
                idx = {k.lower(): v for k, v in maps["sex"].items()}
                if "female" in idx and "male" in idx:
                    b = binary_group_fairness(y_true, y_pred, values, num_classes,
                                              idx["female"], idx["male"])
                    fairness.update({f"sex_lit_{k}": v for k, v in b.items()})
                    print(f"    literature convention, female vs male:  "
                          f"EOpp1 {b['EOpp1']:.4f}   EOpp0 {b['EOpp0']:.4f}   "
                          f"EOdd {b['EOdd']:.4f}   ({b['classes_used']}/{b['classes_total']} classes)")

                    # Macro precision/recall/F1 (over the num_classes diagnoses,
                    # zero_division=0 for a class absent from one group), each
                    # sex scored independently, then Avg and Diff between the
                    # two -- the side-by-side table the FairPrune line reports,
                    # distinct from EOpp/EOdd above which compress the same two
                    # groups into a single per-class gap statistic instead of
                    # showing each group's own number.
                    per_sex = {}
                    for gname, code in (("female", idx["female"]), ("male", idx["male"])):
                        gmask = values == code
                        grows = per_class_table(y_true[gmask], y_pred[gmask], num_classes)
                        gmacro = macro_from_table(grows, num_classes, 0.0)
                        per_sex[gname] = {"n": int(gmask.sum()),
                                          "precision": gmacro["macro_precision"],
                                          "recall": gmacro["macro_recall"],
                                          "f1": gmacro["macro_f1"]}
                    avg = {k: (per_sex["female"][k] + per_sex["male"][k]) / 2
                          for k in ("precision", "recall", "f1")}
                    # Signed, female minus male: which direction the gap runs is
                    # part of the finding, not just its size.
                    diff = {k: per_sex["female"][k] - per_sex["male"][k]
                           for k in ("precision", "recall", "f1")}
                    fairness["sex_female"] = per_sex["female"]
                    fairness["sex_male"] = per_sex["male"]
                    fairness["sex_avg"] = avg
                    fairness["sex_diff_female_minus_male"] = diff
                    print(f"\n    macro precision/recall/F1 by sex (over {num_classes} classes, "
                          f"zero_division=0):")
                    print(f"    {'':<8}{'n':>6}  {'P':>7}  {'R':>7}  {'F1':>7}")
                    for gname in ("female", "male"):
                        g = per_sex[gname]
                        print(f"    {gname:<8}{g['n']:>6}  {g['precision']:>7.4f}  "
                              f"{g['recall']:>7.4f}  {g['f1']:>7.4f}")
                    print(f"    {'avg':<8}{'':>6}  {avg['precision']:>7.4f}  "
                          f"{avg['recall']:>7.4f}  {avg['f1']:>7.4f}")
                    print(f"    {'diff':<8}{'':>6}  {diff['precision']:>+7.4f}  "
                          f"{diff['recall']:>+7.4f}  {diff['f1']:>+7.4f}   (female - male)")
                else:
                    print(f"    sex groups are {sorted(idx)}; expected female and male, "
                          f"so the literature-convention triple is not computed")
        print("\n  EOpp/EOdd above use the worst-case aggregation of this thesis;")
        print("  the FairPrune line uses the summed convention and is not interchangeable.")

    out = Path(args.output) if args.output else Path(args.checkpoint).parent / "test_results.json"
    out.write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "epoch": int(ckpt["epoch"]),
        "val_macro_f1": float(ckpt["val_macro_f1"]), "test_csv": args.test_csv,
        "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
        "macro_f1": m["macro_f1"], "macro_auroc": auroc,
        **fairness,
        "per_class": per_class, "confusion_matrix": cm.tolist(),
        "class_order": names}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
